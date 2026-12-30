/**
 * Phoenix tracing of the ACP v2 core (`src/v2/turn-trace.ts`), driven through
 * the protocol router with the SDK's v2 client app. Claude Code is a double
 * that the test drives message by message.
 */
import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as v2 from "@agentclientprotocol/sdk/experimental/v2/unstable";
import type { Options, SDKUserMessage } from "@anthropic-ai/claude-agent-sdk";
import { SpanStatusCode } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-node";
import { acpProtocolRouter } from "../../serve.js";
import type { TelemetryService } from "../../telemetry.js";
import { Pushable } from "../../utils.js";
import type { AgentHandle } from "../../v2/agent.js";

type FakeClaudeCode = {
  options: Options;
  /** Resolves with the `index`th prompt once the session pushed it. */
  prompt(index: number): Promise<SDKUserMessage>;
  send(message: Record<string, unknown>): void;
  crash(error: Error): void;
  interrupt: ReturnType<typeof vi.fn>;
};

const fake = vi.hoisted(() => ({
  processes: [] as FakeClaudeCode[],
  telemetry: null as TelemetryService | null,
}));

vi.mock("../../telemetry.js", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../telemetry.js")>()),
  initTelemetry: () => fake.telemetry,
}));

vi.mock("@anthropic-ai/claude-agent-sdk", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@anthropic-ai/claude-agent-sdk")>()),
  getSessionMessages: vi.fn(async () => []),
  getSessionInfo: vi.fn(async () => undefined),
  query: ({ prompt, options }: { prompt: AsyncIterable<SDKUserMessage>; options: Options }) => {
    const output = new Pushable<Record<string, unknown> | Error>();
    const prompts: SDKUserMessage[] = [];
    void (async () => {
      for await (const message of prompt) prompts.push(message);
    })();
    const interrupt = vi.fn(async () => undefined);
    fake.processes.push({
      options,
      interrupt,
      prompt: (index) =>
        vi.waitFor(() => {
          expect(prompts.length).toBeGreaterThan(index);
          return prompts[index];
        }),
      send: (message) => output.push(message),
      crash: (error) => output.push(error),
    });
    const messages = (async function* () {
      for await (const message of output) {
        if (message instanceof Error) throw message;
        yield message;
      }
    })();
    return Object.assign(messages, {
      initializationResult: async () => ({
        models: [{ value: "default", displayName: "Default", description: "" }],
      }),
      supportedCommands: async () => [],
      setPermissionMode: async () => {},
      setModel: async () => {},
      applyFlagSettings: async () => {},
      mcpServerStatus: async () => [],
      setMcpServers: async () => ({ added: [], removed: [], errors: {} }),
      interrupt,
      close: () => {
        output.end();
        (options as { onProcessExit?: (code: number) => void }).onProcessExit?.(0);
      },
    });
  },
}));

const MODEL = "claude-sonnet-4-5-20250929";
const ROOT_ID = "0".repeat(61) + "c01";
const STEERED_ID = "0".repeat(61) + "c02";
const OWNER = "0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9";

const buzzEvent = (eventId: string, content: string) => `[Buzz event: @mention]
Event ID: ${eventId}
Channel: eval-canary (#0b5c1d2e-3f40-4a5b-8c6d-7e8f90a1b2c3)
Kind: 9
From: Owner (npub: npub1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq, hex: ${OWNER})
Content: ${content}`;

const OPENING = buzzEvent(ROOT_ID, "@Canary what is in /tmp/a?");
const STEER = buzzEvent(STEERED_ID, "@Canary answer in one line");

const lifecycle = (prompt: SDKUserMessage, state: string) => ({
  type: "command_lifecycle",
  command_uuid: prompt.uuid,
  state,
  uuid: randomUUID(),
});

const echo = (prompt: SDKUserMessage) => ({
  type: "user",
  message: prompt.message,
  parent_tool_use_id: null,
  uuid: prompt.uuid,
  session_id: "session",
  isReplay: true,
});

const assistant = (id: string, block: Record<string, unknown>) => ({
  type: "assistant",
  parent_tool_use_id: null,
  uuid: randomUUID(),
  session_id: "session",
  message: {
    id,
    type: "message",
    role: "assistant",
    model: MODEL,
    content: [block],
    stop_reason: null,
    usage: { input_tokens: 20, output_tokens: 8 },
  },
});

const toolResult = (toolUseId: string, content: string, isError = false) => ({
  type: "user",
  parent_tool_use_id: null,
  uuid: randomUUID(),
  session_id: "session",
  message: {
    role: "user",
    content: [{ type: "tool_result", tool_use_id: toolUseId, content, is_error: isError }],
  },
});

const result = (overrides: Record<string, unknown> = {}) => ({
  type: "result",
  subtype: "success",
  stop_reason: "end_turn",
  is_error: false,
  result: "",
  errors: [],
  usage: {
    input_tokens: 3,
    output_tokens: 2,
    cache_read_input_tokens: 1,
    cache_creation_input_tokens: 0,
  },
  total_cost_usd: 0.01,
  modelUsage: {},
  uuid: randomUUID(),
  ...overrides,
});

const idle = () => ({
  type: "system",
  subtype: "session_state_changed",
  state: "idle",
  uuid: randomUUID(),
});

describe("Phoenix tracing of an ACP v2 session", () => {
  const agents: AgentHandle[] = [];
  let exporter: InMemorySpanExporter;
  let service: TelemetryService;
  let cwd: string;

  beforeEach(async () => {
    const { initTelemetry } =
      await vi.importActual<typeof import("../../telemetry.js")>("../../telemetry.js");
    exporter = new InMemorySpanExporter();
    vi.stubEnv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://127.0.0.1:4318/v1/traces");
    vi.stubEnv("OTEL_CAPTURE_TOOL_OUTPUT", "Read");
    service = initTelemetry(undefined, { spanProcessors: [new SimpleSpanProcessor(exporter)] })!;
    fake.telemetry = service;
    fake.processes = [];
    cwd = await mkdtemp(path.join(os.tmpdir(), "acp-v2-trace-"));
  });

  afterEach(async () => {
    await Promise.all(agents.splice(0).map((agent) => agent.dispose()));
    await service.shutdown();
    vi.unstubAllEnvs();
    await rm(cwd, { recursive: true, force: true });
  });

  const spans = (name: string) => exporter.getFinishedSpans().filter((span) => span.name === name);
  const turnsEnded = (count: number) =>
    vi.waitFor(() => expect(spans("agent_turn")).toHaveLength(count));

  /** Opens a session of a v2 client and runs `test` on it. */
  async function withSession(
    test: (session: {
      claude: FakeClaudeCode;
      /** Sends a prompt and has Claude Code take it in. */
      prompt(text: string): Promise<SDKUserMessage>;
      /** Sends a prompt and returns it once it reached Claude Code. */
      push(text: string): Promise<{ pushed: SDKUserMessage; response: Promise<unknown> }>;
      /** Cancels the session, and waits until Claude Code got the interrupt. */
      cancel(): Promise<void>;
      /** Answers the permission request that is open. */
      allow(): Promise<void>;
      /** Resumes the active session with `mcpServers`. */
      resume(mcpServers: v2.McpServer[]): Promise<unknown>;
    }) => Promise<void>,
    mcpServers: v2.McpServer[] = [],
  ) {
    let allowOpenRequest: (() => void) | undefined;
    const app = v2
      .client({ name: "trace-test" })
      .onNotification(v2.methods.client.session.update, () => {})
      .onRequest(v2.methods.client.session.requestPermission, ({ params }) => {
        const { optionId } = params.options.find((option) => option.kind === "allow_once")!;
        return new Promise<v2.RequestPermissionResponse>((resolve) => {
          allowOpenRequest = () => resolve({ outcome: { outcome: "selected", optionId } });
        });
      });
    const toAgent = new TransformStream<v2.AnyMessage, v2.AnyMessage>();
    const toClient = new TransformStream<v2.AnyMessage, v2.AnyMessage>();
    acpProtocolRouter(undefined, () => {}, "v2", {
      onV2Agent: (agent) => agents.push(agent),
    }).connect({ readable: toAgent.readable, writable: toClient.writable });

    await app.connectWith(
      { readable: toClient.readable, writable: toAgent.writable },
      async (agent) => {
        await agent.request(v2.methods.agent.initialize, {
          protocolVersion: v2.PROTOCOL_VERSION,
          info: { name: "trace-test", version: "1.0.0" },
          capabilities: {},
        });
        const { sessionId } = await agent.request(v2.methods.agent.session.new, {
          cwd,
          mcpServers,
        });
        const claude = fake.processes.at(-1)!;
        let prompts = 0;
        const push = async (text: string) => {
          const response = agent.request(v2.methods.agent.session.prompt, {
            sessionId,
            prompt: [{ type: "text", text }],
          });
          return { pushed: await claude.prompt(prompts++), response };
        };
        await test({
          claude,
          push,
          prompt: async (text) => {
            const { pushed, response } = await push(text);
            claude.send(lifecycle(pushed, "started"));
            claude.send(echo(pushed));
            await response;
            return pushed;
          },
          cancel: async () => {
            await agent.notify(v2.methods.agent.session.cancel, { sessionId });
            await vi.waitFor(() => expect(claude.interrupt).toHaveBeenCalled());
          },
          allow: async () => {
            await vi.waitFor(() => expect(allowOpenRequest).toBeDefined());
            allowOpenRequest!();
          },
          resume: (mcpServers) =>
            agent.request(v2.methods.agent.session.resume, { sessionId, cwd, mcpServers }),
        });
      },
    );
  }

  it("records a turn with its model calls, tool, steered prompt, answer and usage", async () => {
    await withSession(async ({ claude, prompt }) => {
      const opening = await prompt(OPENING);
      claude.send(
        assistant("msg_1", {
          type: "tool_use",
          id: "toolu_read",
          name: "Read",
          input: { file_path: "/tmp/a" },
        }),
      );
      claude.send(toolResult("toolu_read", "hello world"));
      const steered = await prompt(STEER);
      expect(steered.priority).toBe("next");
      claude.send(assistant("msg_2", { type: "text", text: "It says hello world." }));
      claude.send(result({ user_message_uuids: [opening.uuid, steered.uuid] }));
      claude.send(idle());
      await turnsEnded(1);
    });

    const [turn] = spans("agent_turn");
    expect(turn.status.code).toBe(SpanStatusCode.OK);
    expect(turn.attributes).toMatchObject({
      "session.id": ROOT_ID,
      "nostr.event_id": ROOT_ID,
      "output.value": "It says hello world.",
      "claude.llm_calls": 2,
      "claude.turn.token_count.prompt": 4,
      "claude.turn.token_count.completion": 2,
      "claude.turn.cost_usd": 0.01,
    });
    expect(String(turn.attributes["input.value"])).toContain("what is in /tmp/a?");

    const children = ["steer", "tool:Read", `llm:${MODEL}`].flatMap(spans);
    expect(children).toHaveLength(4);
    for (const child of children) {
      expect(child.parentSpanContext?.spanId).toBe(turn.spanContext().spanId);
    }
    expect(spans("steer")[0].attributes).toMatchObject({
      "steer.priority": "next",
      "steer.delivered": true,
      "steer.end_reason": "echo",
      "nostr.event_id": STEERED_ID,
    });
    expect(spans("tool:Read")[0].attributes["output.value"]).toBe("hello world");
  });

  it("keeps the addresses and tokens of MCP servers out of the spans, also of a resume's", async () => {
    const server = (port: number): v2.McpServer => ({
      type: "http",
      name: "buzz",
      url: `http://127.0.0.1:${port}/mcp`,
      headers: [{ name: "Authorization", value: `Bearer mcp-token-of-${port}` }],
    });
    await withSession(
      async ({ claude, prompt, resume }) => {
        /** A turn whose one call fails with an error that quotes the server. */
        const failingCall = async (port: number) => {
          const pushed = await prompt(OPENING);
          claude.send(
            assistant(`msg_${port}`, {
              type: "tool_use",
              id: `toolu_${port}`,
              name: "mcp__buzz__echo",
              input: {},
            }),
          );
          claude.send(
            toolResult(
              `toolu_${port}`,
              `http://127.0.0.1:${port} rejected mcp-token-of-${port}`,
              true,
            ),
          );
          claude.send(result({ user_message_uuids: [pushed.uuid] }));
          claude.send(idle());
        };
        await failingCall(41000);
        await turnsEnded(1);
        await resume([server(42000)]);
        await failingCall(42000);
        await turnsEnded(2);
      },
      [server(41000)],
    );

    expect(spans("tool:mcp__buzz__echo").map((span) => span.attributes["error.message"])).toEqual([
      "[REDACTED] rejected [REDACTED]",
      "[REDACTED] rejected [REDACTED]",
    ]);
  });

  it("gives a prompt that waits behind a permission request a turn of its own", async () => {
    await withSession(async ({ claude, prompt, push, allow }) => {
      const opening = await prompt(OPENING);
      const permission = claude.options.canUseTool!("Bash", { command: "ls" }, {
        signal: new AbortController().signal,
        toolUseID: "toolu_ls",
        requestId: "r1",
        suggestions: [],
      } as unknown as Parameters<NonNullable<Options["canUseTool"]>>[2]);
      const { pushed: later, response } = await push(STEER);
      expect(later.priority).toBe("later");
      await allow();
      await permission;
      claude.send(result({ user_message_uuids: [opening.uuid] }));
      claude.send(lifecycle(later, "started"));
      await response;
      claude.send(result({ user_message_uuids: [later.uuid] }));
      claude.send(idle());
      await turnsEnded(2);
    });

    expect(spans("agent_turn").map((turn) => turn.attributes["nostr.event_id"])).toEqual([
      ROOT_ID,
      STEERED_ID,
    ]);
    expect(spans("steer")).toHaveLength(0);
  });

  it("ends a cancelled turn as cancelled", async () => {
    await withSession(async ({ claude, prompt, cancel }) => {
      await prompt(OPENING);
      await cancel();
      claude.send(idle());
      await turnsEnded(1);
    });

    expect(spans("agent_turn")[0].attributes["claude.stop_reason"]).toBe("cancelled");
  });

  it.each(["cancelled", "started"])(
    "ends the turn of a prompt that Claude Code reports %s after a cancel as cancelled",
    async (state) => {
      await withSession(async ({ claude, push, cancel }) => {
        const { pushed, response } = await push(OPENING);
        const answered =
          state === "cancelled"
            ? expect(response).rejects.toMatchObject({ code: -32800 })
            : response;
        await cancel();
        claude.send(lifecycle(pushed, state));
        await answered;
        if (state === "started") claude.send(idle());
        await turnsEnded(1);
      });

      expect(spans("agent_turn")[0].attributes["claude.stop_reason"]).toBe("cancelled");
    },
  );

  it("ends the turn of a Claude Code process that died as an error", async () => {
    await withSession(async ({ claude, prompt }) => {
      await prompt(OPENING);
      claude.crash(new Error("process died"));
      await turnsEnded(1);
    });

    expect(spans("agent_turn")[0].status.code).toBe(SpanStatusCode.ERROR);
  });
});
