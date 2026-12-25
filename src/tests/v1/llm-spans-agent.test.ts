import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { randomUUID } from "node:crypto";
import {
  InMemorySpanExporter,
  SimpleSpanProcessor,
  type ReadableSpan,
} from "@opentelemetry/sdk-trace-node";
import type { AcpClient } from "../../acp-client.js";
import { ClaudeAcpAgent } from "../../v1/acp-agent.js";
import { query, type Query } from "@anthropic-ai/claude-agent-sdk";
import { makeMockQuery } from "../helpers.js";
import { initTelemetry, type TelemetryService } from "../../telemetry.js";
import { Pushable } from "../../utils.js";
import {
  mockSessionState,
  successfulResultMessage,
  userEcho,
  wrapQuery,
} from "./session-doubles.js";

vi.mock("@anthropic-ai/claude-agent-sdk", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@anthropic-ai/claude-agent-sdk")>();
  const refused = () => {
    throw new Error("Unexpected real SDK call");
  };
  return {
    ...actual,
    query: vi.fn(refused),
    getSessionMessages: vi.fn(async () => []),
    getSubagentMessages: vi.fn(async () => []),
    listSessions: vi.fn(async () => []),
    getSessionInfo: vi.fn(async () => undefined),
    deleteSession: vi.fn(refused),
    forkSession: vi.fn(refused),
    importSessionToStore: vi.fn(refused),
  };
});

const MODEL = "claude-sonnet-4-5-20250929";
const ROOT_ID = "0000000000000000000000000000000000000000000000000000000000000c01";
const CHANNEL = "0b5c1d2e-3f40-4a5b-8c6d-7e8f90a1b2c3";
const OWNER = "0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9";

const OPENING = [
  {
    type: "text" as const,
    text: `[Buzz event: @mention]
Event ID: ${ROOT_ID}
Channel: eval-canary (#${CHANNEL})
Kind: 9
From: Owner (npub: npub1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq, hex: ${OWNER})
Content: @Canary what is in /tmp/a?`,
  },
];

const idle = { type: "system", subtype: "session_state_changed", state: "idle" };

/** One block of the model's response, as the SDK streams it. */
const assistant = (
  id: string,
  block: Record<string, unknown>,
  usage = { input_tokens: 20, output_tokens: 8 },
) => ({
  type: "assistant",
  parent_tool_use_id: null,
  uuid: randomUUID(),
  session_id: "test-session",
  message: {
    id,
    type: "message",
    role: "assistant",
    model: MODEL,
    content: [block],
    stop_reason: null,
    stop_sequence: null,
    usage: { cache_read_input_tokens: 0, cache_creation_input_tokens: 0, ...usage },
  },
});

/** The end of a response, as the SDK streams it: the API's `message_delta`, with the final counts. */
const messageDelta = (outputTokens: number, stopReason: string) => ({
  type: "stream_event",
  parent_tool_use_id: null,
  uuid: randomUUID(),
  session_id: "test-session",
  event: {
    type: "message_delta",
    delta: { stop_reason: stopReason, stop_sequence: null },
    usage: {
      output_tokens: outputTokens,
      input_tokens: null,
      cache_read_input_tokens: null,
      cache_creation_input_tokens: null,
    },
  },
});

const waitFor = async (cond: () => boolean) => {
  for (let i = 0; i < 400; i++) {
    if (cond()) return;
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  throw new Error("waitFor timed out");
};

describe("model calls of a real turn in the trace", () => {
  const originalEnv = process.env;
  let exporter: InMemorySpanExporter;
  let service: TelemetryService;

  beforeEach(() => {
    exporter = new InMemorySpanExporter();
    // Only around initTelemetry: an agent built while the variable is set would start an OTLP exporter of its own.
    process.env = {
      ...originalEnv,
      OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: "http://127.0.0.1:4318/v1/traces",
      OTEL_CAPTURE_LLM_MESSAGES: "true",
      OTEL_CAPTURE_TOOL_OUTPUT: "Read",
    };
    service = initTelemetry(undefined, { spanProcessors: [new SimpleSpanProcessor(exporter)] })!;
    process.env = { ...originalEnv };
    delete process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT;
    delete process.env.OTEL_EXPORTER_OTLP_ENDPOINT;
  });

  afterEach(async () => {
    await service.shutdown();
    process.env = originalEnv;
  });

  it("records the turn's two model calls, the tool between them, and what each was given and said", async () => {
    const agent = new ClaudeAcpAgent({ sessionUpdate: async () => {} } as unknown as AcpClient, {
      log: () => {},
      error: () => {},
    });
    agent.telemetry = service;
    const input = new Pushable<any>();
    agent.sessions["test-session"] = mockSessionState({
      query: wrapQuery(
        (async function* () {
          const iter = input[Symbol.asyncIterator]();
          const { value: opening } = await iter.next();
          yield userEcho(opening);
          yield assistant("msg_1", { type: "text", text: "Let me read it." });
          yield assistant(
            "msg_1",
            { type: "tool_use", id: "toolu_read", name: "Read", input: { file_path: "/tmp/a" } },
            { input_tokens: 20, output_tokens: 30 },
          );
          // The block's message had the usage so far; the response's final counts come after it
          yield messageDelta(109, "tool_use");
          yield {
            type: "user",
            parent_tool_use_id: null,
            uuid: randomUUID(),
            session_id: "test-session",
            message: {
              role: "user",
              content: [{ type: "tool_result", tool_use_id: "toolu_read", content: "hello world" }],
            },
          };
          yield assistant(
            "msg_2",
            { type: "text", text: "It says hello world." },
            {
              input_tokens: 60,
              output_tokens: 9,
            },
          );
          yield messageDelta(14, "end_turn");
          yield successfulResultMessage();
          yield idle;
        })(),
      ),
      input,
      telemetrySystemPrompt: "You are the canary.",
    });

    await expect(
      agent.prompt({ sessionId: "test-session", prompt: OPENING }),
    ).resolves.toMatchObject({
      stopReason: "end_turn",
    });
    await waitFor(() => exporter.getFinishedSpans().some((span) => span.name === "agent_turn"));

    const spans = exporter.getFinishedSpans();
    const turn = spans.find((span) => span.name === "agent_turn")!;
    const calls = spans
      .filter((span) => span.name === `llm:${MODEL}`)
      .sort(
        (a, b) =>
          Number(a.attributes["claude.llm_call.index"]) -
          Number(b.attributes["claude.llm_call.index"]),
      );
    const read = spans.find((span) => span.name === "tool:Read") as ReadableSpan;

    expect(turn.attributes["session.id"]).toBe(ROOT_ID);
    expect(calls).toHaveLength(2);
    for (const call of calls) {
      expect(call.parentSpanContext?.spanId).toBe(turn.spanContext().spanId);
    }
    expect(calls[0].attributes).toMatchObject({
      "llm.input_messages.0.message.role": "system",
      "llm.input_messages.0.message.content": "You are the canary.",
      "llm.input_messages.1.message.role": "user",
      "llm.output_messages.0.message.content": "Let me read it.",
      "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "Read",
      "llm.token_count.completion": 109,
      "claude.stop_reason": "tool_use",
    });
    expect(String(calls[0].attributes["llm.input_messages.1.message.content"])).toContain(
      "what is in /tmp/a?",
    );
    expect(calls[1].attributes).toMatchObject({
      "llm.input_messages.0.message.role": "tool",
      "llm.input_messages.0.message.name": "Read",
      "llm.input_messages.0.message.content": "hello world",
      "llm.output_messages.0.message.content": "It says hello world.",
      "llm.token_count.prompt": 60,
      "llm.token_count.completion": 14,
      "claude.stop_reason": "end_turn",
    });
    expect(read.parentSpanContext?.spanId).toBe(turn.spanContext().spanId);
    expect(read.attributes["output.value"]).toBe("hello world");
    expect(turn.attributes["claude.llm_calls"]).toBe(2);
  });

  it("keeps the address and token of the session's MCP servers out of the spans", async () => {
    const url = "http://127.0.0.1:41000/mcp";
    const token = "mcp-token-0123456789";
    vi.mocked(query).mockImplementationOnce(({ prompt }) => {
      const claude = (async function* () {
        const iter = (prompt as AsyncIterable<any>)[Symbol.asyncIterator]();
        yield userEcho((await iter.next()).value);
        yield assistant("msg_1", {
          type: "tool_use",
          id: "toolu_echo",
          name: "mcp__buzz__echo",
          input: {},
        });
        yield {
          type: "user",
          parent_tool_use_id: null,
          uuid: randomUUID(),
          session_id: "test-session",
          message: {
            role: "user",
            content: [
              {
                type: "tool_result",
                tool_use_id: "toolu_echo",
                is_error: true,
                content: `${new URL(url).origin} rejected Bearer ${token}`,
              },
            ],
          },
        };
        yield successfulResultMessage();
        yield idle;
      })();
      const controls = makeMockQuery({
        initializationResult: async () => ({
          models: [{ value: MODEL, displayName: "Sonnet", description: "" }],
        }),
      });
      // The stream iterates itself.
      return Object.assign(claude, controls, {
        [Symbol.asyncIterator]: () => claude,
      }) as unknown as Query;
    });
    const agent = new ClaudeAcpAgent({ sessionUpdate: async () => {} } as unknown as AcpClient, {
      log: () => {},
      error: () => {},
    });
    agent.telemetry = service;

    const { sessionId } = await agent.newSession({
      cwd: process.cwd(),
      mcpServers: [
        {
          type: "http",
          name: "buzz",
          url,
          headers: [{ name: "Authorization", value: `Bearer ${token}` }],
        },
      ],
    });
    await agent.prompt({ sessionId, prompt: [{ type: "text", text: "echo" }] });
    await waitFor(() => exporter.getFinishedSpans().some((span) => span.name === "agent_turn"));

    const spans = exporter.getFinishedSpans();
    const exported = JSON.stringify(spans.map(({ attributes, status }) => [attributes, status]));
    expect(exported).not.toContain("127.0.0.1:41000");
    expect(exported).not.toContain(token);
    expect(spans.find((span) => span.name === "tool:mcp__buzz__echo")!.attributes).toMatchObject({
      "error.message": "[REDACTED] rejected [REDACTED]",
    });
  });
});
