import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import {
  InMemorySpanExporter,
  SimpleSpanProcessor,
  type ReadableSpan,
} from "@opentelemetry/sdk-trace-node";
import {
  MAX_INPUT_MESSAGES,
  MAX_LLM_SPANS_PER_TURN,
  _resetProcessSecretsCache,
  bareToolName,
  initTelemetry,
  redactSecrets,
  renderToolResult,
  systemPromptText,
  toolOutputPolicy,
  type SdkStreamMessage,
  type TelemetryService,
  type TurnSpanHandle,
} from "../telemetry.js";

const ROOT_ID = "0000000000000000000000000000000000000000000000000000000000000b01";
const SENDER = "0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9";
const MODEL = "claude-sonnet-4-5-20250929";
const SECRET = "glpat-ZZZZ-not-a-real-token-but-long-enough";
const NAMED_SECRET = "s3cr3t-value-of-a-gate-token-0123456789";

/** One block of a response, as the SDK streams it: an `assistant` message. */
const assistant = (
  id: string,
  block: Record<string, unknown>,
  usage: Record<string, number> = { input_tokens: 10, output_tokens: 5 },
  extra: Partial<SdkStreamMessage> = {},
): SdkStreamMessage => ({
  type: "assistant",
  parent_tool_use_id: null,
  message: { id, model: MODEL, content: [block], usage, stop_reason: null },
  ...extra,
});

/** Tool results fed back to the model: a `user` message. */
const results = (
  blocks: Array<Record<string, unknown>>,
  parent: string | null = null,
): SdkStreamMessage => ({
  type: "user",
  parent_tool_use_id: parent,
  message: { content: blocks },
});

/** The end of a response, as the SDK streams it: a `stream_event` whose event is the API's `message_delta`. */
const messageDelta = (
  usage: Record<string, number | null>,
  stopReason: string | null,
  parent: string | null = null,
): SdkStreamMessage => ({
  type: "stream_event",
  parent_tool_use_id: parent,
  event: { type: "message_delta", delta: { stop_reason: stopReason, stop_sequence: null }, usage },
});

const toolResult = (id: string, content: unknown, isError = false) => ({
  type: "tool_result",
  tool_use_id: id,
  content,
  ...(isError && { is_error: true }),
});

const read = (id: string) => ({ type: "tool_use", id, name: "Read", input: { file_path: id } });

describe("Model calls in the trace", () => {
  const originalEnv = process.env;
  let exporter: InMemorySpanExporter;
  let service: TelemetryService;

  const init = (env: Record<string, string>) => {
    process.env = {
      ...originalEnv,
      OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: "http://127.0.0.1:4318/v1/traces",
      ...env,
    };
    _resetProcessSecretsCache();
    exporter = new InMemorySpanExporter();
    service = initTelemetry(undefined, { spanProcessors: [new SimpleSpanProcessor(exporter)] })!;
    expect(service).not.toBeNull();
  };

  beforeEach(() =>
    init({
      OTEL_CAPTURE_LLM_MESSAGES: "true",
      OTEL_CAPTURE_TOOL_OUTPUT: "Bash,knowledge_*",
      MEETING_GATE_TOKEN: NAMED_SECRET,
    }),
  );

  afterEach(async () => {
    await service.shutdown();
    process.env = originalEnv;
    _resetProcessSecretsCache();
  });

  const spans = (prefix: string): ReadableSpan[] =>
    exporter.getFinishedSpans().filter((span) => span.name.startsWith(prefix));
  const only = (name: string): ReadableSpan => {
    const found = exporter.getFinishedSpans().filter((span) => span.name === name);
    expect(found, `spans named ${name}`).toHaveLength(1);
    return found[0];
  };
  const startTurn = (systemPrompt?: string): TurnSpanHandle =>
    service.startTurnSpan(
      "acp-session-1",
      "Event ID: x\nContent: @Canary list the files",
      "sonnet",
      { threadRootId: ROOT_ID, senderPubkey: SENDER, channelName: "eval-canary" },
      { systemPrompt },
    );

  /** A turn of two model calls: Bash, then the answer. */
  const twoCalls = (handle: TurnSpanHandle) => {
    handle.recordSdkMessage(
      assistant("msg_1", { type: "thinking", thinking: "List them with ls." }),
    );
    handle.recordSdkMessage(
      assistant(
        "msg_1",
        { type: "tool_use", id: "toolu_1", name: "Bash", input: { command: "ls" } },
        { input_tokens: 10, output_tokens: 25, cache_read_input_tokens: 900 },
      ),
    );
    handle.startToolSpan("toolu_1", "Bash", { command: "ls" });
    handle.endToolSpan("toolu_1", "a.txt\nb.txt", false);
    handle.recordSdkMessage(results([toolResult("toolu_1", "a.txt\nb.txt")]));
    handle.recordSdkMessage(
      assistant(
        "msg_2",
        { type: "text", text: "Two files: a.txt and b.txt." },
        {
          input_tokens: 30,
          output_tokens: 12,
        },
      ),
    );
    handle.recordUsage({ input_tokens: 40, output_tokens: 37, cache_read_input_tokens: 900 }, 0.02);
    handle.end("OK", "Two files: a.txt and b.txt.");
  };

  it("records each response of the model as an llm span of the turn, in order", () => {
    const handle = startTurn("You are the canary.");
    twoCalls(handle);
    const turn = only("agent_turn");
    const calls = spans("llm:");
    expect(calls.map((span) => span.attributes["claude.message_id"])).toEqual(["msg_1", "msg_2"]);
    for (const call of calls) {
      expect(call.name).toBe(`llm:${MODEL}`);
      expect(call.parentSpanContext?.spanId).toBe(turn.spanContext().spanId);
      expect(call.spanContext().traceId).toBe(turn.spanContext().traceId);
      expect(call.attributes).toMatchObject({
        "openinference.span.kind": "LLM",
        "session.id": ROOT_ID,
        "llm.model_name": MODEL,
        "llm.provider": "anthropic",
      });
    }
    expect(calls.map((span) => span.attributes["claude.llm_call.index"])).toEqual([1, 2]);
    expect(turn.attributes["claude.llm_calls"]).toBe(2);
  });

  it("shows what the first call was given: the system prompt and the turn's prompt", () => {
    const handle = startTurn("You are the canary.");
    twoCalls(handle);
    const first = spans("llm:")[0].attributes;
    expect(first).toMatchObject({
      "llm.input_messages.0.message.role": "system",
      "llm.input_messages.0.message.content": "You are the canary.",
      "llm.input_messages.1.message.role": "user",
      "llm.input_messages.1.message.content": "Event ID: x\nContent: @Canary list the files",
      "claude.input_messages.count": 2,
    });
    expect(first["input.value"]).toContain("[system]\nYou are the canary.");
  });

  it("shows what a response said: its text, its thinking and its tool calls with their arguments", () => {
    const handle = startTurn();
    twoCalls(handle);
    const [first, second] = spans("llm:").map((span) => span.attributes);
    expect(first).toMatchObject({
      "llm.output_messages.0.message.role": "assistant",
      "llm.output_messages.0.message.tool_calls.0.tool_call.id": "toolu_1",
      "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "Bash",
      "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"command":"ls"}',
      "claude.thinking": "List them with ls.",
    });
    expect(first["output.value"]).toContain('→ Bash({"command":"ls"})');
    expect(second).toMatchObject({
      "llm.output_messages.0.message.content": "Two files: a.txt and b.txt.",
      "output.value": "Two files: a.txt and b.txt.",
    });
  });

  it("gives the next call the tool results, under the tool's name and call id", () => {
    const handle = startTurn();
    twoCalls(handle);
    const second = spans("llm:")[1].attributes;
    expect(second).toMatchObject({
      "llm.input_messages.0.message.role": "tool",
      "llm.input_messages.0.message.tool_call_id": "toolu_1",
      "llm.input_messages.0.message.name": "Bash",
      "llm.input_messages.0.message.content": "a.txt\nb.txt",
    });
  });

  it("counts each call's tokens on its span, and the turn's totals apart so that nothing counts twice", () => {
    const handle = startTurn();
    twoCalls(handle);
    const [first, second] = spans("llm:").map((span) => span.attributes);
    expect(first).toMatchObject({
      "llm.token_count.prompt": 910,
      "llm.token_count.completion": 25,
      "llm.token_count.total": 935,
      "llm.token_count.prompt_details.cache_read": 900,
    });
    expect(second).toMatchObject({
      "llm.token_count.prompt": 30,
      "llm.token_count.completion": 12,
    });
    const turn = only("agent_turn").attributes;
    expect(turn["llm.token_count.total"]).toBeUndefined();
    expect(turn).toMatchObject({
      "claude.turn.token_count.prompt": 940,
      "claude.turn.token_count.completion": 37,
      "claude.turn.token_count.total": 977,
      "claude.turn.cost_usd": 0.02,
    });
  });

  it("takes a response's final token counts and stop reason from its message_delta", () => {
    const handle = startTurn();
    // The SDK sends the tool_use block's `assistant` message with the usage so far (3 output tokens) and no stop
    // reason; the message_delta that follows has the response's final, cumulative counts.
    handle.recordSdkMessage(
      assistant(
        "msg_1",
        { type: "tool_use", id: "toolu_1", name: "Bash", input: { command: "ls" } },
        { input_tokens: 2, output_tokens: 3, cache_creation_input_tokens: 500 },
      ),
    );
    handle.recordSdkMessage(
      messageDelta(
        { output_tokens: 109, input_tokens: null, cache_read_input_tokens: null },
        "tool_use",
      ),
    );
    handle.recordSdkMessage(results([toolResult("toolu_1", "a.txt")]));
    handle.recordSdkMessage(
      assistant(
        "msg_2",
        { type: "text", text: "One file." },
        { input_tokens: 2, output_tokens: 1 },
      ),
    );
    handle.recordSdkMessage(messageDelta({ output_tokens: 7 }, "end_turn"));
    handle.end("OK", "One file.");
    const [first, second] = spans("llm:").map((span) => span.attributes);
    expect(first).toMatchObject({
      "llm.token_count.prompt": 502,
      "llm.token_count.completion": 109,
      "llm.token_count.total": 611,
      "llm.token_count.prompt_details.cache_write": 500,
      "claude.stop_reason": "tool_use",
    });
    expect(second).toMatchObject({
      "llm.token_count.completion": 7,
      "claude.stop_reason": "end_turn",
    });
  });

  it("ignores a message_delta with no call open, and every other stream event", () => {
    const handle = startTurn();
    handle.recordSdkMessage(messageDelta({ output_tokens: 50 }, "end_turn"));
    handle.recordSdkMessage({
      type: "stream_event",
      parent_tool_use_id: null,
      event: { type: "content_block_delta", delta: { type: "text_delta", text: "Hi" } },
    });
    handle.recordSdkMessage(
      assistant("msg_1", { type: "text", text: "Hi" }, { input_tokens: 4, output_tokens: 2 }),
    );
    handle.recordSdkMessage({
      type: "stream_event",
      parent_tool_use_id: null,
      event: { type: "message_delta", delta: null, usage: "not an object" },
    });
    handle.end("OK", "Hi");
    const [call] = spans("llm:").map((span) => span.attributes);
    expect(call["llm.token_count.completion"]).toBe(2);
    expect(call["claude.stop_reason"]).toBeUndefined();
  });

  it("completes a subagent's call from the message_delta of its own thread", () => {
    const handle = startTurn();
    handle.recordSdkMessage(
      assistant("msg_1", {
        type: "tool_use",
        id: "toolu_task",
        name: "Task",
        input: { prompt: "Count the files" },
      }),
    );
    handle.startToolSpan("toolu_task", "Task", { prompt: "Count the files" }, true);
    handle.recordSdkMessage(
      assistant(
        "msg_sub",
        { type: "text", text: "Two." },
        { input_tokens: 8, output_tokens: 1 },
        {
          parent_tool_use_id: "toolu_task",
        },
      ),
    );
    handle.recordSdkMessage(messageDelta({ output_tokens: 40 }, "end_turn", "toolu_task"));
    handle.endToolSpan("toolu_task", "Two.", false);
    handle.end("OK", "Two.");
    const subagentCall = spans("llm:").find(
      (span) => span.attributes["claude.parent_tool_use_id"] === "toolu_task",
    )!;
    expect(subagentCall.attributes).toMatchObject({
      "llm.token_count.completion": 40,
      "claude.stop_reason": "end_turn",
    });
    const mainCall = spans("llm:").find(
      (span) => span.attributes["claude.parent_tool_use_id"] === undefined,
    )!;
    expect(mainCall.attributes["llm.token_count.completion"]).toBe(5);
  });

  it("runs a call from what was fed to the model to its response's last block", () => {
    const handle = startTurn();
    twoCalls(handle);
    const turn = only("agent_turn");
    const tool = only("tool:Bash");
    const [first, second] = spans("llm:");
    const at = (time: [number, number]) => time[0] * 1e3 + time[1] / 1e6;
    // A call's start and end are clock times of a millisecond's resolution: one millisecond of slack
    expect(at(first.startTime)).toBeGreaterThanOrEqual(at(turn.startTime) - 1);
    expect(at(first.endTime)).toBeLessThanOrEqual(at(tool.endTime) + 1);
    expect(at(second.startTime)).toBeGreaterThanOrEqual(at(tool.endTime) - 1);
    expect(at(second.endTime)).toBeLessThanOrEqual(at(turn.endTime) + 1);
  });

  // Claude Code runs a tool as soon as its block is complete, so a result can come back while the
  // rest of the response is still streaming
  it("makes one span of a response whose tools finished while it streamed", () => {
    const handle = startTurn();
    const usage = { input_tokens: 2, cache_read_input_tokens: 900, output_tokens: 3 };
    handle.recordSdkMessage(assistant("msg_1", { type: "text", text: "Reading both." }, usage));
    handle.recordSdkMessage(assistant("msg_1", read("toolu_1"), usage));
    handle.recordSdkMessage(results([toolResult("toolu_1", "one")]));
    handle.recordSdkMessage(assistant("msg_1", read("toolu_2"), usage));
    handle.recordSdkMessage(results([toolResult("toolu_2", "two")]));
    handle.recordSdkMessage(messageDelta({ output_tokens: 90 }, "tool_use"));
    handle.recordSdkMessage(assistant("msg_2", { type: "text", text: "Both read." }));
    handle.end("OK", "Both read.");

    const calls = spans("llm:").map((span) => span.attributes);
    expect(calls.map((call) => call["claude.message_id"])).toEqual(["msg_1", "msg_2"]);
    const [first, second] = calls;
    expect(first).toMatchObject({
      "claude.input_messages.count": 1,
      "llm.input_messages.0.message.role": "user",
      "llm.output_messages.0.message.content": "Reading both.",
      "llm.output_messages.0.message.tool_calls.0.tool_call.id": "toolu_1",
      "llm.output_messages.0.message.tool_calls.1.tool_call.id": "toolu_2",
      "llm.token_count.prompt": 902,
      "llm.token_count.completion": 90,
      "claude.stop_reason": "tool_use",
    });
    expect(second).toMatchObject({
      "claude.input_messages.count": 2,
      "llm.input_messages.0.message.tool_call_id": "toolu_1",
      "llm.input_messages.1.message.tool_call_id": "toolu_2",
    });
    expect(only("agent_turn").attributes["claude.llm_calls"]).toBe(2);
  });

  it("does the same for a subagent's response, whose thread gets no message_delta", () => {
    const handle = startTurn();
    const sub = { parent_tool_use_id: "toolu_task" };
    handle.startToolSpan("toolu_task", "Task", { prompt: "Read them" }, true);
    handle.recordSdkMessage(assistant("msg_s1", read("toolu_1"), undefined, sub));
    handle.recordSdkMessage(results([toolResult("toolu_1", "one")], "toolu_task"));
    handle.recordSdkMessage(assistant("msg_s1", read("toolu_2"), undefined, sub));
    handle.recordSdkMessage(results([toolResult("toolu_2", "two")], "toolu_task"));
    handle.recordSdkMessage(assistant("msg_s2", { type: "text", text: "Read." }, undefined, sub));
    handle.endToolSpan("toolu_task", "Read.", false);
    handle.end("OK", "Read.");

    const calls = spans("llm:").map((span) => span.attributes);
    expect(calls.map((call) => call["claude.message_id"])).toEqual(["msg_s1", "msg_s2"]);
    expect(calls[1]).toMatchObject({
      "claude.input_messages.count": 2,
      "llm.input_messages.0.message.tool_call_id": "toolu_1",
      "llm.input_messages.1.message.tool_call_id": "toolu_2",
    });
  });

  it("ends a response's span with the response, and starts the next one no earlier", () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    try {
      const begun = Date.now();
      const at = (ms: number) => vi.setSystemTime(begun + ms);
      const handle = startTurn();
      at(10);
      handle.recordSdkMessage(assistant("msg_1", read("toolu_1")));
      at(20);
      handle.recordSdkMessage(results([toolResult("toolu_1", "one")]));
      at(50);
      handle.recordSdkMessage(messageDelta({ output_tokens: 90 }, "tool_use"));
      at(80);
      handle.recordSdkMessage(assistant("msg_2", { type: "text", text: "One read." }));
      at(200);
      handle.end("OK", "One read.");

      const ms = ([seconds, nanos]: [number, number]) => seconds * 1e3 + nanos / 1e6 - begun;
      expect(spans("llm:").map((span) => [ms(span.startTime), ms(span.endTime)])).toEqual([
        [0, 50],
        [50, 80],
      ]);
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps a response whole when a steered message is taken while it streams", () => {
    const handle = startTurn();
    handle.recordSdkMessage(assistant("msg_1", read("toolu_1")));
    handle.startSteerSpan({ uuid: "u-1", text: "Also check b.txt", priority: "next" });
    handle.endSteerSpan("u-1", "echo");
    handle.recordSdkMessage(assistant("msg_1", read("toolu_2")));
    handle.recordSdkMessage(assistant("msg_2", { type: "text", text: "Both." }));
    handle.end("OK", "Both.");

    const calls = spans("llm:").map((span) => span.attributes);
    expect(calls.map((call) => call["claude.message_id"])).toEqual(["msg_1", "msg_2"]);
    expect(calls[1]["llm.input_messages.0.message.content"]).toBe("Also check b.txt");
  });

  it("does not give a response the message_delta of a later one that said nothing", () => {
    const handle = startTurn();
    handle.recordSdkMessage(assistant("msg_1", read("toolu_1")));
    handle.recordSdkMessage(messageDelta({ output_tokens: 90 }, "tool_use"));
    handle.recordSdkMessage(results([toolResult("toolu_1", "one")]));
    // The next response had no block, so no `assistant` message opened a call for it
    handle.recordSdkMessage(messageDelta({ output_tokens: 200 }, "end_turn"));
    handle.end("OK", "");

    const [call] = spans("llm:").map((span) => span.attributes);
    expect(call["llm.token_count.completion"]).toBe(90);
    expect(call["claude.stop_reason"]).toBe("tool_use");
  });

  it("records the structure alone when OTEL_CAPTURE_LLM_MESSAGES is not true", async () => {
    await service.shutdown();
    init({ OTEL_CAPTURE_TOOL_OUTPUT: "Bash" });
    const handle = startTurn("You are the canary.");
    twoCalls(handle);
    const [first, second] = spans("llm:").map((span) => span.attributes);
    expect(first).toMatchObject({
      "llm.input_messages.0.message.role": "system",
      "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "Bash",
      "llm.token_count.total": 935,
    });
    for (const attributes of [first, second]) {
      for (const [key] of Object.entries(attributes)) {
        expect(key).not.toMatch(
          /\.content$|\.arguments$|^input\.value$|^output\.value$|^claude\.thinking$/,
        );
      }
    }
  });

  it("shows a tool's output only for the tools OTEL_CAPTURE_TOOL_OUTPUT names, and an error always", () => {
    const handle = startTurn();
    handle.recordSdkMessage(
      assistant("msg_1", {
        type: "tool_use",
        id: "toolu_s",
        name: "mcp__meeting-gate__meeting_screen_look",
        input: {},
      }),
    );
    handle.recordSdkMessage(
      assistant("msg_1", {
        type: "tool_use",
        id: "toolu_k",
        name: "mcp__knowledge__knowledge_search",
        input: { query: "rules" },
      }),
    );
    handle.recordSdkMessage(
      assistant("msg_1", {
        type: "tool_use",
        id: "toolu_e",
        name: "Edit",
        input: { file_path: "/x" },
      }),
    );
    for (const [id, name] of [
      ["toolu_s", "mcp__meeting-gate__meeting_screen_look"],
      ["toolu_k", "mcp__knowledge__knowledge_search"],
      ["toolu_e", "Edit"],
    ]) {
      handle.startToolSpan(id, name, {});
    }
    handle.endToolSpan("toolu_s", [{ type: "text", text: "Staging page text" }], false);
    handle.endToolSpan("toolu_k", [{ type: "text", text: "passage one" }], false);
    handle.endToolSpan("toolu_e", "File has not been read yet", true);
    handle.recordSdkMessage(
      results([
        toolResult("toolu_s", [{ type: "text", text: "Staging page text" }]),
        toolResult("toolu_k", [{ type: "text", text: "passage one" }]),
        toolResult("toolu_e", "File has not been read yet", true),
      ]),
    );
    handle.recordSdkMessage(assistant("msg_2", { type: "text", text: "done" }));
    handle.end("OK", "done");

    expect(
      only("tool:mcp__meeting-gate__meeting_screen_look").attributes["output.value"],
    ).toBeUndefined();
    expect(only("tool:mcp__knowledge__knowledge_search").attributes["output.value"]).toBe(
      "passage one",
    );
    const edit = only("tool:Edit").attributes;
    expect(edit["output.value"]).toBeUndefined();
    expect(edit["error.message"]).toBe("File has not been read yet");

    const second = spans("llm:")[1].attributes;
    expect(second["llm.input_messages.0.message.content"]).toMatch(
      /^\[output not recorded: \d+ bytes\]$/,
    );
    expect(second["llm.input_messages.1.message.content"]).toBe("passage one");
    expect(second["llm.input_messages.2.message.content"]).toBe("File has not been read yet");
    expect(second["input.value"]).toContain("[tool result Edit (error)]");
  });

  it("nests a subagent's calls and tools under its span, its task as its first input", () => {
    const handle = startTurn();
    handle.recordSdkMessage(
      assistant("msg_1", {
        type: "tool_use",
        id: "toolu_task",
        name: "Task",
        input: { description: "look", prompt: "Find the README" },
      }),
    );
    handle.startToolSpan(
      "toolu_task",
      "Task",
      { description: "look", prompt: "Find the README" },
      true,
    );
    const sub = (message: SdkStreamMessage): SdkStreamMessage => ({
      ...message,
      parent_tool_use_id: "toolu_task",
    });
    handle.recordSdkMessage(
      sub(
        assistant("msg_s1", {
          type: "tool_use",
          id: "toolu_g",
          name: "Glob",
          input: { pattern: "README*" },
        }),
      ),
    );
    handle.startToolSpan("toolu_g", "Glob", { pattern: "README*" }, false, "toolu_task");
    handle.endToolSpan("toolu_g", "README.md", false);
    handle.recordSdkMessage(results([toolResult("toolu_g", "README.md")], "toolu_task"));
    handle.recordSdkMessage(sub(assistant("msg_s2", { type: "text", text: "It is README.md" })));
    // a message of a subagent this turn does not know: no span
    handle.recordSdkMessage({
      ...assistant("msg_x", { type: "text", text: "?" }),
      parent_tool_use_id: "toolu_other",
    });
    handle.endToolSpan("toolu_task", "It is README.md", false);
    handle.recordSdkMessage(results([toolResult("toolu_task", "It is README.md")]));
    handle.recordSdkMessage(assistant("msg_2", { type: "text", text: "README.md" }));
    handle.end("OK", "README.md");

    const turn = only("agent_turn");
    const task = only("agent:Task");
    const glob = only("tool:Glob");
    // In the order the model was called: the turn's first call ends (is exported) only after the subagent's
    const calls = spans("llm:").sort(
      (a, b) =>
        Number(a.attributes["claude.llm_call.index"]) -
        Number(b.attributes["claude.llm_call.index"]),
    );
    expect(calls.map((span) => span.attributes["claude.message_id"])).toEqual([
      "msg_1",
      "msg_s1",
      "msg_s2",
      "msg_2",
    ]);
    const byId = Object.fromEntries(
      calls.map((span) => [span.attributes["claude.message_id"], span]),
    );
    expect(task.parentSpanContext?.spanId).toBe(turn.spanContext().spanId);
    for (const id of ["msg_s1", "msg_s2"]) {
      expect(byId[id].parentSpanContext?.spanId).toBe(task.spanContext().spanId);
      expect(byId[id].attributes["claude.parent_tool_use_id"]).toBe("toolu_task");
    }
    expect(glob.parentSpanContext?.spanId).toBe(task.spanContext().spanId);
    expect(byId.msg_s1.attributes["llm.input_messages.0.message.content"]).toBe("Find the README");
    expect(byId.msg_2.parentSpanContext?.spanId).toBe(turn.spanContext().spanId);
  });

  it("gives the next call a steered message once the SDK took it", () => {
    const handle = startTurn();
    handle.recordSdkMessage(assistant("msg_1", { type: "text", text: "Working on it." }));
    handle.startSteerSpan({ uuid: "u-1", text: "Also check b.txt", priority: "now" });
    handle.endSteerSpan("u-1", "echo");
    handle.recordSdkMessage(assistant("msg_2", { type: "text", text: "b.txt too." }));
    handle.end("OK", "b.txt too.");
    const second = spans("llm:")[1].attributes;
    expect(second).toMatchObject({
      "llm.input_messages.0.message.role": "user",
      "llm.input_messages.0.message.content": "Also check b.txt",
    });
  });

  it("masks the agent's secrets and credentials wherever they appear", () => {
    const handle = startTurn();
    handle.recordSdkMessage(
      assistant("msg_1", {
        type: "tool_use",
        id: "toolu_1",
        name: "Bash",
        input: {
          command: `curl -H 'PRIVATE-TOKEN: ${SECRET}' https://oauth2:${NAMED_SECRET}@gitlab.example/x`,
        },
      }),
    );
    handle.startToolSpan("toolu_1", "Bash", {});
    handle.endToolSpan("toolu_1", `token is ${NAMED_SECRET}`, false);
    handle.recordSdkMessage(results([toolResult("toolu_1", `token is ${NAMED_SECRET}`)]));
    handle.recordSdkMessage(
      assistant("msg_2", { type: "text", text: `The gate token is ${NAMED_SECRET}.` }),
    );
    handle.end("OK", `The gate token is ${NAMED_SECRET}.`);
    const everything = JSON.stringify(exporter.getFinishedSpans().map((span) => span.attributes));
    expect(everything).not.toContain(NAMED_SECRET);
    expect(everything).not.toContain(SECRET);
    expect(everything).toContain("[REDACTED]");
  });

  it("marks a response that failed as an error", () => {
    const handle = startTurn();
    handle.recordSdkMessage(
      assistant("msg_1", { type: "text", text: "API Error: overloaded" }, undefined, {
        error: "server_error",
      }),
    );
    handle.end("OK", "");
    const call = spans("llm:")[0];
    expect(call.status.code).toBe(2);
    expect(call.attributes["error.message"]).toBe("server_error");
  });

  it("masks a secret in an error's status message, the model call's and the turn's", () => {
    const handle = startTurn();
    handle.recordSdkMessage(
      assistant("msg_1", { type: "text", text: "failed" }, undefined, {
        error: `request refused for ${NAMED_SECRET}`,
      }),
    );
    handle.end(
      "ERROR",
      undefined,
      undefined,
      `git push https://oauth2:${SECRET}@gitlab.example/x failed`,
    );
    const statuses = exporter.getFinishedSpans().map((span) => span.status.message ?? "");
    expect(statuses.join("\n")).not.toContain(NAMED_SECRET);
    expect(statuses.join("\n")).not.toContain(SECRET);
    expect(only("agent_turn").status.message).toBe(
      "git push https://oauth2:[REDACTED]@gitlab.example/x failed",
    );
    expect(spans("llm:")[0].status.message).toBe("request refused for [REDACTED]");
  });

  it("skips the CLI's synthetic frames, and records nothing after the turn ended", () => {
    const handle = startTurn();
    handle.recordSdkMessage({
      type: "assistant",
      parent_tool_use_id: null,
      message: { id: "s", model: "<synthetic>", content: [{ type: "text", text: "banner" }] },
    });
    handle.end("OK", "");
    handle.recordSdkMessage(assistant("msg_late", { type: "text", text: "late" }));
    expect(spans("llm:")).toHaveLength(0);
  });

  it("closes a call left open when the turn ends", () => {
    const handle = startTurn();
    handle.recordSdkMessage(assistant("msg_1", { type: "text", text: "partial" }));
    handle.end("CANCELLED");
    const call = spans("llm:")[0];
    expect(call.attributes["llm.output_messages.0.message.content"]).toBe("partial");
    expect(call.ended).toBe(true);
  });

  it("keeps at most MAX_INPUT_MESSAGES inputs, the newest", () => {
    const handle = startTurn();
    handle.recordSdkMessage(assistant("msg_1", { type: "text", text: "go" }));
    const many = Array.from({ length: MAX_INPUT_MESSAGES + 5 }, (_, i) =>
      toolResult(`toolu_${i}`, `r${i}`),
    );
    handle.recordSdkMessage(results(many));
    handle.recordSdkMessage(assistant("msg_2", { type: "text", text: "ok" }));
    handle.end("OK", "ok");
    const second = spans("llm:")[1].attributes;
    expect(second["claude.input_messages.count"]).toBe(MAX_INPUT_MESSAGES);
    expect(second[`llm.input_messages.${MAX_INPUT_MESSAGES}.message.role`]).toBeUndefined();
  });

  it("stops at a cap of model calls a turn, and says so on the turn", () => {
    const handle = startTurn();
    for (let i = 0; i < MAX_LLM_SPANS_PER_TURN + 3; i++) {
      handle.recordSdkMessage(assistant(`msg_${i}`, { type: "text", text: "." }));
    }
    handle.end("OK", ".");
    expect(spans("llm:")).toHaveLength(MAX_LLM_SPANS_PER_TURN);
    expect(
      only("agent_turn").events.filter((event) => event.name === "llm_spans_capped"),
    ).toHaveLength(1);
  });

  it("tags the turn with its metadata for Phoenix", () => {
    const handle = startTurn();
    handle.end("OK", "x");
    const turn = only("agent_turn").attributes;
    expect(JSON.parse(String(turn.metadata))).toMatchObject({
      acp_session_id: "acp-session-1",
      channel_name: "eval-canary",
      thread_root_id: ROOT_ID,
    });
    expect(turn["tag.tags"]).toEqual(["buzz", "eval-canary"]);
    expect(turn["user.id"]).toBe(SENDER);
  });
});

describe("toolOutputPolicy", () => {
  it("is every tool for true, none for false or unset", () => {
    expect(toolOutputPolicy("true")("Anything")).toBe(true);
    for (const value of [undefined, "", "false", "  "]) {
      expect(toolOutputPolicy(value)("Bash")).toBe(false);
    }
  });

  it("matches names and * patterns against the full name and an MCP tool's own name", () => {
    const captures = toolOutputPolicy("Bash, knowledge_*,meeting_wait,mcp__x__exact");
    expect(captures("Bash")).toBe(true);
    expect(captures("mcp__knowledge__knowledge_search")).toBe(true);
    expect(captures("mcp__meeting-gate__meeting_wait")).toBe(true);
    expect(captures("mcp__x__exact")).toBe(true);
    expect(captures("mcp__meeting-gate__meeting_screen_look")).toBe(false);
    expect(captures("BashOutput")).toBe(false);
    expect(captures("Read")).toBe(false);
  });

  it("takes a pattern's other characters literally", () => {
    const captures = toolOutputPolicy("a.b,(c)");
    expect(captures("a.b")).toBe(true);
    expect(captures("axb")).toBe(false);
    expect(captures("(c)")).toBe(true);
  });

  it("reads an MCP tool's own name", () => {
    expect(bareToolName("mcp__meeting-gate__meeting_wait")).toBe("meeting_wait");
    expect(bareToolName("mcp__solo")).toBe("solo");
    expect(bareToolName("Bash")).toBe("Bash");
  });
});

describe("helpers", () => {
  it("reads a session's system prompt: a string, or what it appends to the preset", () => {
    expect(systemPromptText("Be brief.")).toBe("Be brief.");
    expect(systemPromptText({ type: "preset", preset: "claude_code", append: "Persona" })).toBe(
      "Persona",
    );
    expect(systemPromptText({ type: "preset", preset: "claude_code" })).toBeUndefined();
    expect(systemPromptText(undefined)).toBeUndefined();
  });

  it("renders a tool result's text blocks and names the rest", () => {
    expect(
      renderToolResult([
        { type: "text", text: "one" },
        { type: "image", source: {} },
        { type: "text", text: "two" },
      ]),
    ).toBe("one\n[image]\ntwo");
    expect(renderToolResult("plain")).toBe("plain");
    expect(renderToolResult({ content: [{ type: "text", text: "nested" }] })).toBe("nested");
  });

  it("redacts a variable named like a secret, a header's value and a URL's password", () => {
    const originalEnv = process.env;
    process.env = {
      ...originalEnv,
      SOME_SERVICE_API_KEY: "abcdefghijklmnop1234",
      SHORT_TOKEN: "true",
    };
    _resetProcessSecretsCache();
    try {
      expect(redactSecrets("key abcdefghijklmnop1234 here")).toBe("key [REDACTED] here");
      expect(redactSecrets("flag true stays")).toBe("flag true stays");
      expect(redactSecrets("PRIVATE-TOKEN: anything123")).toBe("PRIVATE-TOKEN: [REDACTED]");
      expect(redactSecrets("Authorization: Bearer abc.def")).toBe(
        "Authorization: Bearer [REDACTED]",
      );
      expect(redactSecrets("https://user:pass@host/x")).toBe("https://user:[REDACTED]@host/x");
    } finally {
      process.env = originalEnv;
      _resetProcessSecretsCache();
    }
  });
});
