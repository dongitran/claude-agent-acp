/**
 * Phoenix tracing (`telemetry.ts`) of an ACP v2 session, with the spans that
 * the v1 core records.
 *
 * The work of a prompt is one `agent_turn` span, with the `llm` and tool spans
 * of the SDK's messages under it. A prompt that Claude Code takes into that
 * work is a `steer` span under it. A prompt with priority `later` waits for
 * the open turn and gets an `agent_turn` of its own, unless Claude Code takes
 * it into that turn after all. Work that no prompt started has no span: a
 * cycle that Claude Code starts on its own, or the adapter's idle compaction.
 */
import {
  RequestError,
  type ContentBlock,
  type PromptRequest,
} from "@agentclientprotocol/sdk/unstable";
import type {
  SDKAssistantMessage,
  SDKMessage,
  SDKResultMessage,
  SDKUserMessage,
  SDKUserMessageReplay,
} from "@anthropic-ai/claude-agent-sdk";
import type { Logger } from "../logger.js";
import { AUTONOMOUS_RESULT_ORIGINS } from "../result-end.js";
import { shouldEmitToolCall } from "../sdk-to-acp.js";
import {
  parseNostrContext,
  parseSteeredMessage,
  promptTraceText,
  type TelemetryService,
  type TurnSpanHandle,
} from "../telemetry.js";
import { isPlaceholderResult } from "./outcome.js";

/** A prompt that went to Claude Code. */
type Pushed = {
  prompt: PromptRequest["prompt"];
  priority: SDKUserMessage["priority"];
  arrivedAt: number;
};

type TracedTurn = {
  span: TurnSpanHandle;
  /** The prompt that the span is of. */
  owner: string;
  /**
   * Whether Claude Code took the owner in. Only the messages after that are
   * recorded: it sends the prompt's `started` frame before the prompt's output.
   */
  taken: boolean;
  /** The owner and the prompts steered into its turn. */
  prompts: Set<string>;
  /** The steered prompts that Claude Code has not taken in yet. */
  steers: Map<string, Pushed>;
  /** The text of the main conversation's answer. */
  answer: string;
};

export class TurnTrace {
  private turn: TracedTurn | undefined;
  /** The prompts without a span: each starts one when Claude Code takes it in. */
  private readonly waiting = new Map<string, Pushed>();

  constructor(
    private readonly telemetry: TelemetryService,
    private readonly sessionId: string,
    private readonly logger: Logger,
    private readonly context: {
      systemPrompt: string | undefined;
      model: () => string;
      /** See `V2Session.traceSecrets`. */
      secrets: ReadonlySet<string>;
    },
  ) {}

  /** The prompt `uuid` went to Claude Code. `busy`: a turn of Claude Code is open. */
  pushed(
    uuid: string,
    prompt: PromptRequest["prompt"],
    priority: SDKUserMessage["priority"],
    busy: boolean,
  ): void {
    this.safely(() => {
      const pushed = { prompt, priority, arrivedAt: Date.now() };
      if (this.turn && priority !== "later") this.steer(this.turn, uuid, pushed);
      else if (!this.turn && !busy) this.turn = this.start(uuid, pushed);
      else this.waiting.set(uuid, pushed);
    });
  }

  /** Claude Code took in the prompt `uuid`: its `started` frame or its echo. */
  promptTaken(uuid: string): void {
    this.safely(() => {
      const waited = this.waiting.get(uuid);
      this.waiting.delete(uuid);
      if (waited) {
        if (!this.turn) this.turn = this.start(uuid, waited);
        // It waited for a turn of its own, and Claude Code folded it into this one.
        else this.steer(this.turn, uuid, waited);
      }
      const turn = this.turn;
      if (!turn) return;
      if (uuid === turn.owner) turn.taken = true;
      else if (turn.steers.delete(uuid)) turn.span.endSteerSpan(uuid, "echo");
    });
  }

  /** The prompt `uuid` got an error instead of being taken in. */
  promptFailed(uuid: string, error: unknown): void {
    this.safely(() => {
      this.waiting.delete(uuid);
      const turn = this.turn;
      turn?.steers.delete(uuid);
      if (!turn || turn.taken || uuid !== turn.owner) return;
      // The turns of the prompts steered into it are still to come.
      for (const [steered, pushed] of turn.steers) this.waiting.set(steered, pushed);
      if (error instanceof RequestError && error.code === RequestError.requestCancelled().code) {
        this.end("CANCELLED");
      } else {
        this.end("ERROR", error instanceof Error ? error.message : String(error));
      }
    });
  }

  /** A message of the SDK's stream, in its order. */
  message(message: SDKMessage): void {
    const turn = this.turn;
    if (!turn?.taken) return;
    this.safely(() => {
      if (message.type === "assistant") this.assistant(turn.span, message);
      else if (message.type === "user") this.user(turn.span, message);
      else if (message.type === "result") this.result(turn, message);
      else if (message.type === "stream_event" && message.event.type === "message_delta") {
        turn.span.recordSdkMessage(message);
      }
    });
  }

  /** Text of the main conversation that went to the client. */
  answerText(content: ContentBlock): void {
    if (this.turn?.taken && content.type === "text") this.turn.answer += content.text;
  }

  /** The open turn ended: `stopReason` and `error` are what its idle reports. */
  turnEnded(idle: { stopReason?: string | null; error?: { message: string } | null }): void {
    const { stopReason, error } = idle;
    this.safely(() => {
      if (!this.turn?.taken) return;
      if (stopReason === "cancelled") this.end("CANCELLED");
      else if (stopReason === "error") this.end("ERROR", error?.message);
      else this.end("OK", this.turn.answer);
    });
  }

  private start(uuid: string, { prompt }: Pushed): TracedTurn {
    const { text, allText } = promptTraceText(prompt);
    const span = this.telemetry.startTurnSpan(
      this.sessionId,
      text,
      this.context.model(),
      parseNostrContext(allText),
      { systemPrompt: this.context.systemPrompt, secrets: this.context.secrets },
    );
    return {
      span,
      owner: uuid,
      taken: false,
      prompts: new Set([uuid]),
      steers: new Map(),
      answer: "",
    };
  }

  private steer(turn: TracedTurn, uuid: string, pushed: Pushed): void {
    const { text, allText } = promptTraceText(pushed.prompt);
    turn.prompts.add(uuid);
    turn.steers.set(uuid, pushed);
    turn.span.startSteerSpan({
      uuid,
      text,
      priority: pushed.priority ?? "next",
      nostrMeta: parseSteeredMessage(allText),
      arrivedAt: pushed.arrivedAt,
    });
  }

  private assistant(span: TurnSpanHandle, message: SDKAssistantMessage): void {
    span.recordSdkMessage(message);
    for (const block of message.message.content) {
      if (
        block.type === "tool_use" ||
        block.type === "server_tool_use" ||
        block.type === "mcp_tool_use"
      ) {
        if (!shouldEmitToolCall(block.name)) continue;
        span.startToolSpan(
          block.id,
          block.name,
          block.input,
          block.name === "Agent" || block.name === "Task",
          message.parent_tool_use_id ?? undefined,
        );
      } else if ("tool_use_id" in block) {
        // A server tool's result comes in the reply that called it.
        const isError = "is_error" in block && block.is_error === true;
        span.endToolSpan(block.tool_use_id, block.content, isError);
      }
    }
  }

  private user(span: TurnSpanHandle, message: SDKUserMessage | SDKUserMessageReplay): void {
    // A prompt's echo is not something that was fed back to the model.
    if ("isReplay" in message && message.isReplay) return;
    span.recordSdkMessage(message);
    const { content } = message.message;
    if (!Array.isArray(content)) return;
    for (const block of content) {
      if (block.type === "tool_result") {
        span.endToolSpan(block.tool_use_id, block.content, block.is_error === true);
      }
    }
  }

  private result(turn: TracedTurn, message: SDKResultMessage): void {
    if (isPlaceholderResult(message)) return;
    const served =
      message.user_message_uuids ?? (message.user_message_uuid ? [message.user_message_uuid] : []);
    // A steered prompt that the result names was taken, even without its echo.
    for (const uuid of served) {
      if (turn.steers.delete(uuid)) turn.span.endSteerSpan(uuid, "result");
    }
    // A cycle that Claude Code started on its own is not the turn's, unless it
    // answers one of its prompts.
    const autonomous = message.origin != null && AUTONOMOUS_RESULT_ORIGINS.has(message.origin.kind);
    if (!autonomous || served.some((uuid) => turn.prompts.has(uuid))) {
      turn.span.recordUsage(message.usage, message.total_cost_usd);
    }
  }

  private end(status: "OK" | "ERROR" | "CANCELLED", outputOrError?: string): void {
    const turn = this.turn;
    this.turn = undefined;
    turn?.span.end(status, outputOrError);
    this.telemetry.backgroundFlush(1500);
  }

  /** Tracing never changes how the session serves a prompt or reads Claude Code. */
  private safely(record: () => void): void {
    try {
      record();
    } catch (error) {
      this.logger.error(`Session ${this.sessionId}: could not record the turn's trace: ${error}`);
    }
  }
}
