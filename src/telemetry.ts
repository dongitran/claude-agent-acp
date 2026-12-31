import { trace, context, SpanStatusCode, type Span } from "@opentelemetry/api";
import {
  NodeTracerProvider,
  BatchSpanProcessor,
  type SpanProcessor,
} from "@opentelemetry/sdk-trace-node";
import { resourceFromAttributes } from "@opentelemetry/resources";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { ATTR_SERVICE_NAME } from "@opentelemetry/semantic-conventions";
import type { Logger } from "./logger.js";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

// Secret sanitization patterns
const PREFIXED_PATTERNS = [
  /nsec1[0-9a-z]{58}/gi, // with /i flag against Bech32 uppercase evasion
  /sk-ant-[0-9a-zA-Z_.-]+/g,
  /\bgl(pat|rt|dt|ptt|cbt|oas)-[0-9a-zA-Z_-]+/g,
  /\bgh[pousr]_[0-9a-zA-Z]{36}\b/g,
  /ya29\.[0-9a-zA-Z_-]+/g,
  /1\/\/[0-9a-zA-Z_-]+/g,
  /\beyJ[a-zA-Z0-9_-]{10,}\.eyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]+/g,
];

/** Secrets known by where they stand: an HTTP header's value, the password of a URL. */
const CONTEXT_PATTERNS: Array<[RegExp, string]> = [
  [/(PRIVATE-TOKEN:\s*)[^\s"'\\]+/gi, "$1[REDACTED]"],
  [/(Authorization:\s*(?:Bearer|Basic|token)\s+)[^\s"'\\]+/gi, "$1[REDACTED]"],
  [/(\bhttps?:\/\/[^\s:@/"'\\]+:)[^\s@/"'\\]+@/gi, "$1[REDACTED]@"],
];

/**
 * Names of the environment variables whose values are secrets beyond the list below: an agent gets its secrets in its
 * environment under names such as GITLAB_TOKEN_<ID> or a service's API key, and none of them may reach a trace,
 * whichever tool prints it.
 */
const SECRET_ENV_NAME =
  /(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|PRIVATE_KEY|NSEC|CREDENTIAL|_KEY_B64|AUTH_TAG)/i;
/** A value shorter than this is not taken from a variable named like a secret: "true", a port, a short id. */
const MIN_NAMED_SECRET_CHARS = 12;
/** A value of an MCP server's config that is shorter than this stays: "1", "true". */
const MIN_MCP_SECRET_CHARS = 8;

let cachedProcessSecrets: string[] | null = null;

export function _resetProcessSecretsCache(): void {
  cachedProcessSecrets = null;
}

function getProcessSecrets(): string[] {
  if (cachedProcessSecrets !== null) {
    return cachedProcessSecrets;
  }
  const secrets: string[] = [];
  const sensitiveKeys = [
    "ANTHROPIC_API_KEY",
    "BUZZ_PRIVATE_KEY",
    "GITLAB_TOKEN",
    "AGY_OAUTH_TOKEN_B64",
    "PHOENIX_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "MEETING_GATE_TOKEN",
  ];

  for (const [key, val] of Object.entries(process.env)) {
    if (!val || typeof val !== "string" || val.length < 8) continue;
    const named = SECRET_ENV_NAME.test(key) && val.length >= MIN_NAMED_SECRET_CHARS;
    if (!sensitiveKeys.includes(key) && !named) continue;
    secrets.push(val);
    // A key of several lines (a PEM file) can be printed a line at a time
    for (const line of val.split(/\r?\n/)) {
      if (line.length >= 16 && line !== val) secrets.push(line);
    }
    try {
      const b64 = Buffer.from(val).toString("base64");
      if (b64.length >= 8) {
        secrets.push(b64);
      }
    } catch {
      // ignore
    }
  }

  // Deduplicate and sort descending by length to replace longer strings first
  cachedProcessSecrets = Array.from(new Set(secrets)).sort((a, b) => b.length - a.length);
  return cachedProcessSecrets;
}

/**
 * What no span may hold of a session's MCP servers: of each one that is reached at a URL, the URL, its origin and host,
 * the values of its query and its header values, with and without the `Bearer` of a credential. Claude Code (2.1.355)
 * quotes the origin when a server answers 404 ("MCP endpoint not found at http://127.0.0.1:41000"), and a server can
 * quote its token in an error of its own.
 *
 * The servers of `_meta.claudeCode.options.mcpServers` are the client's JSON, and a session starts with other types in
 * it than declared. This skips what it cannot read and never throws.
 */
export function mcpSecrets(servers?: Record<string, unknown> | null): Set<string> {
  const values: string[] = [];
  for (const server of Object.values(servers ?? {})) {
    const { url, headers } = (server ?? {}) as { url?: unknown; headers?: unknown };
    if (typeof url !== "string") continue;
    values.push(url);
    if (URL.canParse(url)) {
      const { href, origin, host, port, searchParams } = new URL(url);
      values.push(href, origin, ...searchParams.values());
      // Without a port the host is a public name, such as `api.example.com`.
      if (port) values.push(host);
    }
    for (const value of Object.values(headers ?? {})) {
      if (typeof value !== "string") continue;
      // The server gets it without the white space around it.
      const sent = value.trim();
      values.push(value, sent, sent.replace(/^(Bearer|Basic|token)\s+/i, ""));
    }
  }
  return new Set(values.filter((value) => value.length >= MIN_MCP_SECRET_CHARS));
}

/** `secrets`: more values to hide than the process's own, such as a session's `mcpSecrets`. */
export function redactSecrets(input: unknown, secrets: Iterable<string> = []): string {
  if (input === null || input === undefined) {
    return "";
  }
  let text = typeof input === "string" ? input : JSON.stringify(input);

  // 1. Exact match against the caller's secrets and the process's (and base64 encodings), longest first
  const known = [...secrets, ...getProcessSecrets()].sort((a, b) => b.length - a.length);
  for (const secret of known) {
    if (text.includes(secret)) {
      text = text.split(secret).join("[REDACTED]");
    }
  }

  // 2. Prefixed patterns (Nostr, Anthropic, GitLab, GitHub, Google OAuth, JWT)
  for (const pattern of PREFIXED_PATTERNS) {
    text = text.replace(pattern, "[REDACTED]");
  }

  // 3. Values by their context: an HTTP header, a URL's password
  for (const [pattern, replacement] of CONTEXT_PATTERNS) {
    text = text.replace(pattern, replacement);
  }

  return text;
}

export function truncatePayload(text: string, maxLen = 8192): string {
  if (!text) {
    return "";
  }
  if (text.length <= maxLen) {
    return text;
  }
  return text.slice(0, maxLen) + "... [TRUNCATED]";
}

/**
 * P0 Defense: Computes byte length of output without throwing TypeError
 * when output is an Array of ContentBlocks, an Object, a Buffer, or a String.
 */
export function computeOutputBytes(output: unknown): number {
  if (output === null || output === undefined) return 0;
  if (typeof output === "string") return Buffer.byteLength(output, "utf8");
  if (Buffer.isBuffer(output)) return output.length;
  try {
    return Buffer.byteLength(JSON.stringify(output), "utf8");
  } catch {
    try {
      return Buffer.byteLength(String(output), "utf8");
    } catch {
      return 0;
    }
  }
}

export interface AnthropicUsage {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens?: number | null;
  cache_creation_input_tokens?: number | null;
  thinking_tokens?: number | null;
}

/**
 * Robust differential cost tracker that gracefully handles session compaction
 * and resets without causing zero or negative turn costs.
 */
export class RobustDifferentialCostTracker {
  private lastCostBySession = new Map<string, number>();

  public computeTurnCost(sessionId: string, cumulativeCostUsd: number | undefined): number {
    if (
      typeof cumulativeCostUsd !== "number" ||
      isNaN(cumulativeCostUsd) ||
      cumulativeCostUsd <= 0
    ) {
      return 0;
    }
    const lastCost = this.lastCostBySession.get(sessionId) ?? 0;
    let delta: number;

    // If cumulative cost drops below last recorded baseline (session reset/compaction), use cumulativeCostUsd
    if (cumulativeCostUsd < lastCost) {
      delta = cumulativeCostUsd;
    } else {
      delta = cumulativeCostUsd - lastCost;
    }

    this.lastCostBySession.set(sessionId, cumulativeCostUsd);
    return Math.max(0, Number(delta.toFixed(6)));
  }

  public purgeSession(sessionId: string): void {
    this.lastCostBySession.delete(sessionId);
  }

  public clear(): void {
    this.lastCostBySession.clear();
  }
}

export interface NostrMetadata {
  threadRootId?: string;
  eventId?: string;
  channelId?: string;
  channelName?: string;
  replyToId?: string;
  senderName?: string;
  senderPubkey?: string;
}

/**
 * Hardened regex parser extracting Nostr context envelope.
 * Isolates the active envelope using lastIndexOf("Event ID:") to prevent
 * capturing cancelled messages in steered batches.
 */
export function parseNostrContext(rawText: string): NostrMetadata {
  const result: NostrMetadata = {};
  if (!rawText) return result;

  // Defensive isolation: isolate last envelope in steered/cancelled batch
  const lastEventIdx = rawText.lastIndexOf("Event ID:");
  let text = rawText;
  if (lastEventIdx !== -1) {
    const lastChannelIdx = rawText.lastIndexOf("Channel:", lastEventIdx);
    if (lastChannelIdx !== -1) {
      text = rawText.substring(lastChannelIdx);
    } else {
      const lastDoubleNewline = rawText.lastIndexOf("\n\n", lastEventIdx);
      text = lastDoubleNewline !== -1 ? rawText.substring(lastDoubleNewline) : rawText;
    }
  }

  // 1. Thread Root ID: "Thread root: <64-hex>" or "root=<64-hex>"
  const rootMatch =
    text.match(/Thread root:\s*([a-f0-9]{64})/i) || text.match(/\broot=([a-f0-9]{64})\b/i);
  if (rootMatch) {
    result.threadRootId = rootMatch[1].toLowerCase();
  }

  // 2. Event ID: "Event ID: <64-hex>"
  const eventMatch = text.match(/Event ID:\s*([a-f0-9]{64})/i);
  if (eventMatch) {
    result.eventId = eventMatch[1].toLowerCase();
    if (!result.threadRootId) {
      result.threadRootId = result.eventId;
    }
  }

  // 3. Channel UUID: "(#<UUID>)" or "Channel: <UUID>" (DM Scope)
  const channelMatch =
    text.match(/#([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})/i) ||
    text.match(/Channel:\s*([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})/i);
  if (channelMatch) {
    result.channelId = channelMatch[1].toLowerCase();
  }

  // 4. Channel Name: "Channel: <name> (#...)"
  const channelNameMatch = text.match(/Channel:\s*([a-zA-Z0-9_-]+)\s*(?:\(|$)/i);
  const isUuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(
    channelNameMatch?.[1] ?? "",
  );
  if (channelNameMatch && !isUuid) {
    result.channelName = channelNameMatch[1];
  }

  // 5. Parent / Reply-To ID: "parent=<64-hex>"
  const parentMatch = text.match(/\bparent=([a-f0-9]{64})\b/i);
  if (parentMatch) {
    result.replyToId = parentMatch[1].toLowerCase();
  }

  // 6. Sender Info: supports parentheses in names and Unicode/emojis
  const fromMatch = text.match(/From:\s*(.+?)\s*\((?:[^)]*?hex:\s*([a-f0-9]{64}))[^)]*\)/i);
  if (fromMatch) {
    result.senderName = fromMatch[1].trim();
    result.senderPubkey = fromMatch[2].toLowerCase();
  }

  return result;
}

/** What stands in `From:` when the sender has no display name: `npub1… (hex: …)`. */
const BARE_IDENTITY = /^(?:npub1[0-9a-z]+|[0-9a-f]{64})$/i;

/** Most of a steered message that is read for its ids: buzz-acp's block is far smaller than this. */
const STEERED_PARSE_CHARS = 262144;

/**
 * Reads the ids of a message steered into a running turn: one event block, as buzz-acp renders it.
 *
 * It differs from `parseNostrContext` in two ways. The block starts at its first `Event ID:` line and its header (the
 * lines before `Content:`) is read from there, so that a message that quotes `Event ID: …` in its own text cannot
 * name another event; `Parsed:` is the block's last such line, after the text, for the same reason. And a steered
 * message is rendered without the profile lookup the opening prompt gets, so `From:` usually reads `npub1… (hex: …)`:
 * a sender name is kept only when the block has one.
 */
export function parseSteeredMessage(rawText: string): NostrMetadata {
  const result: NostrMetadata = {};
  const text = rawText.slice(0, STEERED_PARSE_CHARS);
  const start = text.search(/^Event ID:/m);
  if (start === -1) return result;
  const block = text.slice(start);
  const contentAt = block.search(/^Content:/m);
  const header = contentAt === -1 ? block : block.slice(0, contentAt);

  const eventId = /^Event ID:[ \t]*([a-f0-9]{64})[ \t]*$/im.exec(header);
  if (eventId) result.eventId = eventId[1].toLowerCase();

  const channelId =
    /^Channel:[ \t]*(?:[^\n]*\(#)?([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})\)?[ \t]*$/im.exec(
      header,
    );
  if (channelId) result.channelId = channelId[1].toLowerCase();

  const from =
    /^From:[ \t]*(.+?)[ \t]*\((?:[^)\n]*?hex:[ \t]*([a-f0-9]{64}))[^)\n]*\)[ \t]*$/im.exec(header);
  if (from) {
    result.senderPubkey = from[2].toLowerCase();
    const name = from[1].trim();
    if (name && !BARE_IDENTITY.test(name)) result.senderName = name;
  }

  const parsed = [...block.matchAll(/^Parsed:[ \t]*(.*)$/gm)].pop()?.[1] ?? "";
  const parent = /\bparent=([a-f0-9]{64})\b/i.exec(parsed);
  if (parent) result.replyToId = parent[1].toLowerCase();
  const root = /\broot=([a-f0-9]{64})\b/i.exec(parsed);
  // A message with no root of its own starts its thread, as the opening prompt's parser has it
  if (root) result.threadRootId = root[1].toLowerCase();
  else if (result.eventId) result.threadRootId = result.eventId;

  return result;
}

/** Tools whose result names the Buzz message they posted: `posted (N characters) · event_id <64 hex>`. */
const POSTED_EVENT_TOOLS = new Set(["mcp__buzz-thread__reply"]);

/** Longest part of a tool result searched for the posted id; the id is at its start. */
const POSTED_EVENT_SEARCH_CHARS = 4096;

/** Most `steer` spans one turn records, so that a channel flooding an agent with mentions cannot flood the trace. */
export const MAX_STEER_SPANS_PER_TURN = 200;

/** The text blocks of a tool result: a string, a content block, or a list of blocks. */
function toolResultTexts(output: unknown, depth = 0): string[] {
  if (typeof output === "string") return [output];
  if (output === null || typeof output !== "object" || depth > 2) return [];
  if (Array.isArray(output)) return output.flatMap((block) => toolResultTexts(block, depth + 1));
  const record = output as Record<string, unknown>;
  const texts: string[] = [];
  if (typeof record.text === "string") texts.push(record.text);
  if (record.content !== undefined) texts.push(...toolResultTexts(record.content, depth + 1));
  return texts;
}

/**
 * The id of the Buzz message a posting tool returned: the 64 lowercase hex characters after `event_id `, and nothing
 * else of the result. Undefined when the result holds no such id.
 */
export function extractPostedEventId(output: unknown): string | undefined {
  for (const text of toolResultTexts(output)) {
    const match = /\bevent_id ([0-9a-f]{64})(?![0-9a-f])/.exec(
      text.slice(0, POSTED_EVENT_SEARCH_CHARS),
    );
    if (match) return match[1];
  }
  return undefined;
}

/** A message steered into a running turn (see `TurnSpanHandle.startSteerSpan`). */
export interface SteerSpanInput {
  /** The uuid the steered message was pushed to the SDK with. Its echo, or a result that names it, ends the span. */
  uuid: string;
  /** The steered message as the agent received it. Redacted and truncated here, as a turn's prompt is. */
  text: string;
  /** How the SDK was told to deliver it (see `steeringPriority`): `next` by default, `later` while a permission or
   *  elicitation request is open, `now` for a command that must not wait for the turn. */
  priority: "now" | "next" | "later";
  nostrMeta?: NostrMetadata;
  /** When the steer arrived, in milliseconds since the epoch: where the span starts. */
  arrivedAt?: number;
}

/** What ended a `steer` span before the turn did: the SDK's echo of the message, or a result that names it. */
export type SteerDelivery = "echo" | "result";

/**
 * One message of the Agent SDK's stream, as `recordSdkMessage` reads it: an `assistant` message is (one block of) a
 * response of the model, a `user` message what was fed back to it (tool results, or text). Typed loosely on purpose:
 * tracing reads what it knows and skips the rest, so a new block type or field of the SDK never breaks a turn.
 */
export interface SdkStreamMessage {
  type: string;
  parent_tool_use_id?: string | null;
  message?: {
    id?: string;
    model?: string;
    content?: unknown;
    usage?: Partial<AnthropicUsage> | null;
    stop_reason?: string | null;
  };
  error?: unknown;
  /**
   * A `stream_event`'s API event. Its `message_delta` closes a response: the final, cumulative token counts and the
   * stop reason, which the `assistant` messages of the response's blocks do not have yet when they are sent.
   */
  event?: { type?: string; delta?: unknown; usage?: unknown };
}

/** What a turn's span knows beyond its prompt. */
export interface TurnSpanOptions {
  /** The session's system prompt (or what it appends to the preset): the first model call of the turn shows it. */
  systemPrompt?: string;
  /**
   * Values that no span of the turn may hold, such as the session's `mcpSecrets`. Read at each use, so what the session
   * adds during the turn is hidden from then on.
   */
  secrets?: ReadonlySet<string>;
}

/** Most model calls one turn records as `llm` spans; a runaway loop cannot flood the trace. */
export const MAX_LLM_SPANS_PER_TURN = 400;
/** Most messages one model call shows as its input: what was fed to it since the call before, the newest kept. */
export const MAX_INPUT_MESSAGES = 48;
/** The cut of one message's text in a model call's input or output. */
const MESSAGE_CHARS = 8192;
/** The cut of a tool result shown in the next model call's input; its tool's own span holds up to MESSAGE_CHARS. */
const TOOL_RESULT_IN_INPUT_CHARS = 4096;
/** The cut of the readable rendering of a model call's messages (`input.value`, `output.value`). */
const RENDERED_CHARS = 8192;

/**
 * Which tools' output a trace records, from OTEL_CAPTURE_TOOL_OUTPUT: `true` (every tool), `false` or unset (none), or
 * tool names with `*` wildcards, comma-separated, each matched against the tool's name as the model calls it (`Bash`,
 * `mcp__knowledge__knowledge_search`) and an MCP tool's own name (`knowledge_search`).
 */
export function toolOutputPolicy(value: string | undefined): (toolName: string) => boolean {
  const setting = (value ?? "").trim();
  if (setting === "true") return () => true;
  if (setting === "" || setting === "false") return () => false;
  const patterns = setting
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean)
    .map(
      (part) =>
        new RegExp(
          "^" +
            part
              .split("*")
              .map((piece) => piece.replace(/[.+?^${}()|[\]\\]/g, "\\$&"))
              .join(".*") +
            "$",
        ),
    );
  return (toolName: string) => {
    const names = [toolName, bareToolName(toolName)];
    return patterns.some((pattern) => names.some((name) => pattern.test(name)));
  };
}

/** An MCP tool's own name: `mcp__<server>__<tool>` → `<tool>`; any other name as it is. */
export function bareToolName(toolName: string): string {
  if (!toolName.startsWith("mcp__")) return toolName;
  const rest = toolName.slice("mcp__".length);
  const at = rest.indexOf("__");
  return at === -1 ? rest : rest.slice(at + 2);
}

/** JSON of a value, or its string form when it has none (a cycle, a BigInt). */
function safeJson(value: unknown): string {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

/** A value as a trace may hold it: secrets redacted, then cut. */
function clean(value: unknown, maxLen = MESSAGE_CHARS, secrets?: Iterable<string>): string {
  return truncatePayload(
    redactSecrets(truncatePayload(safeJson(value), maxLen * 4), secrets),
    maxLen,
  );
}

/** The text of a tool result: its text blocks in order; an image or another block by its type only. */
export function renderToolResult(output: unknown, depth = 0): string {
  if (output === null || output === undefined) return "";
  if (typeof output === "string") return output;
  if (depth > 3) return safeJson(output);
  if (Array.isArray(output)) {
    return output.map((block) => renderToolResult(block, depth + 1)).join("\n");
  }
  if (typeof output === "object") {
    const record = output as Record<string, unknown>;
    if (typeof record.text === "string") return record.text;
    if (record.type === "image") return "[image]";
    if (record.content !== undefined) return renderToolResult(record.content, depth + 1);
    if (typeof record.type === "string") return `[${record.type}]`;
  }
  return safeJson(output);
}

/** A message shown in a model call's input. */
interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content?: string;
  toolCallId?: string;
  toolName?: string;
  isError?: boolean;
}

/** A model call in progress: the blocks of one response (one message id), which may come in several SDK messages. */
interface OpenCall {
  span: Span;
  id: string;
  lastAt: number;
  text: string[];
  thinking: string[];
  toolCalls: Map<string, { name: string; args: unknown }>;
  usage: Partial<AnthropicUsage>;
  stopReason?: string | null;
  /** The response's `message_delta` with its stop reason came: a later one is another response's. */
  complete?: boolean;
  error?: string;
}

export interface TurnSpanHandle {
  startToolSpan(
    toolCallId: string,
    toolName: string,
    toolParams: unknown,
    isSubagent?: boolean,
    parentToolCallId?: string,
  ): void;
  endToolSpan(toolCallId: string, output?: unknown, isError?: boolean, toolName?: string): void;
  /**
   * Records a message injected into this turn as a `steer` child span of the turn's span. The span stays open until
   * `endSteerSpan` names it, or until the turn ends (`end` closes it with `steer.delivered=false`). A no-op once the
   * turn has ended. Never throws: tracing must not change how a steer is delivered.
   */
  startSteerSpan(steer: SteerSpanInput): void;
  /** The SDK took the steered message: ends its span with `steer.delivered=true`. Unknown or ended uuids are ignored. */
  endSteerSpan(uuid: string, delivery: SteerDelivery): void;
  /**
   * Records one message of the SDK's stream. Each response of the model becomes one `llm:<model>` span: the messages
   * fed to it since the call before (the prompt, then tool results and steered messages), what it answered (text,
   * thinking, tool calls), its model, token counts and stop reason. The span is a child of the turn's span, or of the
   * subagent's span for a subagent's response. It runs from what was fed to the model, or the end of the call before
   * if that is later, to the last of its response's blocks and `message_delta`. It is written when its thread's next
   * response starts, at `recordUsage` (the turn's own thread), or when its subagent or the turn ends. A tool result
   * that comes in before then is the next call's input: the tool may run while its response is still streaming.
   * A `stream_event` whose event is `message_delta` gives the open call of its thread its final token counts and stop
   * reason; other stream events are ignored. A no-op once the turn has ended. Never throws.
   */
  recordSdkMessage(message: SdkStreamMessage): void;
  recordUsage(usage: AnthropicUsage, totalCostUsd?: number): void;
  end(
    status: "OK" | "ERROR" | "CANCELLED",
    outputOrError?: string,
    failureKind?: string,
    errorMessage?: string,
  ): void;
}

export interface TelemetryService {
  startTurnSpan(
    sessionId: string,
    promptText: string,
    modelName?: string,
    nostrMeta?: NostrMetadata,
    options?: TurnSpanOptions,
  ): TurnSpanHandle;
  backgroundFlush(timeoutMs?: number): void;
  shutdown(): Promise<void>;
}

export type TelemetryEngine = TelemetryService;

// Single-Flight Coalescing flush state
let inFlightFlush: Promise<void> | null = null;
let exportErrorCount = 0;

function logExportError(logger: Logger | undefined, err: unknown): void {
  exportErrorCount++;
  if (exportErrorCount === 1 || exportErrorCount % 100 === 0) {
    const msg = err instanceof Error ? err.message : String(err);
    logger?.error(`[Telemetry] Trace export failed (occurrence #${exportErrorCount}): ${msg}`);
  }
}

/**
 * Coalesced non-blocking background flush with single-flight guarantee
 * and unref timer to avoid pinning the Node.js event loop.
 */
export function backgroundFlush(
  provider: { forceFlush(): Promise<void> },
  logger?: Logger,
  timeoutMs = 1500,
): Promise<void> {
  if (inFlightFlush) {
    return inFlightFlush;
  }

  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<void>((resolve) => {
    timer = setTimeout(resolve, timeoutMs);
    timer.unref(); // Prevent timer from keeping event loop active
  });

  inFlightFlush = Promise.race([
    provider.forceFlush().catch((err: unknown) => {
      logExportError(logger, err);
    }),
    timeoutPromise,
  ]).finally(() => {
    if (timer) clearTimeout(timer);
    inFlightFlush = null;
  });

  return inFlightFlush;
}

export function getPackageVersion(): string {
  try {
    const __dirname = dirname(fileURLToPath(import.meta.url));
    const pkgPath = join(__dirname, "../package.json");
    const pkg = JSON.parse(readFileSync(pkgPath, "utf8"));
    return pkg.version || "0.100.0";
  } catch {
    return "0.100.0";
  }
}

export interface TelemetryInitOptions {
  /** Takes the finished spans in place of the OTLP exporter. For tests, which read the spans back. */
  spanProcessors?: SpanProcessor[];
}

/**
 * What a trace reads of a prompt or a steered message: `text`, what its span shows (the block that holds the Buzz
 * event, else the first block's text, else every text block), and `allText`, every text block, where the ids are read.
 */
export function promptTraceText(prompt: ReadonlyArray<{ type: string; text?: string }>): {
  text: string;
  allText: string;
} {
  const textBlocks = prompt.flatMap((block) =>
    block.type === "text" && typeof block.text === "string" ? [block.text] : [],
  );
  const allText = textBlocks.join("\n\n");
  const firstText = prompt[0]?.type === "text" ? (prompt[0].text ?? "") : "";
  return {
    text: textBlocks.find((t) => t.includes("Event ID:")) ?? (firstText || allText),
    allText,
  };
}

/** The text of the system prompt a session was created with: the string itself, or what it appends to a preset. */
export function systemPromptText(systemPrompt: unknown): string | undefined {
  if (typeof systemPrompt === "string") return systemPrompt || undefined;
  if (systemPrompt && typeof systemPrompt === "object" && !Array.isArray(systemPrompt)) {
    const append = (systemPrompt as { append?: unknown }).append;
    if (typeof append === "string" && append) return append;
  }
  return undefined;
}

/** A readable rendering of a model call's messages, for `input.value`: each message under its role. */
function renderMessages(messages: ChatMessage[]): string {
  return truncatePayload(
    messages
      .map((m) => {
        const head =
          m.role === "tool"
            ? `[tool result${m.toolName ? ` ${m.toolName}` : ""}${m.isError ? " (error)" : ""}]`
            : `[${m.role}]`;
        return m.content !== undefined ? `${head}\n${m.content}` : head;
      })
      .join("\n\n"),
    RENDERED_CHARS,
  );
}

export function initTelemetry(
  logger?: Logger,
  options: TelemetryInitOptions = {},
): TelemetryService | null {
  const tracesEndpoint =
    process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT || process.env.OTEL_EXPORTER_OTLP_ENDPOINT;
  if (!tracesEndpoint) {
    return null;
  }

  try {
    const serviceName = process.env.OTEL_SERVICE_NAME || "claude-agent";
    const projectName = process.env.PHOENIX_PROJECT_NAME || "default";
    const apiKey = process.env.PHOENIX_API_KEY;
    // What a trace records beyond its structure: the model's messages, and the output of the tools named.
    const captureMessages = process.env.OTEL_CAPTURE_LLM_MESSAGES === "true";
    const capturesOutput = toolOutputPolicy(process.env.OTEL_CAPTURE_TOOL_OUTPUT);
    const version = getPackageVersion();

    const headers: Record<string, string> = {
      "x-project-name": projectName,
    };
    if (apiKey) {
      headers["Authorization"] = `Bearer ${apiKey}`;
    }

    const spanProcessors = options.spanProcessors ?? [
      new BatchSpanProcessor(
        new OTLPTraceExporter({
          url: tracesEndpoint,
          headers,
          timeoutMillis: 1500,
        }),
        {
          maxQueueSize: 2048,
          maxExportBatchSize: 128,
          scheduledDelayMillis: 5000,
          exportTimeoutMillis: 1500,
        },
      ),
    ];

    const resource = resourceFromAttributes({
      [ATTR_SERVICE_NAME]: serviceName,
      "openinference.project.name": projectName,
    });

    const provider = new NodeTracerProvider({
      resource,
      spanProcessors,
      spanLimits: {
        attributeValueLengthLimit: 8192,
        // A model call's messages are flattened into attributes, several to a message (OpenInference)
        attributeCountLimit: 1024,
      },
    });

    provider.register();
    // From this provider, not the global one: a second provider in one process (a test's) does not replace the first
    // global registration, and its spans would go to the wrong place.
    const tracer = provider.getTracer("claude-agent-acp", version);
    const costTracker = new RobustDifferentialCostTracker();

    return {
      startTurnSpan(
        sessionId: string,
        promptText: string,
        modelName?: string,
        nostrMeta?: NostrMetadata,
        turnOptions?: TurnSpanOptions,
      ): TurnSpanHandle {
        // Every value that a span of this turn holds goes through one of these two, which hide the turn's secrets too.
        const secrets = turnOptions?.secrets;
        const redact = (input: unknown) => redactSecrets(input, secrets);
        const cleaned = (value: unknown, maxLen?: number) => clean(value, maxLen, secrets);
        // CPU Optimization: truncate to 32k before running regex redaction
        const preTruncated = truncatePayload(promptText, 32768);
        const sanitizedPrompt = truncatePayload(redact(preTruncated), 8192);
        const resolvedSessionId = nostrMeta?.threadRootId || sessionId;
        const effectiveModel = modelName || process.env.ANTHROPIC_MODEL || "sonnet";
        const metadata = Object.fromEntries(
          Object.entries({
            agent: serviceName,
            project: projectName,
            adapter_version: version,
            model: effectiveModel,
            acp_session_id: sessionId,
            channel_id: nostrMeta?.channelId,
            channel_name: nostrMeta?.channelName,
            thread_root_id: nostrMeta?.threadRootId,
            event_id: nostrMeta?.eventId,
            reply_to_id: nostrMeta?.replyToId,
            sender_name: nostrMeta?.senderName,
          }).filter(([, value]) => value !== undefined && value !== ""),
        );

        const rootSpan = tracer.startSpan("agent_turn", {
          attributes: {
            "openinference.span.kind": "AGENT",
            "session.id": resolvedSessionId,
            "user.id": nostrMeta?.senderPubkey || "anonymous",
            "agent.name": serviceName,
            "input.value": sanitizedPrompt,
            "input.mime_type": "text/plain",
            metadata: JSON.stringify(metadata),
            "tag.tags": ["buzz", ...(nostrMeta?.channelName ? [nostrMeta.channelName] : [])],
            ...(nostrMeta?.threadRootId && { "nostr.thread_root_id": nostrMeta.threadRootId }),
            ...(nostrMeta?.eventId && { "nostr.event_id": nostrMeta.eventId }),
            ...(nostrMeta?.channelId && { "nostr.channel_id": nostrMeta.channelId }),
            ...(nostrMeta?.channelName && { "nostr.channel_name": nostrMeta.channelName }),
            ...(nostrMeta?.replyToId && { "nostr.reply_to_id": nostrMeta.replyToId }),
            ...(nostrMeta?.senderName && { "nostr.sender_name": nostrMeta.senderName }),
          },
        });

        const rootContext = trace.setSpan(context.active(), rootSpan);

        // Keyed by Anthropic immutable tool_use_id (toolu_*)
        const activeToolSpans = new Map<string, { span: Span; toolName: string }>();
        // Messages steered into this turn whose span is still open, keyed by the uuid the SDK got them with
        const openSteerSpans = new Map<string, Span>();
        // What each open steer said, for the input of the model call that takes it
        const steerTexts = new Map<string, string>();
        let steersSeen = 0;
        let hasEnded = false;

        // The model calls. Keyed by the thread a call runs in: "" for the turn's own, a subagent's tool call id for its.
        const openCalls = new Map<string, OpenCall>();
        // What was fed to the model since its last call in a thread, and when: the next call's input and start.
        const pendingInputs = new Map<string, ChatMessage[]>();
        const lastInputAt = new Map<string, number>();
        // The tool each tool_use id named, so that its result is shown (or not) by the tool's own name.
        const toolNames = new Map<string, string>();
        let llmCalls = 0;
        const turnTokens = { prompt: 0, completion: 0, total: 0 };
        let turnCost = 0;

        const systemPrompt = turnOptions?.systemPrompt;
        pendingInputs.set("", [
          ...(systemPrompt ? [{ role: "system" as const, content: cleaned(systemPrompt) }] : []),
          { role: "user", content: sanitizedPrompt },
        ]);
        lastInputAt.set("", Date.now());

        const feed = (thread: string, message: ChatMessage): void => {
          const inputs = pendingInputs.get(thread) ?? [];
          inputs.push(message);
          if (inputs.length > MAX_INPUT_MESSAGES)
            inputs.splice(0, inputs.length - MAX_INPUT_MESSAGES);
          pendingInputs.set(thread, inputs);
        };

        /** The context a call or a tool of a thread belongs to: the subagent's span, else the turn's. */
        const threadContext = (thread: string) => {
          const subagent = thread ? activeToolSpans.get(thread)?.span : undefined;
          return subagent ? trace.setSpan(rootContext, subagent) : rootContext;
        };

        const inputAttributes = (
          inputs: ChatMessage[],
        ): Record<string, string | number | boolean> => {
          const attributes: Record<string, string | number | boolean> = {
            "claude.input_messages.count": inputs.length,
          };
          inputs.forEach((message, i) => {
            const prefix = `llm.input_messages.${i}.message`;
            attributes[`${prefix}.role`] = message.role;
            if (captureMessages && message.content !== undefined) {
              attributes[`${prefix}.content`] = message.content;
            }
            if (message.toolCallId) attributes[`${prefix}.tool_call_id`] = message.toolCallId;
            if (message.toolName) attributes[`${prefix}.name`] = message.toolName;
          });
          if (captureMessages && inputs.length > 0) {
            attributes["input.value"] = renderMessages(inputs);
            attributes["input.mime_type"] = "text/plain";
          }
          return attributes;
        };

        const openCall = (thread: string, id: string, model: string): OpenCall | undefined => {
          if (llmCalls >= MAX_LLM_SPANS_PER_TURN) {
            if (llmCalls === MAX_LLM_SPANS_PER_TURN) {
              rootSpan.addEvent("llm_spans_capped", { "llm.span_cap": MAX_LLM_SPANS_PER_TURN });
              llmCalls++;
            }
            return undefined;
          }
          llmCalls++;
          const inputs = pendingInputs.get(thread) ?? [];
          pendingInputs.set(thread, []);
          const span = tracer.startSpan(
            `llm:${model}`,
            {
              startTime: new Date(lastInputAt.get(thread) ?? Date.now()),
              attributes: {
                "openinference.span.kind": "LLM",
                "session.id": resolvedSessionId,
                "llm.model_name": model,
                "llm.provider": "anthropic",
                "llm.system": "anthropic",
                "llm.invocation_parameters": JSON.stringify({ model }),
                "claude.message_id": id,
                "claude.llm_call.index": llmCalls,
                ...(thread && { "claude.parent_tool_use_id": thread }),
                ...inputAttributes(inputs),
              },
            },
            threadContext(thread),
          );
          const call: OpenCall = {
            span,
            id,
            lastAt: Date.now(),
            text: [],
            thinking: [],
            toolCalls: new Map(),
            usage: {},
          };
          openCalls.set(thread, call);
          return call;
        };

        const closeCall = (thread: string): void => {
          const call = openCalls.get(thread);
          if (!call) return;
          openCalls.delete(thread);
          // The next request goes out after this response ends, even when the last result it takes came in before
          lastInputAt.set(thread, Math.max(lastInputAt.get(thread) ?? 0, call.lastAt));
          try {
            const span = call.span;
            const prefix = "llm.output_messages.0.message";
            const attributes: Record<string, string | number> = { [`${prefix}.role`]: "assistant" };
            const text = call.text.join("");
            if (captureMessages && text) attributes[`${prefix}.content`] = cleaned(text);
            [...call.toolCalls.entries()].forEach(([id, tool], i) => {
              const at = `${prefix}.tool_calls.${i}.tool_call`;
              attributes[`${at}.id`] = id;
              attributes[`${at}.function.name`] = tool.name;
              if (captureMessages) attributes[`${at}.function.arguments`] = cleaned(tool.args);
            });
            if (captureMessages && call.thinking.length > 0) {
              attributes["claude.thinking"] = cleaned(call.thinking.join("\n\n"));
            }
            if (captureMessages) {
              const rendered = [
                ...(text ? [text] : []),
                ...[...call.toolCalls.values()].map(
                  (tool) => `→ ${tool.name}(${safeJson(tool.args)})`,
                ),
              ].join("\n\n");
              if (rendered) {
                attributes["output.value"] = cleaned(rendered, RENDERED_CHARS);
                attributes["output.mime_type"] = "text/plain";
              }
            }
            const usage = call.usage;
            const prompt =
              (usage.input_tokens || 0) +
              (usage.cache_read_input_tokens || 0) +
              (usage.cache_creation_input_tokens || 0);
            const completion = usage.output_tokens || 0;
            attributes["llm.token_count.prompt"] = prompt;
            attributes["llm.token_count.completion"] = completion;
            attributes["llm.token_count.total"] = prompt + completion;
            if (typeof usage.cache_read_input_tokens === "number") {
              attributes["llm.token_count.prompt_details.cache_read"] =
                usage.cache_read_input_tokens;
            }
            if (typeof usage.cache_creation_input_tokens === "number") {
              attributes["llm.token_count.prompt_details.cache_write"] =
                usage.cache_creation_input_tokens;
            }
            if (call.stopReason) attributes["claude.stop_reason"] = call.stopReason;
            span.setAttributes(attributes);
            if (call.error) {
              span.setAttribute("error.message", truncatePayload(redact(call.error), 1024));
              span.setStatus({
                code: SpanStatusCode.ERROR,
                message: truncatePayload(redact(call.error), 256),
              });
            } else {
              span.setStatus({ code: SpanStatusCode.OK });
            }
            span.end(new Date(call.lastAt));
          } catch (err) {
            logger?.error(
              `[Telemetry] Could not end an llm span: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        };

        // A response streams one block to a message, each with the usage so far, and its message_delta the final,
        // cumulative counts: keep the largest of each count. A count the event leaves out (null) keeps its value.
        const mergeUsage = (call: OpenCall, usage: object | null | undefined): void => {
          const counts = call.usage as Record<string, number | undefined>;
          for (const [key, value] of Object.entries(usage ?? {})) {
            if (typeof value !== "number") continue;
            counts[key] = Math.max(counts[key] ?? 0, value);
          }
        };

        // The response's message_delta comes after its last block: the call it completes is the thread's open one. With
        // no call open, or only a complete one, this response opened none (it had no block): nothing to complete.
        const recordResponseEnd = (
          thread: string,
          event: NonNullable<SdkStreamMessage["event"]>,
        ): void => {
          const call = openCalls.get(thread);
          if (!call || call.complete) return;
          if (event.usage && typeof event.usage === "object") mergeUsage(call, event.usage);
          const stopReason =
            event.delta && typeof event.delta === "object"
              ? (event.delta as { stop_reason?: unknown }).stop_reason
              : undefined;
          if (typeof stopReason === "string" && stopReason) {
            call.stopReason = stopReason;
            call.complete = true;
          }
          call.lastAt = Date.now();
        };

        const recordAssistant = (thread: string, message: SdkStreamMessage): void => {
          const body = message.message;
          if (!body || body.model === "<synthetic>") return;
          const id =
            typeof body.id === "string" && body.id ? body.id : `unidentified-${llmCalls + 1}`;
          let call = openCalls.get(thread);
          if (call && call.id !== id) {
            closeCall(thread);
            call = undefined;
          }
          call ??= openCall(thread, id, body.model || effectiveModel);
          if (!call) return;
          const blocks = Array.isArray(body.content)
            ? body.content
            : typeof body.content === "string"
              ? [{ type: "text", text: body.content }]
              : [];
          for (const block of blocks as Array<Record<string, unknown>>) {
            if (!block || typeof block !== "object") continue;
            if (block.type === "text" && typeof block.text === "string") {
              call.text.push(block.text);
            } else if (block.type === "thinking" && typeof block.thinking === "string") {
              call.thinking.push(block.thinking);
            } else if (block.type === "redacted_thinking") {
              call.thinking.push("[redacted thinking]");
            } else if (
              (block.type === "tool_use" ||
                block.type === "server_tool_use" ||
                block.type === "mcp_tool_use") &&
              typeof block.id === "string"
            ) {
              const name = typeof block.name === "string" ? block.name : "tool";
              call.toolCalls.set(block.id, { name, args: block.input ?? {} });
              toolNames.set(block.id, name);
            }
          }
          mergeUsage(call, body.usage);
          if (body.stop_reason) call.stopReason = body.stop_reason;
          if (message.error !== undefined && message.error !== null) {
            call.error =
              typeof message.error === "string" ? message.error : safeJson(message.error);
          }
          call.lastAt = Date.now();
        };

        // The thread's call stays open: Claude Code runs a tool as soon as its block is complete, so its result can come
        // in before the response's other blocks. What is fed here is the next call's input.
        const recordFedBack = (thread: string, message: SdkStreamMessage): void => {
          const content = message.message?.content;
          if (typeof content === "string") {
            feed(thread, { role: "user", content: cleaned(content) });
          } else if (Array.isArray(content)) {
            for (const block of content as Array<Record<string, unknown>>) {
              if (!block || typeof block !== "object") continue;
              if (block.type === "tool_result" && typeof block.tool_use_id === "string") {
                const toolName = toolNames.get(block.tool_use_id) ?? "tool";
                const isError = block.is_error === true;
                const recorded = capturesOutput(toolName) || isError;
                feed(thread, {
                  role: "tool",
                  toolCallId: block.tool_use_id,
                  toolName,
                  isError,
                  content: recorded
                    ? cleaned(renderToolResult(block.content), TOOL_RESULT_IN_INPUT_CHARS)
                    : `[output not recorded: ${computeOutputBytes(block.content)} bytes]`,
                });
              } else if (block.type === "text" && typeof block.text === "string") {
                feed(thread, { role: "user", content: cleaned(block.text) });
              } else if (typeof block.type === "string") {
                feed(thread, { role: "user", content: `[${block.type}]` });
              }
            }
          }
          lastInputAt.set(thread, Date.now());
        };

        return {
          startToolSpan(
            toolCallId: string,
            toolName: string,
            toolParams: unknown,
            isSubagent = false,
            parentToolCallId?: string,
          ): void {
            if (hasEnded || activeToolSpans.has(toolCallId)) {
              return;
            }
            const preTruncParams = truncatePayload(
              typeof toolParams === "string" ? toolParams : JSON.stringify(toolParams),
              32768,
            );
            const sanitizedParams = truncatePayload(redact(preTruncParams), 8192);
            toolNames.set(toolCallId, toolName);

            const toolSpan = tracer.startSpan(
              isSubagent ? `agent:${toolName}` : `tool:${toolName}`,
              {
                attributes: {
                  "openinference.span.kind": isSubagent ? "AGENT" : "TOOL",
                  "session.id": resolvedSessionId,
                  "tool.name": toolName,
                  "tool.call_id": toolCallId,
                  "tool.parameters": sanitizedParams,
                  "input.value": sanitizedParams,
                  "input.mime_type": "application/json",
                  ...(isSubagent && { "agent.name": toolName }),
                  ...(parentToolCallId && { "claude.parent_tool_use_id": parentToolCallId }),
                },
              },
              threadContext(parentToolCallId ?? ""),
            );

            activeToolSpans.set(toolCallId, { span: toolSpan, toolName });
            if (isSubagent) {
              // The subagent's first model call is given its task
              const task =
                toolParams && typeof toolParams === "object"
                  ? (toolParams as { prompt?: unknown }).prompt
                  : undefined;
              pendingInputs.set(toolCallId, [
                { role: "user", content: cleaned(typeof task === "string" ? task : toolParams) },
              ]);
              lastInputAt.set(toolCallId, Date.now());
            }
          },

          endToolSpan(
            toolCallId: string,
            output?: unknown,
            isError?: boolean,
            toolName?: string,
          ): void {
            const active = activeToolSpans.get(toolCallId);
            if (!active) {
              if (toolName && !hasEnded) {
                rootSpan.addEvent("unmapped_tool_result", {
                  "tool.call_id": toolCallId,
                  "tool.name": toolName,
                });
              }
              return;
            }
            // A subagent's last model call ends before its span does
            closeCall(toolCallId);
            pendingInputs.delete(toolCallId);
            lastInputAt.delete(toolCallId);
            const toolSpan = active.span;

            // Invariant 5: Privacy-First Metadata-Only
            const outputBytes = computeOutputBytes(output);
            toolSpan.setAttribute("tool.output_bytes", outputBytes);

            // The one thing lifted out of a result: the id of the Buzz message a posting tool says it posted, so a later
            // turn that replies to that message can be tied to this one. Only the id, never the result's text.
            if (!isError && POSTED_EVENT_TOOLS.has(active.toolName)) {
              const postedEventId = extractPostedEventId(output);
              if (postedEventId) {
                toolSpan.setAttribute("nostr.posted_event_id", postedEventId);
              }
            }

            if (capturesOutput(active.toolName) && output !== undefined) {
              toolSpan.setAttribute("output.value", cleaned(renderToolResult(output)));
              toolSpan.setAttribute("output.mime_type", "text/plain");
            }

            toolSpan.setAttribute("tool.is_error", Boolean(isError));
            if (isError) {
              // What went wrong is short and says why: kept whatever the tool's output policy
              const reason = renderToolResult(output);
              if (reason) toolSpan.setAttribute("error.message", cleaned(reason, 1024));
              toolSpan.setStatus({
                code: SpanStatusCode.ERROR,
                message: "tool_execution_failed",
              });
            } else {
              toolSpan.setStatus({ code: SpanStatusCode.OK });
            }

            toolSpan.end();
            activeToolSpans.delete(toolCallId);
          },

          startSteerSpan(steer: SteerSpanInput): void {
            // A span started after the turn ended would never be closed.
            if (hasEnded || openSteerSpans.has(steer.uuid)) return;
            try {
              steersSeen++;
              if (steersSeen > MAX_STEER_SPANS_PER_TURN) {
                if (steersSeen === MAX_STEER_SPANS_PER_TURN + 1) {
                  rootSpan.addEvent("steer_spans_capped", { "steer.span_cap": steersSeen - 1 });
                }
                return;
              }
              // The same redaction and cut as the turn's own prompt (see startTurnSpan above)
              const preTruncated = truncatePayload(steer.text, 32768);
              const sanitizedText = truncatePayload(redact(preTruncated), 8192);
              const meta = steer.nostrMeta;
              const steerSpan = tracer.startSpan(
                "steer",
                {
                  ...(steer.arrivedAt !== undefined && { startTime: new Date(steer.arrivedAt) }),
                  attributes: {
                    "openinference.span.kind": "CHAIN",
                    "session.id": resolvedSessionId,
                    "input.value": sanitizedText,
                    "input.mime_type": "text/plain",
                    "steer.priority": steer.priority,
                    "steer.uuid": steer.uuid,
                    ...(meta?.eventId && { "nostr.event_id": meta.eventId }),
                    ...(meta?.senderPubkey && { "nostr.sender_pubkey": meta.senderPubkey }),
                    ...(meta?.senderName && { "nostr.sender_name": meta.senderName }),
                    ...(meta?.replyToId && { "nostr.reply_to_id": meta.replyToId }),
                    ...(meta?.threadRootId && { "nostr.thread_root_id": meta.threadRootId }),
                    ...(meta?.channelId && { "nostr.channel_id": meta.channelId }),
                  },
                },
                rootContext,
              );
              openSteerSpans.set(steer.uuid, steerSpan);
              steerTexts.set(steer.uuid, sanitizedText);
            } catch (err) {
              logger?.error(
                `[Telemetry] Could not start a steer span: ${err instanceof Error ? err.message : String(err)}`,
              );
            }
          },

          endSteerSpan(uuid: string, delivery: SteerDelivery): void {
            const steerSpan = openSteerSpans.get(uuid);
            if (!steerSpan) return;
            openSteerSpans.delete(uuid);
            try {
              steerSpan.setAttributes({ "steer.delivered": true, "steer.end_reason": delivery });
              steerSpan.setStatus({ code: SpanStatusCode.OK });
              steerSpan.end();
              // The model takes the steered message with its next call in the turn's own thread
              const text = steerTexts.get(uuid);
              steerTexts.delete(uuid);
              if (text !== undefined) {
                feed("", { role: "user", content: text });
                lastInputAt.set("", Date.now());
              }
            } catch (err) {
              logger?.error(
                `[Telemetry] Could not end a steer span: ${err instanceof Error ? err.message : String(err)}`,
              );
            }
          },

          recordSdkMessage(message: SdkStreamMessage): void {
            if (hasEnded || !message || typeof message !== "object") return;
            try {
              const thread = message.parent_tool_use_id ?? "";
              // A subagent's message after its span ended, or from another turn's subagent, belongs to no span here
              if (thread && !activeToolSpans.has(thread)) return;
              if (message.type === "assistant") recordAssistant(thread, message);
              else if (message.type === "user") recordFedBack(thread, message);
              else if (message.type === "stream_event" && message.event?.type === "message_delta") {
                recordResponseEnd(thread, message.event);
              }
            } catch (err) {
              logger?.error(
                `[Telemetry] Could not record a model message: ${err instanceof Error ? err.message : String(err)}`,
              );
            }
          },

          recordUsage(usage: AnthropicUsage, cumulativeCostUsd?: number): void {
            if (hasEnded) return;
            // A result ends the model's loop in the turn's own thread: its last call is over
            closeCall("");
            const promptTokens =
              (usage.input_tokens || 0) +
              (usage.cache_read_input_tokens || 0) +
              (usage.cache_creation_input_tokens || 0);
            const completionTokens = usage.output_tokens || 0; // Already includes thinking_tokens
            turnTokens.prompt += promptTokens;
            turnTokens.completion += completionTokens;
            turnTokens.total += promptTokens + completionTokens;

            // The turn's totals under names of their own: the llm spans carry the per-call counts that Phoenix adds
            // up, and the same counts on the turn's span would count every token twice.
            rootSpan.setAttributes({
              "claude.turn.token_count.prompt": turnTokens.prompt,
              "claude.turn.token_count.completion": turnTokens.completion,
              "claude.turn.token_count.total": turnTokens.total,
            });

            if (cumulativeCostUsd !== undefined) {
              turnCost += costTracker.computeTurnCost(resolvedSessionId, cumulativeCostUsd);
              rootSpan.setAttribute("claude.turn.cost_usd", Number(turnCost.toFixed(6)));
            }
          },

          end(
            status: "OK" | "ERROR" | "CANCELLED",
            outputOrError?: string,
            failureKind?: string,
            errorMessage?: string,
          ): void {
            if (hasEnded) return;

            // The model calls still open end at their last block, before the subagents and the turn that hold them
            for (const thread of [...openCalls.keys()]) closeCall(thread);
            hasEnded = true;
            rootSpan.setAttribute("claude.llm_calls", Math.min(llmCalls, MAX_LLM_SPANS_PER_TURN));

            // Turn boundary sweep: close any orphaned tool spans safely
            for (const { span: orphanSpan } of activeToolSpans.values()) {
              orphanSpan.setStatus({
                code: SpanStatusCode.ERROR,
                message: "orphaned_at_turn_end",
              });
              orphanSpan.setAttribute("error.message", "orphaned_at_turn_end");
              orphanSpan.setAttribute("tool.is_error", true);
              orphanSpan.end();
            }
            activeToolSpans.clear();

            // A steered message the SDK never took before the turn ended (cancel, failure, a hand-off to the next
            // prompt, the session closing): its span ends with the turn, not delivered. Not an error of the turn.
            for (const steerSpan of openSteerSpans.values()) {
              try {
                steerSpan.setAttributes({
                  "steer.delivered": false,
                  "steer.end_reason": "turn_end",
                });
                steerSpan.end();
              } catch (err) {
                logger?.error(
                  `[Telemetry] Could not end a steer span: ${err instanceof Error ? err.message : String(err)}`,
                );
              }
            }
            openSteerSpans.clear();
            steerTexts.clear();
            pendingInputs.clear();

            const outputValue = status === "OK" ? outputOrError : undefined;
            if (outputValue) {
              const preTruncOut = truncatePayload(outputValue, 32768);
              const sanitizedOut = truncatePayload(redact(preTruncOut), 8192);
              rootSpan.setAttribute("output.value", sanitizedOut);
              rootSpan.setAttribute("output.mime_type", "text/plain");
            }

            if (status === "CANCELLED") {
              // Invariant 6: Status UNSET, record stop_reason to preserve SLO Error Budget
              rootSpan.setAttribute("claude.stop_reason", "cancelled");
            } else if (status === "ERROR") {
              // An error's text can quote what failed (a command, a URL): redacted like every other value
              const errDesc = redact(
                errorMessage ||
                  failureKind ||
                  (status === "ERROR" ? outputOrError : undefined) ||
                  "turn_failed",
              );
              rootSpan.setStatus({ code: SpanStatusCode.ERROR, message: errDesc });
              if (failureKind) rootSpan.setAttribute("error.kind", failureKind);
              rootSpan.setAttribute("error.message", truncatePayload(errDesc, 1024));
            } else {
              rootSpan.setStatus({ code: SpanStatusCode.OK });
            }

            rootSpan.end();
          },
        };
      },

      backgroundFlush(timeoutMs = 1500): void {
        backgroundFlush(provider, logger, timeoutMs);
      },

      async shutdown(): Promise<void> {
        costTracker.clear();
        try {
          await Promise.race([
            provider.shutdown(),
            new Promise<void>((resolve) => setTimeout(resolve, 2000)),
          ]);
        } catch (err) {
          logExportError(logger, err);
        }
      },
    };
  } catch (err) {
    logger?.error(
      `[Telemetry] Failed to initialize OpenTelemetry SDK, running fail-open: ${
        err instanceof Error ? err.message : String(err)
      }`,
    );
    return null;
  }
}
