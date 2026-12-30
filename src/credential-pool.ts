/**
 * Several Claude logins for one adapter, used in turn, shared by the v1 core and
 * the v2 core.
 *
 * `CLAUDE_CODE_OAUTH_TOKEN` is login 1, then `CLAUDE_CODE_OAUTH_TOKEN_2`, `_3`, …
 * New sessions take the logins in turn, from a random first one, so sessions
 * that run at the same time are on different accounts. A session then keeps its login: the API's prompt
 * cache belongs to one account, and on another one the whole conversation is
 * new input again. A query runs on one login for as long as it lives, so moving
 * a session means recreating its query, which resumes the conversation.
 *
 * A login that hits its usage limit is blocked until the limit resets, and a
 * login that is refused is blocked for an hour. Its sessions move to a free
 * login, and new sessions skip it.
 *
 * Two files under the Claude config directory, which every adapter process of
 * one machine reads, hold the blocks and the turns the logins had. They hold
 * hashes of the tokens, never the tokens.
 */

import { createHash } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import type { SDKAssistantMessageError, SDKRateLimitInfo } from "@anthropic-ai/claude-agent-sdk";
import type { Logger } from "./logger.js";
import { claudeConfigDir } from "./paths.js";

const PRIMARY = "CLAUDE_CODE_OAUTH_TOKEN";
const NUMBERED = /^CLAUDE_CODE_OAUTH_TOKEN_(\d+)$/;
/** With one of these set, the CLI authenticates with it, not with the token. */
const OTHER_CREDENTIALS = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"];
const CLOUD_ROUTES = [
  "CLAUDE_CODE_USE_BEDROCK",
  "CLAUDE_CODE_USE_VERTEX",
  "CLAUDE_CODE_USE_FOUNDRY",
];
/** A usage limit that names no reset time blocks its login for this long. */
const UNKNOWN_RESET_BLOCK_MS = 30 * 60_000;
/** A refused login (expired, revoked, on hold) is tried again after this long. */
const REFUSED_BLOCK_MS = 60 * 60_000;

type Env = Record<string, string | undefined>;

/** What the CLI reported about a turn that failed. */
export type TurnFailure = {
  errorKind?: SDKAssistantMessageError;
  /** The CLI's own usage limit banner, e.g. "You've hit your session limit". */
  usageLimitMessage: boolean;
  /** The CLI asked the user to run `/login`. */
  loginRequired: boolean;
  /** The latest `rate_limit_event` of the turn. */
  rateLimit?: SDKRateLimitInfo;
};

/** How long a failure blocks its login, or undefined when the failure is not the
 *  login's: a transient 429, an overload or a bad request fails on any login. */
export function loginBlock(
  failure: TurnFailure,
  now = Date.now(),
): { until: number; refused: boolean } | undefined {
  const resetsAt = (failure.rateLimit?.resetsAt ?? 0) * 1000;
  const rejected = failure.rateLimit?.status === "rejected" && resetsAt > now;
  if (
    failure.usageLimitMessage ||
    (failure.errorKind === "rate_limit" && rejected) ||
    failure.errorKind === "billing_error"
  ) {
    return { until: rejected ? resetsAt : now + UNKNOWN_RESET_BLOCK_MS, refused: false };
  }
  if (
    failure.loginRequired ||
    failure.errorKind === "authentication_failed" ||
    failure.errorKind === "oauth_org_not_allowed" ||
    failure.errorKind === "account_on_hold"
  ) {
    return { until: now + REFUSED_BLOCK_MS, refused: true };
  }
  return undefined;
}

export class CredentialPool {
  /** Blocks this process set. The state file adds those of other processes. */
  private readonly ownBlocks = new Map<string, number>();
  /** The turns this process gave out. The rotation file adds those of others. */
  private readonly ownTurns = new Map<string, number>();
  /** The login of each session's latest query. */
  private readonly sessionLogins = new Map<string, number>();
  private readonly rotationFile: string;

  private constructor(
    private readonly tokens: string[],
    private readonly stateFile: string,
    private readonly logger: Logger | undefined,
  ) {
    this.rotationFile = path.join(path.dirname(stateFile), "acp-credential-rotation.json");
  }

  /** The pool of the logins in `env`, or undefined with fewer than two. */
  static fromEnv(
    env: Env,
    {
      stateFile = path.join(claudeConfigDir(), "acp-credential-state.json"),
      logger,
    }: { stateFile?: string; logger?: Logger } = {},
  ): CredentialPool | undefined {
    const primary = env[PRIMARY]?.trim();
    if (!primary) return undefined;
    const others = Object.keys(env)
      .map((name) => ({ name, number: Number(NUMBERED.exec(name)?.[1]) }))
      .filter(({ number }) => number >= 2)
      .sort((a, b) => a.number - b.number)
      .map(({ name }) => env[name]?.trim())
      .filter((token): token is string => !!token);
    const tokens = [...new Set([primary, ...others])];
    if (tokens.length < 2) return undefined;
    logger?.log(`${tokens.length} Claude logins, taken in turn by sessions`);
    return new CredentialPool(tokens, stateFile, logger);
  }

  get size(): number {
    return this.tokens.length;
  }

  token(index: number): string {
    return this.tokens[index]!;
  }

  /** The login whose turn it is: of those not blocked, the one that waited
   *  longest for a session. With all of them blocked, the one whose block ends
   *  first. Takes no turn. */
  select(now = Date.now()): number {
    const until = this.blockedUntil();
    const free = until.flatMap((time, index) => (time <= now ? [index] : []));
    if (free.length === 0) return until.indexOf(Math.min(...until));
    const turns = this.turns();
    const longest = Math.min(...free.map((index) => turns[index]!));
    const waiting = free.filter((index) => turns[index] === longest);
    // Several only before their first turn. Any of them, so that the containers
    // sharing the logins don't all start on login 1.
    return waiting[Math.floor(Math.random() * waiting.length)]!;
  }

  /** `session` forks the conversation of `source`: it starts on the same login,
   *  which holds that conversation's prompt cache. */
  follow(session: string, source: string): void {
    const login = this.sessionLogins.get(source);
    if (login !== undefined) this.sessionLogins.set(session, login);
  }

  /** True while login `index` is blocked and another one is free. */
  shouldLeave(index: number | undefined, now = Date.now()): boolean {
    if (index === undefined) return false;
    const until = this.blockedUntil();
    return until[index]! > now && until.some((time) => time <= now);
  }

  block(index: number, until: number): void {
    const key = fingerprint(this.token(index));
    this.ownBlocks.set(key, Math.max(until, this.ownBlocks.get(key) ?? 0));
    const now = Date.now();
    const blocks = readNumbers(this.stateFile);
    for (const [blocked, end] of this.ownBlocks) {
      blocks.set(blocked, Math.max(end, blocks.get(blocked) ?? 0));
    }
    const live = [...blocks].filter(([, end]) => end > now);
    this.write(this.stateFile, live, "the login blocks");
  }

  /**
   * The env a query of `session` runs with: without the numbered logins, so the
   * session's tools see one login at most. `login` is the login whose token it
   * holds, or undefined when another credential authenticates the query (a
   * provider, an API key, a client's own token), which then stays. A query
   * without a session, such as an options probe, takes no turn.
   */
  assign(env: Env, session?: string, now = Date.now()): { env: Env; login: number | undefined } {
    const login = !this.covers(env)
      ? undefined
      : session === undefined
        ? this.select(now)
        : this.loginOf(session, now);
    const assigned: Env = Object.fromEntries(
      Object.entries(env).filter(([name]) => !NUMBERED.test(name)),
    );
    if (login !== undefined) assigned[PRIMARY] = this.token(login);
    return { env: assigned, login };
  }

  /**
   * Blocks login `login` after a turn of `sessionId` that failed because of it
   * (`loginBlock`). With another login free, returns the text for the turn's
   * error, which says that the next turn runs on another one. Which one is
   * picked when the session's query starts again.
   */
  leave(sessionId: string, login: number | undefined, failure: TurnFailure): string | undefined {
    const block = login === undefined ? undefined : loginBlock(failure);
    if (login === undefined || !block) return undefined;
    this.block(login, block.until);
    const why = block.refused ? "was refused" : "hit its usage limit";
    const what = `Session ${sessionId}: login ${login + 1} of ${this.size} ${why}, out until ${new Date(block.until).toISOString()}`;
    if (!this.shouldLeave(login)) {
      this.logger?.log(`${what}; no other login is free`);
      return undefined;
    }
    this.logger?.log(`${what}; the next turn runs on another login`);
    return `Login ${login + 1} of ${this.size} ${why}; the next turn runs on another login.`;
  }

  /** The login a query of `session` runs on: the one it has while that one is
   *  not blocked, or else the one whose turn it is. */
  private loginOf(session: string, now: number): number {
    let login = this.sessionLogins.get(session);
    if (login === undefined || this.blockedUntil()[login]! > now) {
      login = this.select(now);
      this.take(login);
      this.sessionLogins.set(session, login);
    }
    return login;
  }

  /** Records a turn of `login`. Two processes that start a session at the same
   *  instant may both give it to one login; the next turn goes to another. */
  private take(login: number): void {
    const stored = readNumbers(this.rotationFile);
    const turn = Math.max(0, ...stored.values(), ...this.ownTurns.values()) + 1;
    this.ownTurns.set(fingerprint(this.token(login)), turn);
    for (const [key, own] of this.ownTurns) {
      stored.set(key, Math.max(own, stored.get(key) ?? 0));
    }
    this.write(this.rotationFile, [...stored], "the login turns");
  }

  /** The number of each login's latest turn, 0 for one that never had one. */
  private turns(): number[] {
    const stored = readNumbers(this.rotationFile);
    return this.tokens.map((token) => {
      const key = fingerprint(token);
      return Math.max(stored.get(key) ?? 0, this.ownTurns.get(key) ?? 0);
    });
  }

  /** Whether a query with `env` authenticates with login 1. */
  private covers(env: Env): boolean {
    return (
      env[PRIMARY]?.trim() === this.tokens[0] &&
      !OTHER_CREDENTIALS.some((name) => env[name]) &&
      !CLOUD_ROUTES.some((name) => !["", "0", "false"].includes(env[name]?.toLowerCase() ?? ""))
    );
  }

  /** When each login is free again, in ms. 0 for a login never blocked. */
  private blockedUntil(): number[] {
    const stored = readNumbers(this.stateFile);
    return this.tokens.map((token) => {
      const key = fingerprint(token);
      return Math.max(stored.get(key) ?? 0, this.ownBlocks.get(key) ?? 0);
    });
  }

  private write(file: string, numbers: [string, number][], what: string): void {
    try {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      const temporary = `${file}.${process.pid}.tmp`;
      fs.writeFileSync(temporary, JSON.stringify(Object.fromEntries(numbers)), { mode: 0o600 });
      fs.renameSync(temporary, file);
    } catch (error) {
      this.logger?.error(`Could not save ${what} to ${file}: ${error}`);
    }
  }
}

/** The positive numbers of a JSON object in `file`. */
function readNumbers(file: string): Map<string, number> {
  try {
    const entries = Object.entries(JSON.parse(fs.readFileSync(file, "utf8")));
    return new Map(entries.filter((entry): entry is [string, number] => Number(entry[1]) > 0));
  } catch {
    // Absent until the first write, and a broken file only loses what the next
    // writes set again.
    return new Map();
  }
}

function fingerprint(token: string): string {
  return createHash("sha256").update(token).digest("hex").slice(0, 16);
}
