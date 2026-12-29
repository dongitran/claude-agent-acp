/**
 * Several Claude logins for one adapter, used one at a time.
 *
 * `CLAUDE_CODE_OAUTH_TOKEN` is login 1, and `CLAUDE_CODE_OAUTH_TOKEN_2`, `_3`, …
 * take over in that order. A query runs on one login for as long as it lives, so
 * moving a session means recreating its query, which resumes the conversation.
 *
 * A login that hits its usage limit is blocked until the limit resets, and a
 * login that is refused is blocked for an hour. Queries run on the first login
 * that is not blocked, so login 1 is used again once its limit resets. Blocks
 * are kept in a file under the Claude config directory, which every adapter
 * process of one machine reads. The file holds hashes of the tokens, never the
 * tokens.
 */

import { createHash } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import type { SDKAssistantMessageError, SDKRateLimitInfo } from "@anthropic-ai/claude-agent-sdk";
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
  /** The latest `rate_limit_event` of the query. */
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

  private constructor(
    private readonly tokens: string[],
    private readonly stateFile: string,
    private readonly onError: (message: string) => void,
  ) {}

  /** The pool of the logins in `env`, or undefined with fewer than two. */
  static fromEnv(
    env: Env,
    stateFile = path.join(claudeConfigDir(), "acp-credential-state.json"),
    onError: (message: string) => void = () => {},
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
    return tokens.length > 1 ? new CredentialPool(tokens, stateFile, onError) : undefined;
  }

  get size(): number {
    return this.tokens.length;
  }

  token(index: number): string {
    return this.tokens[index]!;
  }

  /** The login a new query runs on: the first one not blocked, or else the one
   *  whose block ends first. */
  select(now = Date.now()): number {
    const until = this.blockedUntil();
    const free = until.findIndex((time) => time <= now);
    return free >= 0 ? free : until.indexOf(Math.min(...until));
  }

  /** True while login `index` is blocked and another one is free. */
  shouldLeave(index: number, now = Date.now()): boolean {
    const until = this.blockedUntil();
    return until[index]! > now && until.some((time) => time <= now);
  }

  block(index: number, until: number): void {
    const key = fingerprint(this.token(index));
    this.ownBlocks.set(key, Math.max(until, this.ownBlocks.get(key) ?? 0));
    this.save();
  }

  /** Whether a query with `env` authenticates with login 1. A provider or a
   *  client that sets another credential keeps its own. */
  covers(env: Env): boolean {
    return (
      env[PRIMARY]?.trim() === this.tokens[0] &&
      !OTHER_CREDENTIALS.some((name) => env[name]) &&
      !CLOUD_ROUTES.some((name) => !["", "0", "false"].includes(env[name]?.toLowerCase() ?? ""))
    );
  }

  /** `env` as Claude Code gets it: without the numbered logins, and with login
   *  `index` as its token. Tools of the session see one login, not all. */
  applyTo(env: Env, index: number | undefined): Env {
    const applied: Env = Object.fromEntries(
      Object.entries(env).filter(([name]) => !NUMBERED.test(name)),
    );
    if (index !== undefined) applied[PRIMARY] = this.token(index);
    return applied;
  }

  /** When each login is free again, in ms. 0 for a login never blocked. */
  private blockedUntil(): number[] {
    const stored = this.load();
    return this.tokens.map((token) => {
      const key = fingerprint(token);
      return Math.max(stored.get(key) ?? 0, this.ownBlocks.get(key) ?? 0);
    });
  }

  private load(): Map<string, number> {
    try {
      const entries = Object.entries(JSON.parse(fs.readFileSync(this.stateFile, "utf8")));
      return new Map(entries.filter((entry): entry is [string, number] => Number(entry[1]) > 0));
    } catch {
      // Absent until the first block, and a broken file only loses blocks that
      // the next failure sets again.
      return new Map();
    }
  }

  private save(): void {
    const now = Date.now();
    const blocks = this.load();
    for (const [key, until] of this.ownBlocks) {
      blocks.set(key, Math.max(until, blocks.get(key) ?? 0));
    }
    const live = Object.fromEntries([...blocks].filter(([, until]) => until > now));
    try {
      fs.mkdirSync(path.dirname(this.stateFile), { recursive: true });
      const temporary = `${this.stateFile}.${process.pid}.tmp`;
      fs.writeFileSync(temporary, JSON.stringify(live), { mode: 0o600 });
      fs.renameSync(temporary, this.stateFile);
    } catch (error) {
      this.onError(`Could not save the login blocks to ${this.stateFile}: ${error}`);
    }
  }
}

function fingerprint(token: string): string {
  return createHash("sha256").update(token).digest("hex").slice(0, 16);
}
