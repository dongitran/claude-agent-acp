import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CredentialPool, loginBlock, type TurnFailure } from "../credential-pool.js";

const ONE = "token-one-000000000000";
const TWO = "token-two-000000000000";
const THREE = "token-three-0000000000";
const LOGINS = { CLAUDE_CODE_OAUTH_TOKEN: ONE, CLAUDE_CODE_OAUTH_TOKEN_2: TWO };

let dir: string;
let stateFile: string;

beforeEach(async () => {
  dir = await mkdtemp(path.join(tmpdir(), "credential-pool-"));
  stateFile = path.join(dir, "state.json");
});
afterEach(async () => {
  await rm(dir, { recursive: true, force: true });
});

const pool = (
  env: Record<string, string> = LOGINS,
  options: Parameters<typeof CredentialPool.fromEnv>[1] = {},
) => CredentialPool.fromEnv(env, { stateFile, ...options })!;

const failure = (fields: Partial<TurnFailure>): TurnFailure => ({
  usageLimitMessage: false,
  loginRequired: false,
  ...fields,
});

describe("CredentialPool", () => {
  it("is off without a second login", () => {
    for (const env of [
      { CLAUDE_CODE_OAUTH_TOKEN: ONE },
      { CLAUDE_CODE_OAUTH_TOKEN_2: TWO },
      { CLAUDE_CODE_OAUTH_TOKEN: ONE, CLAUDE_CODE_OAUTH_TOKEN_2: "  " },
      { CLAUDE_CODE_OAUTH_TOKEN: ONE, CLAUDE_CODE_OAUTH_TOKEN_2: ONE },
      {},
    ]) {
      expect(CredentialPool.fromEnv(env, { stateFile })).toBeUndefined();
    }
  });

  it("takes the numbered logins in numeric order and skips repeats", () => {
    const logins = pool({
      CLAUDE_CODE_OAUTH_TOKEN_10: THREE,
      CLAUDE_CODE_OAUTH_TOKEN_2: TWO,
      CLAUDE_CODE_OAUTH_TOKEN_3: TWO,
      CLAUDE_CODE_OAUTH_TOKEN: ONE,
      CLAUDE_CODE_OAUTH_TOKEN_1: "not-counted",
      CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR: "3",
    });
    expect([...Array(logins.size).keys()].map((index) => logins.token(index))).toEqual([
      ONE,
      TWO,
      THREE,
    ]);
  });

  it("says how many logins it has", () => {
    const log = vi.fn();
    pool(LOGINS, { logger: { log, error: vi.fn() } });
    expect(log).toHaveBeenCalledWith("2 Claude logins, used one at a time");
  });

  it("uses the first free login and returns to it once its block ends", () => {
    const logins = pool();
    expect(logins.select(1_000)).toBe(0);
    logins.block(0, 5_000);
    expect(logins.select(1_000)).toBe(1);
    expect(logins.shouldLeave(0, 1_000)).toBe(true);
    expect(logins.shouldLeave(1, 1_000)).toBe(false);
    expect(logins.shouldLeave(undefined, 1_000)).toBe(false);
    expect(logins.select(6_000)).toBe(0);
    expect(logins.shouldLeave(0, 6_000)).toBe(false);
  });

  it("picks the login free soonest when all are blocked, and leaves none", () => {
    const logins = pool();
    logins.block(0, 9_000);
    logins.block(1, 5_000);
    expect(logins.select(1_000)).toBe(1);
    expect(logins.shouldLeave(0, 1_000)).toBe(false);
    expect(logins.shouldLeave(1, 1_000)).toBe(false);
  });

  it("shares blocks through the state file, which holds no token", async () => {
    pool().block(0, Date.now() + 60_000);
    expect(pool().select()).toBe(1);
    const written = await readFile(stateFile, "utf8");
    expect(written).not.toContain(ONE);
    expect(written).not.toContain(TWO);
  });

  it("ignores a broken state file", async () => {
    await writeFile(stateFile, "{not json");
    const logins = pool();
    expect(logins.select()).toBe(0);
    logins.block(0, Date.now() + 60_000);
    expect(pool().select()).toBe(1);
  });

  describe("assign", () => {
    it("hands a query one login and none of the numbered ones", () => {
      const env = { ...LOGINS, PATH: "/bin" };
      const logins = pool();
      expect(logins.assign(env)).toEqual({
        env: { CLAUDE_CODE_OAUTH_TOKEN: ONE, PATH: "/bin" },
        login: 0,
      });
      logins.block(0, Date.now() + 60_000);
      expect(logins.assign(env)).toEqual({
        env: { CLAUDE_CODE_OAUTH_TOKEN: TWO, PATH: "/bin" },
        login: 1,
      });
      expect(env.CLAUDE_CODE_OAUTH_TOKEN_2).toBe(TWO);
    });

    it.each([
      ["another token", { CLAUDE_CODE_OAUTH_TOKEN: "another-token" }],
      ["no token", { CLAUDE_CODE_OAUTH_TOKEN: "" }],
      ["an API key", { ANTHROPIC_API_KEY: "key" }],
      ["an auth token", { ANTHROPIC_AUTH_TOKEN: "token" }],
      ["Bedrock", { CLAUDE_CODE_USE_BEDROCK: "1" }],
      ["Vertex", { CLAUDE_CODE_USE_VERTEX: "true" }],
    ])("leaves a query that %s routes alone, without the numbered logins", (_, fields) => {
      const logins = pool();
      logins.block(0, Date.now() + 60_000);
      const env = { ...LOGINS, ...fields };
      const assigned = logins.assign(env);
      expect(assigned.login).toBeUndefined();
      expect(assigned.env).toEqual({
        CLAUDE_CODE_OAUTH_TOKEN: env.CLAUDE_CODE_OAUTH_TOKEN,
        ...fields,
      });
    });

    it("keeps a gateway's base URL and a switched-off cloud route on the pool", () => {
      const logins = pool();
      expect(logins.assign({ ...LOGINS, ANTHROPIC_BASE_URL: "https://gw.example" }).login).toBe(0);
      expect(logins.assign({ ...LOGINS, CLAUDE_CODE_USE_BEDROCK: "0" }).login).toBe(0);
    });

    it("reports when the queries move to another account", () => {
      const onAccountChange = vi.fn();
      const logins = pool(LOGINS, { onAccountChange });
      logins.assign(LOGINS);
      logins.assign(LOGINS);
      expect(onAccountChange).not.toHaveBeenCalled();
      logins.block(0, Date.now() + 60_000);
      logins.assign(LOGINS);
      expect(onAccountChange).toHaveBeenCalledTimes(1);
      logins.assign({ ...LOGINS, ANTHROPIC_API_KEY: "key" });
      logins.assign(LOGINS);
      expect(onAccountChange).toHaveBeenCalledTimes(1);
    });
  });

  describe("loginBlock", () => {
    const resetsAt = 5_000;
    const rejected = { status: "rejected" as const, resetsAt };

    it.each([
      ["a usage limit banner", { usageLimitMessage: true }],
      ["a rejected rate limit", { errorKind: "rate_limit" as const }],
    ])("blocks until the reset on %s", (_, fields) => {
      expect(loginBlock(failure({ ...fields, rateLimit: rejected }), 1_000)).toEqual({
        until: resetsAt * 1000,
        refused: false,
      });
    });

    it("blocks for half an hour when no reset is known", () => {
      for (const fields of [{ usageLimitMessage: true }, { errorKind: "billing_error" as const }]) {
        expect(loginBlock(failure(fields), 1_000)).toEqual({ until: 1_801_000, refused: false });
      }
    });

    it.each([
      ["a sign-in request", { loginRequired: true }],
      ["a failed authentication", { errorKind: "authentication_failed" as const }],
      ["a refused organization", { errorKind: "oauth_org_not_allowed" as const }],
      ["an account on hold", { errorKind: "account_on_hold" as const }],
    ])("blocks a refused login for an hour on %s", (_, fields) => {
      expect(loginBlock(failure(fields), 1_000)).toEqual({ until: 3_601_000, refused: true });
    });

    it.each([
      [
        "a burst 429",
        { errorKind: "rate_limit" as const, rateLimit: { status: "allowed" as const } },
      ],
      [
        "a passed reset",
        {
          errorKind: "rate_limit" as const,
          rateLimit: { status: "rejected" as const, resetsAt: 0 },
        },
      ],
      ["an overload", { errorKind: "server_error" as const }],
      ["nothing", {}],
    ])("keeps the login on %s", (_, fields) => {
      expect(loginBlock(failure(fields), 1_000)).toBeUndefined();
    });
  });

  describe("leave", () => {
    const limited = failure({ usageLimitMessage: true });
    const logged = () => {
      const log = vi.fn();
      return { log, logins: pool(LOGINS, { logger: { log, error: vi.fn() } }) };
    };

    it("blocks the login and names the one the next turn runs on", () => {
      const { log, logins } = logged();
      expect(logins.leave("s1", 0, limited)).toBe(
        "Login 1 of 2 hit its usage limit; the next turn runs on login 2.",
      );
      expect(logins.select()).toBe(1);
      expect(log).toHaveBeenLastCalledWith(
        expect.stringMatching(
          /^Session s1: login 1 of 2 hit its usage limit, out until .+; the next turn runs on login 2$/,
        ),
      );
    });

    it("says a refused login was refused", () => {
      expect(pool().leave("s1", 0, failure({ loginRequired: true }))).toBe(
        "Login 1 of 2 was refused; the next turn runs on login 2.",
      );
    });

    it("says nothing when no other login is free", () => {
      const { log, logins } = logged();
      logins.block(1, Date.now() + 60_000);
      expect(logins.leave("s1", 0, limited)).toBeUndefined();
      expect(log).toHaveBeenLastCalledWith(expect.stringContaining("no other login is free"));
    });

    it("leaves a failure that is not the login's alone", () => {
      const logins = pool();
      expect(logins.leave("s1", 0, failure({ errorKind: "server_error" }))).toBeUndefined();
      expect(logins.leave("s1", undefined, limited)).toBeUndefined();
      expect(logins.select()).toBe(0);
    });
  });
});
