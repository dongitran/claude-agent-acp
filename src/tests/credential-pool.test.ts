import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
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
let rotationFile: string;

beforeEach(async () => {
  // The first of the logins that never had a turn.
  vi.spyOn(Math, "random").mockReturnValue(0);
  dir = await mkdtemp(path.join(tmpdir(), "credential-pool-"));
  stateFile = path.join(dir, "state.json");
  rotationFile = path.join(dir, "acp-credential-rotation.json");
});
afterEach(async () => {
  vi.restoreAllMocks();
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
    expect(log).toHaveBeenCalledWith("2 Claude logins, taken in turn by sessions");
  });

  it("skips a blocked login until its block ends", () => {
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
  });

  describe("turns", () => {
    const OF_THREE = { ...LOGINS, CLAUDE_CODE_OAUTH_TOKEN_3: THREE };
    /** The login a query of `session` runs on, a new session or one started again. */
    const start = (
      logins: CredentialPool,
      session: string,
      env: Record<string, string> = LOGINS,
      now?: number,
    ) => logins.assign(env, session, now).login;
    const restart = (logins: CredentialPool, session: string, now?: number) =>
      start(logins, session, LOGINS, now);

    it("gives new sessions the logins in turn", () => {
      const logins = pool(OF_THREE);
      const taken = ["s1", "s2", "s3", "s4", "s5"].map((id) => start(logins, id, OF_THREE));
      expect(taken).toEqual([0, 1, 2, 0, 1]);
    });

    it("takes turns with the other adapter processes of the machine", () => {
      expect(start(pool(), "s1")).toBe(0);
      expect(start(pool(), "s2")).toBe(1);
      expect(start(pool(), "s3")).toBe(0);
    });

    it("keeps a session on its login when its query starts again", () => {
      const logins = pool();
      expect(start(logins, "s1")).toBe(0);
      expect(start(logins, "s2")).toBe(1);
      expect(restart(logins, "s2")).toBe(1);
      expect(restart(logins, "s1")).toBe(0);
      // Those took no turn: the next new session follows s2.
      expect(start(logins, "s3")).toBe(0);
    });

    it("starts a machine that took no turn yet on any login", () => {
      vi.mocked(Math.random).mockReturnValue(0.99);
      const logins = pool();
      expect([start(logins, "s1"), start(logins, "s2"), start(logins, "s3")]).toEqual([1, 0, 1]);
    });

    it("keeps the turns of other logins that share the config directory", () => {
      const OTHERS = { CLAUDE_CODE_OAUTH_TOKEN: THREE, CLAUDE_CODE_OAUTH_TOKEN_2: "other-token" };
      expect(start(pool(), "a1")).toBe(0);
      expect(start(pool(OTHERS), "b1", OTHERS)).toBe(0);
      expect(start(pool(), "a2")).toBe(1);
      expect(start(pool(OTHERS), "b2", OTHERS)).toBe(1);
    });

    it("starts a fork on the login of its source", () => {
      const logins = pool();
      start(logins, "s1");
      start(logins, "s2");
      logins.follow("fork", "s2");
      expect(restart(logins, "fork")).toBe(1);
      logins.follow("other", "never-started");
      expect(restart(logins, "other")).toBe(0);
    });

    it("moves a session off a blocked login, and leaves it where it went", () => {
      const logins = pool();
      expect(start(logins, "s1", LOGINS, 1_000)).toBe(0);
      logins.block(0, 5_000);
      expect(restart(logins, "s1", 2_000)).toBe(1);
      // Login 1 is free again. The session stays where its prompt cache now is,
      expect(restart(logins, "s1", 6_000)).toBe(1);
      // and the next new session takes login 1, which has waited longest.
      expect(start(logins, "s2", LOGINS, 6_000)).toBe(0);
    });

    it("takes no turn for a query without a session, or one that another credential routes", () => {
      const logins = pool();
      expect(logins.assign(LOGINS).login).toBe(0);
      expect(logins.assign(LOGINS).login).toBe(0);
      expect(start(logins, "s0", { ...LOGINS, ANTHROPIC_API_KEY: "key" })).toBeUndefined();
      expect(start(logins, "s1")).toBe(0);
      expect(logins.assign(LOGINS).login).toBe(1);
      expect(start(logins, "s2")).toBe(1);
    });

    it("writes no token to the rotation file", async () => {
      const logins = pool();
      start(logins, "s1");
      start(logins, "s2");
      const written = await readFile(rotationFile, "utf8");
      expect(written).not.toContain(ONE);
      expect(written).not.toContain(TWO);
    });

    it("takes turns after a broken rotation file", async () => {
      await writeFile(rotationFile, "{not json");
      const logins = pool();
      expect(start(logins, "s1")).toBe(0);
      expect(start(logins, "s2")).toBe(1);
    });

    it("takes turns within the process when the rotation file cannot be written", async () => {
      await mkdir(rotationFile);
      const error = vi.fn();
      const logins = pool(LOGINS, { logger: { log: vi.fn(), error } });
      expect([start(logins, "s1"), start(logins, "s2"), start(logins, "s3")]).toEqual([0, 1, 0]);
      expect(error).toHaveBeenCalledWith(expect.stringContaining("Could not save"));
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

    it("blocks the login and says the next turn runs on another", () => {
      const { log, logins } = logged();
      expect(logins.leave("s1", 0, limited)).toBe(
        "Login 1 of 2 hit its usage limit; the next turn runs on another login.",
      );
      expect(logins.select()).toBe(1);
      expect(log).toHaveBeenLastCalledWith(
        expect.stringMatching(
          /^Session s1: login 1 of 2 hit its usage limit, out until .+; the next turn runs on another login$/,
        ),
      );
    });

    it("keeps the session on its login if the block ends before its query starts again", () => {
      const resetsAt = Math.floor(Date.now() / 1000) + 60;
      const logins = pool();
      logins.assign(LOGINS, "s1");

      const rateLimit = { status: "rejected" as const, resetsAt };
      logins.leave("s1", 0, failure({ errorKind: "rate_limit", rateLimit }));

      expect(logins.assign(LOGINS, "s1", resetsAt * 1000 + 1).login).toBe(0);
    });

    it("says a refused login was refused", () => {
      expect(pool().leave("s1", 0, failure({ loginRequired: true }))).toBe(
        "Login 1 of 2 was refused; the next turn runs on another login.",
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
