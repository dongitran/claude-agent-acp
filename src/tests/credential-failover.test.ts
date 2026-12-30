import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RequestError } from "@agentclientprotocol/sdk";
import type { Options } from "@anthropic-ai/claude-agent-sdk";
import { ClaudeAcpAgent, type AcpClient } from "../acp-agent.js";
import { CredentialPool } from "../credential-pool.js";
import { initializeClient, makeMockQuery } from "./helpers.js";
import { successfulResultMessage, userEcho } from "./session-doubles.js";

const sdk = vi.hoisted(() => ({
  query: vi.fn(),
  getSessionMessages: vi.fn().mockResolvedValue([]),
  forkSession: vi.fn(),
}));
vi.mock("@anthropic-ai/claude-agent-sdk", async () => ({
  ...(await vi.importActual<typeof import("@anthropic-ai/claude-agent-sdk")>(
    "@anthropic-ai/claude-agent-sdk",
  )),
  ...sdk,
  resolveSettings: async () => ({ effective: {}, sources: [], provenance: {} }),
  filterEscalatingDefaultMode: (result: any) => result.effective,
}));

const ONE = "token-one-000000000000";
const TWO = "token-two-000000000000";
const THREE = "token-three-0000000000";

describe("CredentialPool", () => {
  let dir: string;
  let stateFile: string;

  beforeEach(async () => {
    vi.spyOn(Math, "random").mockReturnValue(0);
    dir = await mkdtemp(path.join(tmpdir(), "credential-pool-"));
    stateFile = path.join(dir, "state.json");
  });
  afterEach(async () => {
    vi.mocked(Math.random).mockRestore();
    await rm(dir, { recursive: true, force: true });
  });

  const pool = (
    env: Record<string, string> = { CLAUDE_CODE_OAUTH_TOKEN: ONE, CLAUDE_CODE_OAUTH_TOKEN_2: TWO },
  ) => CredentialPool.fromEnv(env, stateFile)!;

  it("is off without a second login", () => {
    expect(CredentialPool.fromEnv({ CLAUDE_CODE_OAUTH_TOKEN: ONE }, stateFile)).toBeUndefined();
    expect(CredentialPool.fromEnv({ CLAUDE_CODE_OAUTH_TOKEN_2: TWO }, stateFile)).toBeUndefined();
    expect(
      CredentialPool.fromEnv(
        { CLAUDE_CODE_OAUTH_TOKEN: ONE, CLAUDE_CODE_OAUTH_TOKEN_2: "  " },
        stateFile,
      ),
    ).toBeUndefined();
    expect(
      CredentialPool.fromEnv(
        { CLAUDE_CODE_OAUTH_TOKEN: ONE, CLAUDE_CODE_OAUTH_TOKEN_2: ONE },
        stateFile,
      ),
    ).toBeUndefined();
  });

  it("takes the numbered logins in numeric order and skips repeats", () => {
    const logins = pool({
      CLAUDE_CODE_OAUTH_TOKEN_10: THREE,
      CLAUDE_CODE_OAUTH_TOKEN_2: TWO,
      CLAUDE_CODE_OAUTH_TOKEN_3: TWO,
      CLAUDE_CODE_OAUTH_TOKEN: ONE,
      CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR: "3",
    });
    expect([...Array(logins.size).keys()].map((index) => logins.token(index))).toEqual([
      ONE,
      TWO,
      THREE,
    ]);
  });

  it("gives new sessions the logins in turn, across processes too", () => {
    const logins = pool();
    expect(["s1", "s2", "s3"].map((session) => logins.loginOf(session))).toEqual([0, 1, 0]);
    expect(pool().loginOf("s4")).toBe(1);
  });

  it("keeps a session and its forks on the session's login", () => {
    const logins = pool();
    expect(logins.loginOf("s1")).toBe(0);
    expect(logins.loginOf("s2")).toBe(1);
    expect(logins.loginOf("s2")).toBe(1);
    expect(logins.loginOf("s1")).toBe(0);
    logins.follow("fork", "s2");
    expect(logins.loginOf("fork")).toBe(1);
    // None of those took a turn: the next new session follows s2.
    expect(logins.loginOf("s3")).toBe(0);
    logins.follow("other", "never-started");
    expect(logins.loginOf("other")).toBe(1);
  });

  it("moves a session off a blocked login, and leaves it where it went", () => {
    const logins = pool();
    expect(logins.loginOf("s1", 1_000)).toBe(0);
    logins.block(0, 5_000);
    expect(logins.loginOf("s1", 2_000)).toBe(1);
    expect(logins.loginOf("s1", 6_000)).toBe(1);
    expect(logins.loginOf("s2", 6_000)).toBe(0);
  });

  it("writes no token to the rotation file, and takes turns without a usable one", async () => {
    const rotationFile = path.join(dir, "acp-credential-rotation.json");
    pool().loginOf("s1");
    const written = await readFile(rotationFile, "utf8");
    expect(written).not.toContain(ONE);
    await writeFile(rotationFile, "{not json");
    const logins = pool();
    expect([logins.loginOf("s1"), logins.loginOf("s2")]).toEqual([0, 1]);
  });

  it("starts a machine that took no turn yet on any login", () => {
    vi.mocked(Math.random).mockReturnValue(0.99);
    const logins = pool();
    expect(["s1", "s2", "s3"].map((session) => logins.loginOf(session))).toEqual([1, 0, 1]);
  });

  it("keeps the turns of other logins that share the config directory", () => {
    const others = { CLAUDE_CODE_OAUTH_TOKEN: THREE, CLAUDE_CODE_OAUTH_TOKEN_2: "other-token" };
    expect(pool().loginOf("a1")).toBe(0);
    expect(pool(others).loginOf("b1")).toBe(0);
    expect(pool().loginOf("a2")).toBe(1);
    expect(pool(others).loginOf("b2")).toBe(1);
  });

  it("skips a blocked login until its block ends", () => {
    const logins = pool();
    expect(logins.select(1_000)).toBe(0);
    logins.block(0, 5_000);
    expect(logins.select(1_000)).toBe(1);
    expect(logins.shouldLeave(0, 1_000)).toBe(true);
    expect(logins.shouldLeave(1, 1_000)).toBe(false);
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

  it("hands a query one login and none of the numbered ones", () => {
    const env = {
      CLAUDE_CODE_OAUTH_TOKEN: ONE,
      CLAUDE_CODE_OAUTH_TOKEN_2: TWO,
      PATH: "/bin",
    };
    const logins = pool();
    expect(logins.covers(env)).toBe(true);
    expect(logins.applyTo(env, 1)).toEqual({ CLAUDE_CODE_OAUTH_TOKEN: TWO, PATH: "/bin" });
    expect(logins.applyTo(env, undefined)).toEqual({ CLAUDE_CODE_OAUTH_TOKEN: ONE, PATH: "/bin" });
    expect(env.CLAUDE_CODE_OAUTH_TOKEN_2).toBe(TWO);
  });

  it("leaves a query that another credential routes alone", () => {
    const logins = pool();
    const covers = (env: Record<string, string>) =>
      logins.covers({ CLAUDE_CODE_OAUTH_TOKEN: ONE, ...env });
    expect(covers({ ANTHROPIC_BASE_URL: "https://gateway.example" })).toBe(true);
    expect(covers({ CLAUDE_CODE_USE_BEDROCK: "0" })).toBe(true);
    expect(covers({ CLAUDE_CODE_OAUTH_TOKEN: "" })).toBe(false);
    expect(covers({ CLAUDE_CODE_OAUTH_TOKEN: "another-token" })).toBe(false);
    expect(covers({ ANTHROPIC_API_KEY: "key" })).toBe(false);
    expect(covers({ ANTHROPIC_AUTH_TOKEN: "token" })).toBe(false);
    expect(covers({ CLAUDE_CODE_USE_BEDROCK: "1" })).toBe(false);
    expect(covers({ CLAUDE_CODE_USE_VERTEX: "true" })).toBe(false);
  });
});

type Behaviour = "ok" | "limited" | "expired" | "unauthorized" | "throttled" | "background";

function synthetic(text: string, error: string) {
  return {
    type: "assistant",
    parent_tool_use_id: null,
    uuid: randomUUID(),
    session_id: "test-session",
    error,
    message: {
      id: randomUUID(),
      type: "message",
      role: "assistant",
      model: "<synthetic>",
      content: [{ type: "text", text }],
      stop_reason: "stop_sequence",
      usage: {
        input_tokens: 0,
        output_tokens: 0,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0,
      },
    },
  };
}

/** What the CLI sends for one prompt on a login that behaves as `behaviour`. */
function turn(behaviour: Behaviour): any[] {
  const failed = (text: string, error: string) => [
    synthetic(text, error),
    successfulResultMessage({ is_error: true, result: text }),
  ];
  const limit = (status: "allowed" | "rejected") => ({
    type: "rate_limit_event",
    rate_limit_info: {
      status,
      resetsAt: Math.floor(Date.now() / 1000) + 3600,
      rateLimitType: "five_hour",
    },
    uuid: randomUUID(),
    session_id: "test-session",
  });
  switch (behaviour) {
    case "ok":
      return [successfulResultMessage()];
    case "background":
      // The turn succeeds; the follow-up Claude Code starts itself (a finished
      // background task) then hits the limit.
      return [
        successfulResultMessage(),
        limit("rejected"),
        synthetic("You've hit your session limit · resets 3pm", "rate_limit"),
        successfulResultMessage({
          is_error: true,
          result: "You've hit your session limit · resets 3pm",
          origin: { kind: "task-notification" },
        }),
      ];
    case "limited":
      return [
        limit("rejected"),
        ...failed("You've hit your session limit · resets 3pm", "rate_limit"),
      ];
    case "expired":
      return failed("Login expired · Please run /login", "authentication_failed");
    case "unauthorized":
      return failed("API Error: 401 Invalid bearer token", "authentication_failed");
    case "throttled":
    default:
      return [
        limit("allowed"),
        ...failed("API Error: Server is temporarily limiting requests", "rate_limit"),
      ];
  }
}

describe("login failover", { timeout: 10_000 }, () => {
  let agent: ClaudeAcpAgent;
  let cwd: string;
  let behaviours: Record<string, Behaviour>;
  let queries: Array<{ options: Options; login: string }>;

  beforeEach(async () => {
    cwd = await mkdtemp(path.join(tmpdir(), "credential-failover-"));
    vi.stubEnv("CLAUDE_CONFIG_DIR", cwd);
    vi.stubEnv("CLAUDE_CODE_OAUTH_TOKEN", ONE);
    vi.stubEnv("CLAUDE_CODE_OAUTH_TOKEN_2", TWO);
    vi.stubEnv("ANTHROPIC_API_KEY", undefined);
    vi.stubEnv("ANTHROPIC_AUTH_TOKEN", undefined);
    vi.stubEnv("ANTHROPIC_MODEL", undefined);
    vi.spyOn(Math, "random").mockReturnValue(0);
    behaviours = { [ONE]: "ok", [TWO]: "ok" };
    queries = [];
    sdk.query.mockImplementation((request: { options: Options; prompt: AsyncIterable<any> }) => {
      const login = request.options.env!.CLAUDE_CODE_OAUTH_TOKEN!;
      queries.push({ options: request.options, login });
      const messages = (async function* () {
        for await (const message of request.prompt) {
          yield userEcho(message);
          yield* turn(behaviours[login]!);
          yield { type: "system", subtype: "session_state_changed", state: "idle" };
        }
      })();
      return Object.assign(makeMockQuery({ close: vi.fn() }), {
        next: messages.next.bind(messages),
        [Symbol.asyncIterator]: () => messages,
      });
    });
    await create();
  });

  afterEach(async () => {
    vi.mocked(Math.random).mockRestore();
    await agent.dispose();
    vi.unstubAllEnvs();
    vi.clearAllMocks();
    await rm(cwd, { recursive: true, force: true });
  });

  async function create() {
    agent = new ClaudeAcpAgent(
      { sessionUpdate: async () => {} } as unknown as AcpClient,
      {
        log() {},
        error() {},
        warn() {},
      } as any,
    );
    await initializeClient(agent, {});
  }

  const newSession = async () => (await agent.newSession({ cwd, mcpServers: [] })).sessionId;
  const prompt = (sessionId: string) =>
    agent.prompt({ sessionId, prompt: [{ type: "text", text: "hi" }] });
  const failure = async (sessionId: string): Promise<RequestError> =>
    prompt(sessionId).then(
      () => {
        throw new Error("the prompt succeeded");
      },
      (error) => error,
    );

  it("runs on the first login and keeps the numbered ones from Claude Code", async () => {
    await expect(prompt(await newSession())).resolves.toMatchObject({ stopReason: "end_turn" });

    expect(queries.map((query) => query.login)).toEqual([ONE]);
    expect(queries[0]!.options.env).not.toHaveProperty("CLAUDE_CODE_OAUTH_TOKEN_2");
  });

  it("gives new sessions the logins in turn, and each keeps its own", async () => {
    const sessions = [await newSession(), await newSession(), await newSession()];
    for (const sessionId of sessions) {
      await expect(prompt(sessionId)).resolves.toMatchObject({ stopReason: "end_turn" });
    }

    expect(queries.map((query) => query.login)).toEqual([ONE, TWO, ONE]);
  });

  it("takes turns with another adapter process", async () => {
    await newSession();
    await agent.dispose();
    await create();
    await newSession();

    expect(queries.map((query) => query.login)).toEqual([ONE, TWO]);
  });

  it("starts a session's query again on the session's login", async () => {
    await newSession();
    const second = await newSession();

    // Other MCP servers: the adapter replaces the session's query.
    const mcpServers = [{ name: "tools", command: "true", args: [], env: [] }];
    await agent.resumeSession({ sessionId: second, cwd, mcpServers });

    expect(queries.map((query) => query.login)).toEqual([ONE, TWO, TWO]);
  });

  it("starts a fork on the login of its source", async () => {
    await newSession();
    const second = await newSession();

    // The copy of the transcript, which the query double never writes.
    sdk.forkSession.mockResolvedValueOnce({ sessionId: randomUUID() });
    await agent.unstable_forkSession({ sessionId: second, cwd, mcpServers: [] });

    expect(queries.map((query) => query.login)).toEqual([ONE, TWO, TWO]);
  });

  it("moves to the next login after a usage limit and resumes the conversation", async () => {
    behaviours[ONE] = "limited";
    const sessionId = await newSession();

    expect((await failure(sessionId)).message).toContain("You've hit your session limit");
    await expect(prompt(sessionId)).resolves.toMatchObject({ stopReason: "end_turn" });

    expect(queries.map((query) => query.login)).toEqual([ONE, TWO]);
    expect(queries[1]!.options.resume).toBe(sessionId);
  });

  it("moves another session before its turn, without failing it", async () => {
    behaviours[ONE] = "limited";
    const first = await newSession();
    await newSession();
    // The third session is on login 1 too.
    const third = await newSession();

    await failure(first);
    await expect(prompt(third)).resolves.toMatchObject({ stopReason: "end_turn" });

    expect(queries.map((query) => query.login)).toEqual([ONE, TWO, ONE, TWO]);
    expect(queries[3]!.options.resume).toBe(third);
  });

  it("moves off a login that fails a follow-up Claude Code started itself", async () => {
    behaviours[ONE] = "background";
    const sessionId = await newSession();

    await expect(prompt(sessionId)).resolves.toMatchObject({ stopReason: "end_turn" });
    await new Promise((resolve) => setImmediate(resolve));
    await expect(prompt(sessionId)).resolves.toMatchObject({ stopReason: "end_turn" });

    expect(queries.map((query) => query.login)).toEqual([ONE, TWO]);
  });

  it("keeps new sessions off a login that is out, also in another process", async () => {
    behaviours[ONE] = "limited";
    await failure(await newSession());
    await agent.dispose();
    await create();

    await expect(prompt(await newSession())).resolves.toMatchObject({ stopReason: "end_turn" });
    await expect(prompt(await newSession())).resolves.toMatchObject({ stopReason: "end_turn" });

    expect(queries.map((query) => query.login)).toEqual([ONE, TWO, TWO]);
  });

  it("keeps the query when every login is out", async () => {
    behaviours = { [ONE]: "limited", [TWO]: "limited" };
    const sessionId = await newSession();

    await failure(sessionId);
    await failure(sessionId);
    const third = await failure(sessionId);

    expect(third.message).toContain("You've hit your session limit");
    expect(queries.map((query) => query.login)).toEqual([ONE, TWO]);
  });

  it("does not switch on a transient rate limit", async () => {
    behaviours[ONE] = "throttled";
    const sessionId = await newSession();

    await failure(sessionId);
    await failure(sessionId);

    expect(queries.map((query) => query.login)).toEqual([ONE]);
  });

  it.each(["expired", "unauthorized"] as const)(
    "reports a refused login as retryable and moves on (%s)",
    async (behaviour) => {
      behaviours[ONE] = behaviour;
      const sessionId = await newSession();

      const error = await failure(sessionId);
      await expect(prompt(sessionId)).resolves.toMatchObject({ stopReason: "end_turn" });

      expect(error.code).not.toBe(RequestError.authRequired().code);
      // Clients such as buzz-acp drop a turn without a retry on these texts.
      expect(error.message).not.toMatch(/Re-authenticate|API Error: 401/);
      expect(error.message).toContain("the next turn runs on another login");
      expect(queries.map((query) => query.login)).toEqual([ONE, TWO]);
    },
  );

  it("asks for a sign-in once no login is left", async () => {
    behaviours = { [ONE]: "expired", [TWO]: "expired" };
    const sessionId = await newSession();

    await failure(sessionId);
    const last = await failure(sessionId);

    expect(last.code).toBe(RequestError.authRequired().code);
    expect(queries.map((query) => query.login)).toEqual([ONE, TWO]);
  });

  it("changes nothing with a single login", async () => {
    vi.stubEnv("CLAUDE_CODE_OAUTH_TOKEN_2", undefined);
    await agent.dispose();
    await create();
    behaviours[ONE] = "limited";
    const sessionId = await newSession();

    await failure(sessionId);
    await failure(sessionId);

    expect(queries.map((query) => query.login)).toEqual([ONE]);
    await expect(readFile(path.join(cwd, "acp-credential-state.json"))).rejects.toThrow();
  });
});
