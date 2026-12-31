import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { AcpClient } from "../../acp-client.js";
import { ClaudeAcpAgent } from "../../v1/acp-agent.js";
import { DEFAULT_CONTEXT_USAGE } from "../helpers.js";

const mockQuery = vi.hoisted(() => vi.fn());
const execFileSpy = vi.hoisted(() => vi.fn());

vi.mock("@anthropic-ai/claude-agent-sdk", async () => ({
  ...(await vi.importActual<typeof import("@anthropic-ai/claude-agent-sdk")>(
    "@anthropic-ai/claude-agent-sdk",
  )),
  query: mockQuery,
}));

// `claude auth status` never answers, so no test spawns a real CLI.
vi.mock("node:child_process", async () => {
  const actual = await vi.importActual<typeof import("node:child_process")>("node:child_process");
  return { ...actual, execFile: execFileSpy };
});

const MINUTE = 60_000;
const KILLED = new Error("Claude Code process terminated by signal SIGKILL");
const state = (value: "running" | "idle") => ({
  type: "system",
  subtype: "session_state_changed",
  state: value,
  uuid: `state-${value}`,
  session_id: "test-session",
});
const answered = [
  state("running"),
  {
    type: "result",
    subtype: "success",
    stop_reason: "end_turn",
    is_error: false,
    result: "done",
    errors: [],
    duration_ms: 0,
    duration_api_ms: 0,
    num_turns: 1,
    total_cost_usd: 0,
    usage: {
      input_tokens: 0,
      output_tokens: 0,
      cache_read_input_tokens: 0,
      cache_creation_input_tokens: 0,
    },
    modelUsage: {},
    permission_denials: [],
    uuid: "result",
    session_id: "test-session",
  },
  state("idle"),
];

/** What one Claude Code process does: a step per prompt (its messages, or the error that ends it), and `dies`, which
 *  ends it while nothing runs. */
type Process = { steps?: Array<unknown[] | Error>; dies?: Promise<Error> };

function claudeProcess(input: AsyncIterable<any>, { steps = [], dies }: Process) {
  const left = [...steps];
  let close!: () => void;
  const closed = new Promise<"closed">((resolve) => (close = () => resolve("closed")));
  async function* messages() {
    const prompts = input[Symbol.asyncIterator]();
    for (;;) {
      const next = await Promise.race([prompts.next(), closed, ...(dies ? [dies] : [])]);
      if (next instanceof Error) throw next;
      if (next === "closed" || next.done) return;
      yield {
        type: "user",
        message: next.value.message,
        parent_tool_use_id: null,
        uuid: next.value.uuid,
        session_id: "test-session",
        isReplay: true,
      };
      const step = left.shift() ?? answered;
      if (step instanceof Error) throw step;
      yield* step;
    }
  }
  return Object.assign(messages(), {
    initializationResult: async () => ({
      models: [{ value: "id", displayName: "name", description: "description" }],
      account: {},
    }),
    accountInfo: async () => ({}),
    setModel: async () => {},
    setPermissionMode: async () => {},
    supportedCommands: async () => [],
    mcpServerStatus: async () => [],
    getContextUsage: async () => DEFAULT_CONTEXT_USAGE,
    interrupt: vi.fn(async () => {}),
    stopTask: vi.fn(async () => {}),
    enableRemoteControl: vi.fn(async () => ({ session_url: "https://example.invalid/s" })),
    close: vi.fn(() => close()),
  });
}

describe("a session whose Claude Code process is gone", () => {
  let configDir: string;
  let agent: ClaudeAcpAgent;
  let queries: Array<ReturnType<typeof claudeProcess>>;

  beforeEach(async () => {
    configDir = await mkdtemp(path.join(os.tmpdir(), "session-respawn-test-"));
    vi.stubEnv("CLAUDE_CONFIG_DIR", configDir);
    vi.stubEnv("CLAUDE_CODE_EXECUTABLE", "claude");
    // The clock and the look for idle sessions are the test's; the adapter's pauses between messages are real.
    vi.useFakeTimers({ toFake: ["Date", "setInterval", "clearInterval"] });
    queries = [];
  });

  afterEach(async () => {
    await agent.dispose();
    expect(vi.getTimerCount()).toBe(0);
    vi.useRealTimers();
    vi.unstubAllEnvs();
    vi.resetAllMocks();
    await rm(configDir, { recursive: true, force: true });
  });

  async function start(...processes: Process[]) {
    mockQuery.mockImplementation(({ prompt }) => {
      queries.push(claudeProcess(prompt, processes[queries.length] ?? {}));
      return queries.at(-1);
    });
    const client = { sessionUpdate: async () => {}, extNotification: async () => {} };
    agent = new ClaudeAcpAgent(client as unknown as AcpClient, { log() {}, error() {} });
    await agent.initialize({ protocolVersion: 1, clientCapabilities: {} });
    return (await agent.newSession({ cwd: os.tmpdir(), mcpServers: [] })).sessionId;
  }
  const ask = (sessionId: string) =>
    agent.prompt({ sessionId, prompt: [{ type: "text", text: "hello" }] });
  const isAnswered = { stopReason: "end_turn" };

  /** The process behind the session is a new one, which goes on with the stored conversation. */
  function expectResumed(sessionId: string, processes = 2) {
    expect(mockQuery).toHaveBeenCalledTimes(processes);
    expect(mockQuery.mock.lastCall![0].options).toMatchObject({ resume: sessionId });
  }

  it("answers the prompt that is sent again after the process was killed in its turn", async () => {
    const sessionId = await start({ steps: [answered, KILLED] });
    await expect(ask(sessionId)).resolves.toMatchObject(isAnswered);
    await expect(ask(sessionId)).rejects.toThrow("exited unexpectedly");
    await expect(ask(sessionId)).resolves.toMatchObject(isAnswered);
    expectResumed(sessionId);
  });

  it("answers the next prompt after the process was killed between two turns", async () => {
    let kill!: (error: Error) => void;
    const dies = new Promise<Error>((resolve) => (kill = resolve));
    const sessionId = await start({ steps: [answered], dies });
    await expect(ask(sessionId)).resolves.toMatchObject(isAnswered);
    kill(KILLED);
    await vi.waitFor(() => expect(agent.sessions[sessionId].queryClosed).toBe(true));
    await expect(ask(sessionId)).resolves.toMatchObject(isAnswered);
    expectResumed(sessionId);
  });

  it("starts one process for two prompts that arrive together", async () => {
    const sessionId = await start({ steps: [KILLED] });
    await expect(ask(sessionId)).rejects.toThrow("exited unexpectedly");
    await Promise.all([ask(sessionId), ask(sessionId)]);
    expectResumed(sessionId);
  });

  it("stays closed once the client closed it", async () => {
    const sessionId = await start({ steps: [KILLED] });
    await expect(ask(sessionId)).rejects.toThrow("exited unexpectedly");
    await agent.closeSession({ sessionId });
    await expect(ask(sessionId)).rejects.toThrow();
    expect(mockQuery).toHaveBeenCalledTimes(1);
  });

  describe("because it was idle", () => {
    const IDLE_FOR = 30;
    beforeEach(() => vi.stubEnv("CLAUDE_AGENT_SESSION_IDLE_MINUTES", String(IDLE_FOR)));

    it("ends the process of an idle session and starts one for its next prompt", async () => {
      const sessionId = await start();
      await ask(sessionId);
      await vi.advanceTimersByTimeAsync((IDLE_FOR - 2) * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(4 * MINUTE);
      expect(queries[0].close).toHaveBeenCalledTimes(1);
      expect(mockQuery).toHaveBeenCalledTimes(1);
      await expect(ask(sessionId)).resolves.toMatchObject(isAnswered);
      expectResumed(sessionId);
      // The new process is closed in its turn.
      await vi.advanceTimersByTimeAsync((IDLE_FOR + 2) * MINUTE);
      expect(queries[1].close).toHaveBeenCalledTimes(1);
      await expect(ask(sessionId)).resolves.toMatchObject(isAnswered);
      expectResumed(sessionId, 3);
    });

    it("counts from the end of the last turn, not of the first", async () => {
      const sessionId = await start();
      await ask(sessionId);
      await vi.advanceTimersByTimeAsync((IDLE_FOR - 5) * MINUTE);
      await ask(sessionId);
      await vi.advanceTimersByTimeAsync((IDLE_FOR - 5) * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
    });

    it.each([
      ["runs", [state("running")]],
      ["waits for a process that says nothing", []],
    ])("leaves a session alone while its turn %s", async (_, step) => {
      const sessionId = await start({ steps: [answered, step] });
      await ask(sessionId);
      const turn = ask(sessionId);
      await vi.advanceTimersByTimeAsync(3 * IDLE_FOR * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
      await agent.closeSession({ sessionId });
      await turn;
    });

    it("leaves a session alone while Claude Code works in it on its own", async () => {
      const sessionId = await start({ steps: [[...answered, state("running")]] });
      await ask(sessionId);
      await vi.waitFor(() =>
        expect(agent.sessions[sessionId]).toMatchObject({
          lastTurnEndedAt: expect.any(Number),
          lastSessionState: "running",
        }),
      );
      await vi.advanceTimersByTimeAsync(3 * IDLE_FOR * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
    });

    it("leaves a session alone while a background task of it runs", async () => {
      const sessionId = await start();
      await ask(sessionId);
      const tasks = agent.sessions[sessionId].liveBackgroundTasks as Map<string, unknown>;
      tasks.set("task", {});
      await vi.advanceTimersByTimeAsync(3 * IDLE_FOR * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
      tasks.clear();
      await vi.advanceTimersByTimeAsync(2 * MINUTE);
      expect(queries[0].close).toHaveBeenCalledTimes(1);
    });

    it.each([
      [
        "an option",
        (sessionId: string) =>
          agent.setSessionConfigOption({ sessionId, configId: "model", value: "id" }),
      ],
      ["a mode", (sessionId: string) => agent.setSessionMode({ sessionId, modeId: "plan" })],
      [
        "a message for a running turn",
        (sessionId: string) =>
          agent.steer({
            sessionId,
            prompt: [{ type: "text", text: "hello" }],
            _meta: { steering: { idleBehavior: "promptRequired" } },
          }),
      ],
    ])("takes %s for a session whose process it ended", async (_, send) => {
      const sessionId = await start();
      await ask(sessionId);
      await vi.advanceTimersByTimeAsync((IDLE_FOR + 2) * MINUTE);
      await send(sessionId);
      expectResumed(sessionId);
    });

    it("ends the process of a session that never ran a turn", async () => {
      const sessionId = await start();
      await vi.advanceTimersByTimeAsync((IDLE_FOR - 2) * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(4 * MINUTE);
      expect(queries[0].close).toHaveBeenCalledTimes(1);
      await expect(ask(sessionId)).resolves.toMatchObject(isAnswered);
    });

    it("does not keep a process for a task that a level signal ended", async () => {
      const sessionId = await start();
      await ask(sessionId);
      const tasks = agent.sessions[sessionId].liveBackgroundTasks as Map<string, unknown>;
      tasks.set("task", { isSubagent: true, endedPerLevel: "ended" });
      await vi.advanceTimersByTimeAsync((IDLE_FOR + 2) * MINUTE);
      expect(queries[0].close).toHaveBeenCalledTimes(1);
    });

    it("keeps the process for a prompt that has not reached the queue yet", async () => {
      const sessionId = await start();
      await ask(sessionId);
      await vi.advanceTimersByTimeAsync((IDLE_FOR - 1) * MINUTE);
      let release!: () => void;
      const guard = vi
        .spyOn(agent as any, "runClaudeSubscriptionGuard")
        .mockReturnValueOnce(new Promise<void>((resolve) => (release = resolve)));
      const turn = ask(sessionId);
      await vi.advanceTimersByTimeAsync(3 * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
      release();
      await expect(turn).resolves.toMatchObject(isAnswered);
      guard.mockRestore();
    });

    it("keeps the process while Remote Control is on", async () => {
      const sessionId = await start();
      const remote = (command: string) =>
        agent.prompt({ sessionId, prompt: [{ type: "text", text: command }] });
      await remote("/remote-control");
      await vi.advanceTimersByTimeAsync(3 * IDLE_FOR * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
      await remote("/remote-control off");
      await vi.advanceTimersByTimeAsync((IDLE_FOR + 2) * MINUTE);
      expect(queries[0].close).toHaveBeenCalledTimes(1);
    });

    it.each<[string, (session: any) => void, (session: any) => void]>([
      [
        "a command of the adapter runs",
        (session) => (session.adapterCommands = { busy: true, abort() {} }),
        (session) => (session.adapterCommands = undefined),
      ],
      [
        "Claude waits for the user",
        (session) => (session.openUserInputs = new Set([{}])),
        (session) => session.openUserInputs.clear(),
      ],
    ])("keeps the process while %s", async (_, occupy, release) => {
      const sessionId = await start();
      await ask(sessionId);
      occupy(agent.sessions[sessionId]);
      await vi.advanceTimersByTimeAsync(3 * IDLE_FOR * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
      release(agent.sessions[sessionId]);
      await vi.advanceTimersByTimeAsync(2 * MINUTE);
      expect(queries[0].close).toHaveBeenCalledTimes(1);
    });

    it("starts a process for a rewind of a session whose process it ended", async () => {
      const sessionId = await start();
      await ask(sessionId);
      await vi.advanceTimersByTimeAsync((IDLE_FOR + 2) * MINUTE);
      vi.spyOn(agent as any, "supportsAirRewind").mockReturnValue(true);
      const rewound = vi
        .spyOn(agent as any, "rewindLiveSession")
        .mockImplementation(async () => ({ outcome: "seen" }));
      await agent.airRewindSession({ sessionId, cursorId: "before:u" });
      expect(rewound).toHaveBeenCalled();
      expectResumed(sessionId);
      expect(agent.sessions[sessionId].queryClosed).toBeFalsy();
    });

    it("leaves a session whose process died to its next prompt", async () => {
      const sessionId = await start({ steps: [answered, KILLED] });
      await ask(sessionId);
      await expect(ask(sessionId)).rejects.toThrow("exited unexpectedly");
      await vi.advanceTimersByTimeAsync(3 * IDLE_FOR * MINUTE);
      expect(agent.sessions[sessionId].queryGone).toBe("its process died");
      await expect(ask(sessionId)).resolves.toMatchObject(isAnswered);
    });
  });

  it.each([undefined, "", "0", "-5", "soon"])(
    "keeps an idle session's process when the minutes are %j",
    async (minutes) => {
      vi.stubEnv("CLAUDE_AGENT_SESSION_IDLE_MINUTES", minutes);
      const sessionId = await start();
      await ask(sessionId);
      await vi.advanceTimersByTimeAsync(7 * 24 * 60 * MINUTE);
      expect(queries[0].close).not.toHaveBeenCalled();
    },
  );
});
