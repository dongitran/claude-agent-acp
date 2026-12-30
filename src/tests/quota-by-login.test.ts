import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { QuotaStatusUpdateNotification } from "@agentclientprotocol/sdk/unstable";
import type { Query, SDKRateLimitInfo } from "@anthropic-ai/claude-agent-sdk";
import { QuotaByLogin } from "../quota-by-login.js";
import { usageRead } from "./helpers.js";

/** Unix seconds of the fake clock. */
const NOW = 1699900000;
const HOUR = 3600;

const rejected = (
  rateLimitType: "five_hour" | "seven_day",
  inSeconds: number,
): SDKRateLimitInfo => ({
  status: "rejected",
  rateLimitType,
  utilization: 1,
  resetsAt: NOW + inSeconds,
});

const iso = (inSeconds: number) => new Date((NOW + inSeconds) * 1000).toISOString();

/** A live session on `login`, whose usage read reports `percent` of the 5-hour window. */
function session(login: number | undefined, percent: number) {
  const read = vi.fn(async () =>
    usageRead({ five_hour: { utilization: percent, resets_at: iso(HOUR) }, seven_day: null }),
  );
  return {
    login,
    read,
    query: { usage_EXPERIMENTAL_MAY_CHANGE_DO_NOT_RELY_ON_THIS_API_YET: read } as unknown as Query,
  };
}

function quotas(live: Array<ReturnType<typeof session>> = []) {
  const pushed: QuotaStatusUpdateNotification[] = [];
  const quota = new QuotaByLogin({
    push: async (status) => {
      pushed.push(status);
    },
    logger: { error: vi.fn() },
    live: () => live,
  });
  return { quota, pushed };
}

describe("QuotaByLogin", () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["Date"], now: NOW * 1000 });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("shows each login's windows as pools of their own", async () => {
    const { quota, pushed } = quotas();

    quota.noteRateLimit(1, rejected("seven_day", 6 * 24 * HOUR));
    quota.noteRateLimit(0, rejected("five_hour", HOUR));

    const { pools } = await quota.status();
    expect(pools.map(({ poolId, label, state }) => [poolId, label, state])).toEqual([
      ["plan_login1", "Plan usage (login 1)", "exhausted"],
      ["plan_login2", "Plan usage (login 2)", "exhausted"],
    ]);
    expect(pushed.at(-1)).toEqual({ pools });
  });

  it("does not let one login's full week set another's retry time", () => {
    const { quota } = quotas();
    quota.noteRateLimit(1, rejected("seven_day", 6 * 24 * HOUR));
    quota.noteRateLimit(0, rejected("five_hour", HOUR));

    const error = quota.exceededError(0, rejected("five_hour", HOUR), "limit");

    expect(error.data).toMatchObject({ poolId: "plan_login1", resetsAt: iso(HOUR) });
    expect(quota.exceededReset(0, rejected("five_hour", HOUR)).resetsAt).toBe(iso(HOUR));
  });

  it("reads each login's usage through a session on that login", async () => {
    const one = session(0, 12);
    const two = session(1, 90);
    const { quota } = quotas([one, two]);

    const { pools } = await quota.status();

    expect(pools.map((pool) => [pool.poolId, pool.meters[0]?.usedPercent])).toEqual([
      ["plan_login1", 12],
      ["plan_login2", 90],
    ]);
    expect(one.read).toHaveBeenCalled();
    expect(two.read).toHaveBeenCalled();
  });

  it("keeps the plain pool ids without logins", async () => {
    const { quota } = quotas([session(undefined, 5)]);

    const { pools } = await quota.status();

    expect(pools.map(({ poolId, label }) => [poolId, label])).toEqual([["plan", "Plan usage"]]);
    const error = quota.exceededError(undefined, rejected("five_hour", HOUR));
    expect(error.data).toMatchObject({ poolId: "plan" });
  });

  it("starts over at reset", async () => {
    const { quota, pushed } = quotas();
    quota.noteRateLimit(0, rejected("five_hour", HOUR));
    quota.noteRateLimit(1, rejected("five_hour", HOUR));
    await Promise.resolve();

    quota.reset();

    await vi.waitFor(() => expect(pushed.at(-1)).toEqual({ pools: [] }));
    expect(await quota.status()).toEqual({ pools: [] });
  });
});
