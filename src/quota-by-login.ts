/**
 * The quota of a connection whose sessions run on several logins
 * (credential-pool.ts). Each login is its own account, so each has its own
 * {@link QuotaStatusReporter}: in one snapshot, one account's full week would set
 * the retry time of another's turn. The client gets each account's windows as
 * pools of their own, such as `plan_login2`, "Plan usage (login 2)". A query on
 * no login keeps the plain ids.
 */
import type { RequestError } from "@agentclientprotocol/sdk";
import type {
  QuotaPool,
  QuotaStatusResponse,
  QuotaStatusUpdateNotification,
} from "@agentclientprotocol/sdk/unstable";
import type { Query, SDKRateLimitInfo } from "@anthropic-ai/claude-agent-sdk";
import { QuotaStatusReporter } from "./quota-status.js";

/** A login's index in the pool, or undefined for a query on no login. */
type Login = number | undefined;

const poolIdOf = (login: Login, poolId: string) =>
  login === undefined ? poolId : `${poolId}_login${login + 1}`;

export class QuotaByLogin {
  private readonly reporters = new Map<Login, QuotaStatusReporter>();
  /** The last snapshot pushed. A client that got none holds no pools. */
  private pushed = JSON.stringify({ pools: [] });

  constructor(
    private readonly options: {
      push: (status: QuotaStatusUpdateNotification) => Promise<void>;
      logger: { error: (...args: unknown[]) => void };
      /** The queries of the live sessions, each with the login it runs on. */
      live: () => Array<{ login: Login; query: Query }>;
    },
  ) {}

  /** See {@link QuotaStatusReporter.noteRateLimit}. */
  noteRateLimit(login: Login, info: SDKRateLimitInfo): Promise<void> | undefined {
    return this.of(login).noteRateLimit(info);
  }

  /** See {@link QuotaStatusReporter.exceededError}. */
  exceededError(login: Login, rateLimit: SDKRateLimitInfo, message?: string): RequestError {
    const error = this.of(login).exceededError(rateLimit, message);
    const data = error.data as { poolId?: string };
    if (data.poolId) data.poolId = poolIdOf(login, data.poolId);
    return error;
  }

  /** See {@link QuotaStatusReporter.exceededReset}. */
  exceededReset(login: Login, rateLimit: SDKRateLimitInfo) {
    return this.of(login).exceededReset(rateLimit);
  }

  /** `quota/status`: every login's snapshot, after a usage read through a live
   *  session on it. */
  async status(): Promise<QuotaStatusResponse> {
    for (const { login } of this.options.live()) this.of(login);
    await Promise.all([...this.reporters.values()].map((reporter) => reporter.status()));
    return this.snapshot();
  }

  /** The traffic bills other accounts: every snapshot starts over. */
  reset(): void {
    for (const reporter of this.reporters.values()) reporter.reset();
  }

  private of(login: Login): QuotaStatusReporter {
    let reporter = this.reporters.get(login);
    if (!reporter) {
      reporter = new QuotaStatusReporter({
        push: () => this.push(),
        logger: this.options.logger,
        liveQuery: () => this.options.live().findLast((live) => live.login === login)?.query,
      });
      this.reporters.set(login, reporter);
    }
    return reporter;
  }

  private snapshot(): QuotaStatusResponse {
    const inOrder = [...this.reporters].sort(([a], [b]) => (a ?? -1) - (b ?? -1));
    const pools = inOrder.flatMap(([login, reporter]) =>
      reporter.snapshot().pools.map((pool): QuotaPool => {
        if (login === undefined) return pool;
        const label = `${pool.label} (login ${login + 1})`;
        return { ...pool, poolId: poolIdOf(login, pool.poolId), label };
      }),
    );
    return { pools };
  }

  private async push(): Promise<void> {
    const status = this.snapshot();
    const json = JSON.stringify(status);
    if (json === this.pushed) return;
    this.pushed = json;
    await this.options.push(status);
  }
}
