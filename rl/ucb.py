"""
UCB1 Contextual Bandit for debug-strategy selection (ablation alternative).

UCB1 selection rule:
    k* = argmax_k  [ Q̄_k(ctx) + c · sqrt( ln t(ctx) / N_k(ctx) ) ]

where:
    Q̄_k(ctx)  = running average reward for arm k in context ctx
    N_k(ctx)  = number of pulls of arm k in context ctx
    t(ctx)    = total pulls in context ctx
    c         = exploration constant (√2 by default)

Initialisation: each arm is pulled once (round-robin) before UCB kicks in,
ensuring the sqrt term is defined for all arms.
"""

from __future__ import annotations

import numpy as np
from config import UCB_CONFIG, DEBUG_STRATEGIES


class UCBBandit:
    """
    Contextual UCB1 bandit sharing the same API as ThompsonSamplingBandit
    so the two can be swapped in DebugCoachAgent without any other changes.

    Context encoding is identical: 5 bug_types × 3 frustration × 3 time = 45 buckets.
    """

    def __init__(self) -> None:
        cfg = UCB_CONFIG
        self.n_arms = cfg["n_arms"]
        self.n_bug = cfg["n_bug_types"]
        self.n_frust = cfg["n_frustration_levels"]
        self.n_time = cfg["n_time_buckets"]
        self.n_ctx = self.n_bug * self.n_frust * self.n_time
        self.c = cfg["exploration_constant"]

        # Q̄_k(ctx): shape (n_ctx, n_arms)
        self.q_values = np.zeros((self.n_ctx, self.n_arms))
        # N_k(ctx): pull counts per (ctx, arm)
        self.counts = np.zeros((self.n_ctx, self.n_arms), dtype=np.int32)
        # t(ctx): total pulls per context
        self.total_ctx_pulls = np.zeros(self.n_ctx, dtype=np.int32)

        self.strategy_names = DEBUG_STRATEGIES

    # ── Internal ───────────────────────────────────────────────────────────────

    def _ctx(self, bug_type: int, frustration: int, time_bucket: int) -> int:
        return (bug_type * self.n_frust * self.n_time
                + frustration * self.n_time
                + time_bucket)

    # ── Public API (mirrors ThompsonSamplingBandit) ────────────────────────────

    def select_arm(
        self, bug_type: int, frustration: int, time_bucket: int
    ) -> tuple[int, str]:
        """
        Return (arm_idx, strategy_name) via UCB1.

        During initialisation (t < n_arms), cycle through arms to ensure each
        is tried at least once before the confidence bound is meaningful.
        """
        ctx = self._ctx(bug_type, frustration, time_bucket)
        t = int(self.total_ctx_pulls[ctx])

        if t < self.n_arms:
            # Forced exploration: pull arms in round-robin order
            arm = t % self.n_arms
        else:
            bonus = self.c * np.sqrt(np.log(t) / (self.counts[ctx] + 1e-10))
            ucb_scores = self.q_values[ctx] + bonus
            arm = int(np.argmax(ucb_scores))

        return arm, self.strategy_names[arm]

    def update(
        self,
        bug_type: int,
        frustration: int,
        time_bucket: int,
        arm: int,
        reward: float,
    ) -> None:
        """Incremental mean update for selected arm."""
        ctx = self._ctx(bug_type, frustration, time_bucket)
        self.counts[ctx, arm] += 1
        self.total_ctx_pulls[ctx] += 1
        n = self.counts[ctx, arm]
        # Welford-style running mean: Q̄ ← Q̄ + (r − Q̄) / n
        self.q_values[ctx, arm] += (reward - self.q_values[ctx, arm]) / n

    # ── Diagnostics ────────────────────────────────────────────────────────────

    def get_arm_stats(self) -> dict[str, dict]:
        total_sel = self.counts.sum(axis=0)
        total_rew = (self.q_values * self.counts).sum(axis=0)
        win_rates = np.where(total_sel > 0, total_rew / total_sel, 0.0)
        return {
            name: {
                "selections": int(total_sel[i]),
                "win_rate": float(win_rates[i]),
            }
            for i, name in enumerate(self.strategy_names)
        }

    def arm_selection_counts(self) -> np.ndarray:
        return self.counts.sum(axis=0)

    def posterior_means(
        self, bug_type: int, frustration: int, time_bucket: int
    ) -> np.ndarray:
        """Return Q̄ values (UCB estimate of mean reward) for each arm."""
        ctx = self._ctx(bug_type, frustration, time_bucket)
        return self.q_values[ctx].copy()
