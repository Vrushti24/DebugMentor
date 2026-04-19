"""
Contextual Thompson Sampling bandit for debug-strategy selection.

Context = (bug_type, frustration_level, time_bucket).
Each (context_bucket, arm) pair has an independent Beta(α, β) distribution.

Update rule (Bernoulli reward):
    α_k ← α_k + r      (r ∈ {0, 1})
    β_k ← β_k + (1 − r)

Selection: sample θ_k ~ Beta(α_k, β_k) for each arm k; pick argmax.
"""

import numpy as np
from config import THOMPSON_CONFIG, DEBUG_STRATEGIES


class ThompsonSamplingBandit:
    """
    Contextual Thompson Sampling over five debugging strategies.

    Context discretisation:
        index = bug_type * (n_frust * n_time) + frustration * n_time + time_bucket
    Total context buckets: 5 × 3 × 3 = 45.
    """

    def __init__(self) -> None:
        cfg = THOMPSON_CONFIG
        self.n_arms = cfg["n_arms"]
        self.n_bug = cfg["n_bug_types"]
        self.n_frust = cfg["n_frustration_levels"]
        self.n_time = cfg["n_time_buckets"]
        self.n_ctx = self.n_bug * self.n_frust * self.n_time  # 45

        # Beta parameters — shape (n_ctx, n_arms)
        self.alphas = np.full((self.n_ctx, self.n_arms), cfg["prior_alpha"])
        self.betas = np.full((self.n_ctx, self.n_arms), cfg["prior_beta"])

        # Bookkeeping
        self.total_pulls = np.zeros((self.n_ctx, self.n_arms), dtype=np.int32)
        self.total_rewards = np.zeros((self.n_ctx, self.n_arms))

        self.strategy_names = DEBUG_STRATEGIES

    # ── Internal ───────────────────────────────────────────────────────────────

    def _ctx(self, bug_type: int, frustration: int, time_bucket: int) -> int:
        return bug_type * (self.n_frust * self.n_time) + frustration * self.n_time + time_bucket

    # ── Public API ─────────────────────────────────────────────────────────────

    def select_arm(
        self, bug_type: int, frustration: int, time_bucket: int
    ) -> tuple[int, str]:
        """
        Thompson-sample each arm and return (arm_idx, strategy_name) with
        the highest sample.
        """
        ctx = self._ctx(bug_type, frustration, time_bucket)
        samples = np.random.beta(self.alphas[ctx], self.betas[ctx])
        arm = int(np.argmax(samples))
        return arm, self.strategy_names[arm]

    def update(
        self,
        bug_type: int,
        frustration: int,
        time_bucket: int,
        arm: int,
        reward: float,
    ) -> None:
        """
        Update Beta posterior for the selected arm.
        reward must be in [0, 1] (typically 0 or 1).
        """
        ctx = self._ctx(bug_type, frustration, time_bucket)
        self.alphas[ctx, arm] += reward
        self.betas[ctx, arm] += 1.0 - reward
        self.total_pulls[ctx, arm] += 1
        self.total_rewards[ctx, arm] += reward

    # ── Diagnostics ────────────────────────────────────────────────────────────

    def get_arm_stats(self) -> dict[str, dict]:
        """Aggregate stats across all context buckets."""
        total_sel = self.total_pulls.sum(axis=0)
        total_rew = self.total_rewards.sum(axis=0)
        win_rates = np.where(total_sel > 0, total_rew / total_sel, 0.0)
        return {
            name: {
                "selections": int(total_sel[i]),
                "win_rate": float(win_rates[i]),
            }
            for i, name in enumerate(self.strategy_names)
        }

    def posterior_means(
        self, bug_type: int, frustration: int, time_bucket: int
    ) -> np.ndarray:
        """E[θ_k] = α_k / (α_k + β_k) for each arm in the given context."""
        ctx = self._ctx(bug_type, frustration, time_bucket)
        return self.alphas[ctx] / (self.alphas[ctx] + self.betas[ctx])

    def arm_selection_counts(self) -> np.ndarray:
        """Total pulls per arm across all contexts (1-D array, length n_arms)."""
        return self.total_pulls.sum(axis=0)
