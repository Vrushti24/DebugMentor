"""
Evaluation metrics: aggregates episode data and computes comparison statistics.
"""

from __future__ import annotations

import numpy as np
from config import TOPICS, EVAL_CONFIG


class MetricsTracker:
    """
    Collects episode-level metrics returned by Orchestrator.run_episode().

    After training, call summarize() for aggregate stats or pass to Visualizer.
    """

    def __init__(self) -> None:
        self.rewards: list[float] = []
        self.hint_rates: list[float] = []
        self.questions_per_ep: list[int] = []
        self.debug_sessions: list[int] = []
        self.policy_losses: list[float] = []
        # skill_history[ep] = list of 5 floats (one per topic)
        self.skill_history: list[list[float]] = []

    def record_episode(self, episode_data: dict) -> None:
        self.rewards.append(episode_data["reward"])
        self.hint_rates.append(episode_data["hint_rate"])
        self.questions_per_ep.append(episode_data["questions"])
        self.debug_sessions.append(episode_data["debug_sessions"])
        self.policy_losses.append(episode_data.get("policy_loss", 0.0))
        self.skill_history.append(episode_data["skill_vector"])

    # ── Derived series ─────────────────────────────────────────────────────────

    def smoothed_rewards(self, window: int | None = None) -> np.ndarray:
        w = window or EVAL_CONFIG["smoothing_window"]
        r = np.array(self.rewards)
        kernel = np.ones(w) / w
        return np.convolve(r, kernel, mode="valid")

    def smoothed_hint_rates(self, window: int | None = None) -> np.ndarray:
        w = window or EVAL_CONFIG["smoothing_window"]
        h = np.array(self.hint_rates)
        return np.convolve(h, np.ones(w) / w, mode="valid")

    def skill_matrix(self) -> np.ndarray:
        """Shape: (n_episodes, n_topics)."""
        return np.array(self.skill_history)

    def topic_mastery_at_end(self) -> dict[str, float]:
        if not self.skill_history:
            return {}
        final = self.skill_history[-1]
        return {t: final[i] for i, t in enumerate(TOPICS)}

    # ── Summary ────────────────────────────────────────────────────────────────

    def summarize(self) -> dict:
        n = len(self.rewards)
        if n == 0:
            return {}
        r = np.array(self.rewards)
        h = np.array(self.hint_rates)
        return {
            "n_episodes": n,
            "mean_reward": float(r.mean()),
            "std_reward": float(r.std()),
            "final_10_mean_reward": float(r[-10:].mean()) if n >= 10 else float(r.mean()),
            "mean_hint_rate": float(h.mean()),
            "final_10_hint_rate": float(h[-10:].mean()) if n >= 10 else float(h.mean()),
            "topic_mastery": self.topic_mastery_at_end(),
        }


def compare_policies(
    trained_metrics: MetricsTracker,
    random_metrics: MetricsTracker,
) -> dict:
    """
    Side-by-side comparison of a trained vs random policy.
    Returns a printable summary dict.
    """
    ts = trained_metrics.summarize()
    rs = random_metrics.summarize()
    return {
        "metric": ["mean_reward", "final_10_mean_reward", "mean_hint_rate"],
        "trained": [ts["mean_reward"], ts["final_10_mean_reward"], ts["mean_hint_rate"]],
        "random": [rs["mean_reward"], rs["final_10_mean_reward"], rs["mean_hint_rate"]],
        "improvement_%": [
            _pct_change(rs["mean_reward"], ts["mean_reward"]),
            _pct_change(rs["final_10_mean_reward"], ts["final_10_mean_reward"]),
            _pct_change(rs["mean_hint_rate"], ts["mean_hint_rate"]),
        ],
    }


def _pct_change(baseline: float, new: float) -> float:
    if baseline == 0:
        return 0.0
    return round((new - baseline) / abs(baseline) * 100, 1)
