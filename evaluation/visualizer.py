"""
Visualizer: produces learning-curve plots and saves them as PNG files.

Plots generated
---------------
1. reward_curve.png        — smoothed episode reward (trained vs random)
2. hint_rate.png           — smoothed hint rate over training
3. topic_mastery.png       — per-topic skill progression
4. strategy_usage.png      — Thompson Sampling arm selection counts
5. policy_comparison.png   — bar chart: random vs trained final performance
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for headless runs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from config import TOPICS, DEBUG_STRATEGIES, EVAL_CONFIG
from evaluation.metrics import MetricsTracker, compare_policies

_COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]
_STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
}


class Visualizer:
    def __init__(self, output_dir: str | None = None) -> None:
        self.out = output_dir or EVAL_CONFIG["output_dir"]
        os.makedirs(self.out, exist_ok=True)

    # ── Public entry point ─────────────────────────────────────────────────────

    def plot_all(
        self,
        trained: MetricsTracker,
        random_baseline: MetricsTracker | None = None,
        debug_coach=None,
    ) -> None:
        """Generate and save all plots."""
        print(f"\n[Visualizer] Saving plots to '{self.out}/'")
        self.plot_reward_curve(trained, random_baseline)
        self.plot_hint_rate(trained, random_baseline)
        self.plot_topic_mastery(trained)
        if debug_coach is not None:
            self.plot_strategy_usage(debug_coach)
        if random_baseline is not None:
            self.plot_policy_comparison(trained, random_baseline)
        print("[Visualizer] All plots saved.\n")

    # ── Individual plots ───────────────────────────────────────────────────────

    def plot_reward_curve(
        self,
        trained: MetricsTracker,
        random_baseline: MetricsTracker | None = None,
    ) -> str:
        path = os.path.join(self.out, "reward_curve.png")
        with plt.rc_context(_STYLE):
            fig, ax = plt.subplots(figsize=(10, 5))
            self._plot_smoothed(ax, trained.rewards, "Trained (REINFORCE)", _COLORS[0])
            if random_baseline is not None:
                self._plot_smoothed(
                    ax, random_baseline.rewards, "Random Policy", _COLORS[1], linestyle="--"
                )
            ax.set_xlabel("Episode")
            ax.set_ylabel("Episode Reward")
            ax.set_title("DebugMentor — Reward over Training Episodes")
            ax.legend()
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
        print(f"  → {path}")
        return path

    def plot_hint_rate(
        self,
        trained: MetricsTracker,
        random_baseline: MetricsTracker | None = None,
    ) -> str:
        path = os.path.join(self.out, "hint_rate.png")
        with plt.rc_context(_STYLE):
            fig, ax = plt.subplots(figsize=(10, 5))
            self._plot_smoothed(ax, trained.hint_rates, "Trained", _COLORS[0])
            if random_baseline is not None:
                self._plot_smoothed(
                    ax, random_baseline.hint_rates, "Random", _COLORS[1], linestyle="--"
                )
            ax.set_xlabel("Episode")
            ax.set_ylabel("Hints per Question (avg)")
            ax.set_title("Hint Rate over Training (lower = more independent learner)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
        print(f"  → {path}")
        return path

    def plot_topic_mastery(self, trained: MetricsTracker) -> str:
        path = os.path.join(self.out, "topic_mastery.png")
        skill_mat = trained.skill_matrix()  # (n_ep, 5)
        if skill_mat.shape[0] == 0:
            return path
        window = EVAL_CONFIG["smoothing_window"]
        with plt.rc_context(_STYLE):
            fig, ax = plt.subplots(figsize=(10, 5))
            for i, topic in enumerate(TOPICS):
                series = skill_mat[:, i]
                smoothed = np.convolve(series, np.ones(window) / window, mode="valid")
                x = np.arange(len(smoothed)) + window
                ax.plot(x, smoothed, label=topic.capitalize(),
                        color=_COLORS[i % len(_COLORS)])
            ax.set_xlabel("Episode")
            ax.set_ylabel("Estimated Skill (0–1)")
            ax.set_title("Topic Mastery Progression")
            ax.set_ylim(0, 1)
            ax.legend(ncol=2)
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
        print(f"  → {path}")
        return path

    def plot_strategy_usage(self, debug_coach) -> str:
        path = os.path.join(self.out, "strategy_usage.png")
        counts = debug_coach.arm_selection_counts()
        stats = debug_coach.strategy_stats()
        win_rates = [stats[s]["win_rate"] for s in DEBUG_STRATEGIES]

        with plt.rc_context(_STYLE):
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

            # Bar: selection counts
            x = np.arange(len(DEBUG_STRATEGIES))
            ax1.bar(x, counts, color=_COLORS)
            ax1.set_title("Strategy Selection Counts")
            ax1.set_ylabel("# Times Selected")
            ax1.set_xticks(x)
            ax1.set_xticklabels(DEBUG_STRATEGIES, rotation=20, ha="right")

            # Bar: win rates
            ax2.bar(x, win_rates, color=_COLORS)
            ax2.set_title("Strategy Win Rates")
            ax2.set_ylabel("P(bug found within 2 attempts)")
            ax2.set_ylim(0, 1)
            ax2.set_xticks(x)
            ax2.set_xticklabels(DEBUG_STRATEGIES, rotation=20, ha="right")

            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
        print(f"  → {path}")
        return path

    def plot_policy_comparison(
        self,
        trained: MetricsTracker,
        random_baseline: MetricsTracker,
    ) -> str:
        path = os.path.join(self.out, "policy_comparison.png")
        comp = compare_policies(trained, random_baseline)
        metrics = comp["metric"]
        trained_vals = comp["trained"]
        random_vals = comp["random"]

        x = np.arange(len(metrics))
        width = 0.35
        with plt.rc_context(_STYLE):
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.bar(x - width / 2, random_vals, width, label="Random Policy", color=_COLORS[1])
            ax.bar(x + width / 2, trained_vals, width, label="Trained (REINFORCE)", color=_COLORS[0])
            ax.set_xticks(x)
            ax.set_xticklabels(metrics, rotation=10, ha="right")
            ax.set_ylabel("Value")
            ax.set_title("Random vs Trained Policy — Final Performance")
            ax.legend()
            for i, (rv, tv) in enumerate(zip(random_vals, trained_vals)):
                pct = comp["improvement_%"][i]
                sign = "+" if pct >= 0 else ""
                ax.annotate(f"{sign}{pct}%", xy=(i + width / 2, tv),
                            xytext=(0, 5), textcoords="offset points",
                            ha="center", fontsize=9, color=_COLORS[0])
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
        print(f"  → {path}")
        return path

    # ── Helper ────────────────────────────────────────────────────────────────

    def _plot_smoothed(
        self, ax, series: list[float], label: str, color: str,
        linestyle: str = "-", window: int | None = None
    ) -> None:
        w = window or EVAL_CONFIG["smoothing_window"]
        arr = np.array(series, dtype=float)
        ax.plot(arr, alpha=0.2, color=color, linewidth=0.8)
        if len(arr) >= w:
            smoothed = np.convolve(arr, np.ones(w) / w, mode="valid")
            x = np.arange(len(smoothed)) + w
            ax.plot(x, smoothed, label=label, color=color,
                    linewidth=2.2, linestyle=linestyle)
        else:
            ax.plot(arr, label=label, color=color, linewidth=2.2, linestyle=linestyle)
