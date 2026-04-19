"""
Ablation study: Thompson Sampling vs UCB1 for the DebugCoachAgent.

Holds everything else constant (same seeds, same REINFORCE interview agent)
and compares the two bandit algorithms on:
  - Debug session win rate over time
  - Per-strategy selection distribution
  - Overall episode reward (indirect effect)

Outputs
-------
  evaluation/plots/ablation_winrate.png      — win-rate curves side by side
  evaluation/plots/ablation_strategy_dist.png — arm distribution comparison
  evaluation/plots/ablation_reward.png       — episode reward comparison

Usage
-----
    python -m evaluation.ablation
    python -m evaluation.ablation --seeds 3 --episodes 300
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import MULTISEED_CONFIG, EVAL_CONFIG, DEBUG_STRATEGIES
from agents.orchestrator import Orchestrator
from simulation.learner_simulator import LearnerSimulator
from evaluation.metrics import MetricsTracker

_COLORS = {"thompson": "#2196F3", "ucb": "#4CAF50", "random": "#FF5722"}
_STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}


# ── Custom orchestrator that exposes per-episode debug win rate ────────────────

class _AblationOrchestrator(Orchestrator):
    """Thin wrapper that also records per-episode debug win rate."""

    def __init__(self, bandit_type: str) -> None:
        super().__init__(random_policy=False)
        # Patch the debug coach to use the chosen bandit
        from agents.debug_coach_agent import DebugCoachAgent
        self.debug_coach = DebugCoachAgent(bandit_type=bandit_type)
        self.debug_win_rates: list[float] = []
        self._bandit_type = bandit_type

    def run_episode(self, learner, episode_num):
        data = super().run_episode(learner, episode_num)
        self.debug_win_rates.append(self.debug_coach.success_rate())
        return data


# ── Runner ─────────────────────────────────────────────────────────────────────

def run_ablation(
    seeds: list[int] | None = None,
    persona: str = "intermediate",
    n_episodes: int = MULTISEED_CONFIG["n_episodes"],
) -> dict:
    seeds = seeds or MULTISEED_CONFIG["seeds"]

    results: dict[str, dict] = {
        bt: {"rewards": [], "hint_rates": [], "win_rates": [], "arm_counts": []}
        for bt in ("thompson", "ucb")
    }

    print(f"\n[Ablation] TS vs UCB1  |  {len(seeds)} seeds × {n_episodes} episodes\n")

    for seed in tqdm(seeds, desc="Seeds"):
        for bt in ("thompson", "ucb"):
            orch = _AblationOrchestrator(bandit_type=bt)
            learner = LearnerSimulator(persona=persona, seed=seed)
            rewards, hints = [], []
            for ep in range(n_episodes):
                data = orch.run_episode(learner, ep)
                rewards.append(data["reward"])
                hints.append(data["hint_rate"])
            results[bt]["rewards"].append(rewards)
            results[bt]["hint_rates"].append(hints)
            results[bt]["win_rates"].append(orch.debug_win_rates)
            results[bt]["arm_counts"].append(
                orch.debug_coach.arm_selection_counts().tolist()
            )

    # Convert to arrays
    for bt in results:
        for k in ("rewards", "hint_rates", "win_rates"):
            results[bt][k] = np.array(results[bt][k])  # (S, T)
        results[bt]["arm_counts"] = np.array(results[bt]["arm_counts"])  # (S, 5)

    return results


# ── Plotting ───────────────────────────────────────────────────────────────────

def _smooth_band(ax, arr: np.ndarray, label: str, color: str, w: int = 20) -> None:
    smoothed = np.array([
        np.convolve(arr[i], np.ones(w) / w, mode="valid")
        for i in range(arr.shape[0])
    ])
    mean, std = smoothed.mean(axis=0), smoothed.std(axis=0)
    x = np.arange(len(mean)) + w
    ax.plot(x, mean, color=color, lw=2.2, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)


def plot_ablation_reward(results: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "ablation_reward.png")
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 5))
        _smooth_band(ax, results["thompson"]["rewards"], "Thompson Sampling", _COLORS["thompson"])
        _smooth_band(ax, results["ucb"]["rewards"], "UCB1", _COLORS["ucb"])
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode Reward")
        ax.set_title("Ablation: Thompson Sampling vs UCB1 — Episode Reward (±1 std)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


def plot_ablation_winrate(results: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "ablation_winrate.png")
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 5))
        _smooth_band(ax, results["thompson"]["win_rates"], "Thompson Sampling", _COLORS["thompson"])
        _smooth_band(ax, results["ucb"]["win_rates"], "UCB1", _COLORS["ucb"])
        ax.set_xlabel("Episode")
        ax.set_ylabel("Cumulative Debug Win Rate")
        ax.set_title("Ablation: Debug Session Win Rate (bug found within 2 attempts)")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


def plot_ablation_strategy_dist(results: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "ablation_strategy_dist.png")
    ts_counts = results["thompson"]["arm_counts"].mean(axis=0)
    ucb_counts = results["ucb"]["arm_counts"].mean(axis=0)
    x = np.arange(len(DEBUG_STRATEGIES))
    w = 0.35

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - w/2, ts_counts,  w, label="Thompson Sampling", color=_COLORS["thompson"], alpha=0.85)
        ax.bar(x + w/2, ucb_counts, w, label="UCB1",              color=_COLORS["ucb"],      alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(DEBUG_STRATEGIES, rotation=20, ha="right")
        ax.set_ylabel("Avg Selections per Seed")
        ax.set_title("Strategy Selection Distribution: Thompson Sampling vs UCB1")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


# ── Summary ────────────────────────────────────────────────────────────────────

def print_ablation_summary(results: dict) -> None:
    print("\n── Ablation Summary ────────────────────────────────────────")
    for bt in ("thompson", "ucb"):
        r = results[bt]["rewards"]
        wr = results[bt]["win_rates"]
        final_r = r[:, -50:].mean()
        final_wr = wr[:, -1].mean()
        print(f"  {bt.upper():<12}: final reward={final_r:.3f}  "
              f"final win_rate={final_wr:.3f}")
    print("────────────────────────────────────────────────────────────\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Ablation: Thompson Sampling vs UCB1")
    p.add_argument("--seeds", type=int, default=len(MULTISEED_CONFIG["seeds"]))
    p.add_argument("--episodes", type=int, default=MULTISEED_CONFIG["n_episodes"])
    p.add_argument("--persona", default="intermediate")
    p.add_argument("--output-dir", default=EVAL_CONFIG["output_dir"])
    args = p.parse_args()

    seeds = MULTISEED_CONFIG["seeds"][:args.seeds]
    os.makedirs(args.output_dir, exist_ok=True)

    results = run_ablation(seeds=seeds, persona=args.persona, n_episodes=args.episodes)
    print_ablation_summary(results)

    print(f"[Ablation] Saving plots to '{args.output_dir}/'")
    plot_ablation_reward(results, args.output_dir)
    plot_ablation_winrate(results, args.output_dir)
    plot_ablation_strategy_dist(results, args.output_dir)
    print("[Ablation] Done.\n")


if __name__ == "__main__":
    main()
