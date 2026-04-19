"""
Trains DebugMentor for all three learner personas (500 episodes each) and
produces a side-by-side comparison of learning dynamics.

Outputs
-------
  evaluation/plots/persona_reward_curves.png   — smoothed reward, 3 curves
  evaluation/plots/persona_hint_rates.png      — smoothed hint rate, 3 curves
  evaluation/plots/persona_final_mastery.png   — grouped bar: topic skill at end
  evaluation/plots/persona_summary.png         — final-performance comparison

Usage
-----
    python -m evaluation.persona_comparison
    python -m evaluation.persona_comparison --episodes 300 --seed 42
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

from config import TOPICS, PERSONAS, EVAL_CONFIG, TRAINING_CONFIG
from agents.orchestrator import Orchestrator
from simulation.learner_simulator import LearnerSimulator
from evaluation.metrics import MetricsTracker

_PERSONA_COLORS = {
    "beginner":     "#FF5722",
    "intermediate": "#2196F3",
    "advanced":     "#4CAF50",
}
_STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}


# ── Training ───────────────────────────────────────────────────────────────────

def train_persona(
    persona: str,
    n_episodes: int = TRAINING_CONFIG["n_episodes"],
    seed: int = 42,
) -> tuple[Orchestrator, MetricsTracker]:
    orch = Orchestrator(random_policy=False, log_dir=None)
    learner = LearnerSimulator(persona=persona, seed=seed)
    metrics = MetricsTracker()
    for ep in range(n_episodes):
        data = orch.run_episode(learner, ep)
        metrics.record_episode(data)
    return orch, metrics


def train_all(
    n_episodes: int = TRAINING_CONFIG["n_episodes"],
    seed: int = 42,
) -> dict[str, tuple[Orchestrator, MetricsTracker]]:
    results = {}
    print(f"\n[PersonaComparison] Training all 3 personas × {n_episodes} episodes\n")
    for persona in PERSONAS:
        print(f"  Training: {persona}...")
        orch, metrics = train_persona(persona, n_episodes, seed)
        results[persona] = (orch, metrics)
        s = metrics.summarize()
        print(f"    → reward={s['mean_reward']:+.3f}  "
              f"hint_rate={s['mean_hint_rate']:.2f}  "
              f"final_10={s['final_10_mean_reward']:.3f}")
    return results


# ── Helpers ────────────────────────────────────────────────────────────────────

def _smooth(arr, w=None):
    w = w or EVAL_CONFIG["smoothing_window"]
    return np.convolve(arr, np.ones(w) / w, mode="valid")


# ── Plots ──────────────────────────────────────────────────────────────────────

def plot_reward_curves(results: dict, out_dir: str, n_ep: int) -> str:
    path = os.path.join(out_dir, "persona_reward_curves.png")
    w = EVAL_CONFIG["smoothing_window"]
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 5))
        for persona, (_, metrics) in results.items():
            arr = np.array(metrics.rewards)
            ax.plot(arr, alpha=0.15, color=_PERSONA_COLORS[persona], lw=0.7)
            sm = _smooth(arr, w)
            ax.plot(np.arange(len(sm)) + w, sm,
                    color=_PERSONA_COLORS[persona], lw=2.4, label=persona.capitalize())
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode Reward")
        ax.set_title(f"Learning Curves by Persona  ({n_ep} episodes, seed=42)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


def plot_hint_rates(results: dict, out_dir: str, n_ep: int) -> str:
    path = os.path.join(out_dir, "persona_hint_rates.png")
    w = EVAL_CONFIG["smoothing_window"]
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 5))
        for persona, (_, metrics) in results.items():
            arr = np.array(metrics.hint_rates)
            ax.plot(arr, alpha=0.15, color=_PERSONA_COLORS[persona], lw=0.7)
            sm = _smooth(arr, w)
            ax.plot(np.arange(len(sm)) + w, sm,
                    color=_PERSONA_COLORS[persona], lw=2.4, label=persona.capitalize())
        ax.set_xlabel("Episode")
        ax.set_ylabel("Hints per Question (avg)")
        ax.set_title("Hint Rate by Persona — lower means more independent learning")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


def plot_final_mastery(results: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "persona_final_mastery.png")
    n_topics = len(TOPICS)
    x = np.arange(n_topics)
    width = 0.26

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(12, 5))
        for i, (persona, (_, metrics)) in enumerate(results.items()):
            mastery = metrics.topic_mastery_at_end()
            vals = [mastery.get(t, 0) for t in TOPICS]
            offset = (i - 1) * width
            bars = ax.bar(x + offset, vals, width,
                          label=persona.capitalize(),
                          color=_PERSONA_COLORS[persona], alpha=0.85)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([t.capitalize() for t in TOPICS])
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Final Skill (Laplace-smoothed success rate)")
        ax.set_title("Topic Mastery at End of Training — by Persona")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


def plot_summary(results: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "persona_summary.png")
    personas = list(results.keys())
    final_rewards = [results[p][1].summarize()["final_10_mean_reward"] for p in personas]
    hint_rates    = [results[p][1].summarize()["mean_hint_rate"]        for p in personas]
    colors = [_PERSONA_COLORS[p] for p in personas]

    with plt.rc_context(_STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

        bars1 = ax1.bar(personas, final_rewards, color=colors, alpha=0.85)
        ax1.set_title("Final-10 Episode Reward by Persona")
        ax1.set_ylabel("Mean Reward")
        for bar, v in zip(bars1, final_rewards):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                     f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")

        bars2 = ax2.bar(personas, hint_rates, color=colors, alpha=0.85)
        ax2.set_title("Mean Hints per Question by Persona")
        ax2.set_ylabel("Hints / Question")
        for bar, v in zip(bars2, hint_rates):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")

        fig.suptitle("DebugMentor: Performance by Learner Persona", fontsize=13,
                     fontweight="bold")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Per-persona training comparison")
    p.add_argument("--episodes", type=int, default=TRAINING_CONFIG["n_episodes"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default=EVAL_CONFIG["output_dir"])
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    results = train_all(n_episodes=args.episodes, seed=args.seed)

    print(f"\n[PersonaComparison] Saving plots to '{args.output_dir}/'")
    plot_reward_curves(results, args.output_dir, args.episodes)
    plot_hint_rates(results, args.output_dir, args.episodes)
    plot_final_mastery(results, args.output_dir)
    plot_summary(results, args.output_dir)
    print("[PersonaComparison] Done.\n")

    # Print summary table
    print(f"\n{'Persona':<15} {'Final-10 Reward':>16} {'Mean Hint Rate':>15} {'Mastery (avg)':>14}")
    print("─" * 62)
    for persona, (_, metrics) in results.items():
        s = metrics.summarize()
        avg_mastery = np.mean(list(s["topic_mastery"].values()))
        print(f"{persona.capitalize():<15} {s['final_10_mean_reward']:>16.3f} "
              f"{s['mean_hint_rate']:>15.3f} {avg_mastery:>14.3f}")


if __name__ == "__main__":
    main()
