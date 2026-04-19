"""
Multi-seed evaluation: trains DebugMentor across N independent seeds and
computes mean ± std to provide statistically valid learning curves.

Outputs
-------
  evaluation/plots/multiseed_reward.png      — reward curve with shaded ±1 std band
  evaluation/plots/multiseed_hint_rate.png   — hint-rate curve with shaded band
  evaluation/plots/multiseed_final_bar.png   — final-episode stats across seeds

Usage
-----
    python -m evaluation.multi_seed_eval
    python -m evaluation.multi_seed_eval --seeds 10 --episodes 300
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import MULTISEED_CONFIG, EVAL_CONFIG, TOPICS
from agents.orchestrator import Orchestrator
from simulation.learner_simulator import LearnerSimulator
from evaluation.metrics import MetricsTracker

_COLORS = {"trained": "#2196F3", "random": "#FF5722"}
_STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}


# ── Core runner ────────────────────────────────────────────────────────────────

def run_one_seed(
    seed: int,
    persona: str = "intermediate",
    n_episodes: int = MULTISEED_CONFIG["n_episodes"],
    random_policy: bool = False,
) -> MetricsTracker:
    orch = Orchestrator(random_policy=random_policy)
    learner = LearnerSimulator(persona=persona, seed=seed)
    metrics = MetricsTracker()
    for ep in range(n_episodes):
        data = orch.run_episode(learner, ep)
        metrics.record_episode(data)
    return metrics


def run_multi_seed(
    seeds: list[int] | None = None,
    persona: str = "intermediate",
    n_episodes: int = MULTISEED_CONFIG["n_episodes"],
    n_random_episodes: int = EVAL_CONFIG["n_eval_episodes"],
) -> dict:
    """
    Train across all seeds and collect reward/hint arrays.

    Returns a results dict with keys:
        trained_rewards   : (n_seeds, n_episodes)
        trained_hints     : (n_seeds, n_episodes)
        trained_skills    : (n_seeds, n_episodes, n_topics)
        random_rewards    : (n_seeds, n_random_episodes)
        seeds             : list[int]
    """
    seeds = seeds or MULTISEED_CONFIG["seeds"]

    trained_rewards, trained_hints, trained_skills = [], [], []
    random_rewards = []

    print(f"\n[MultiSeed] {len(seeds)} seeds × {n_episodes} episodes "
          f"({persona} persona)\n")

    for seed in tqdm(seeds, desc="Seeds"):
        t_metrics = run_one_seed(seed, persona, n_episodes, random_policy=False)
        r_metrics = run_one_seed(seed, persona, n_random_episodes, random_policy=True)

        trained_rewards.append(t_metrics.rewards)
        trained_hints.append(t_metrics.hint_rates)
        trained_skills.append(t_metrics.skill_history)
        random_rewards.append(r_metrics.rewards)

    return {
        "trained_rewards": np.array(trained_rewards),     # (S, T)
        "trained_hints":   np.array(trained_hints),       # (S, T)
        "trained_skills":  np.array(trained_skills),      # (S, T, 5)
        "random_rewards":  np.array(random_rewards),      # (S, R)
        "seeds":           seeds,
        "n_episodes":      n_episodes,
        "persona":         persona,
    }


# ── Summary statistics ─────────────────────────────────────────────────────────

def summarize(results: dict) -> dict:
    tr = results["trained_rewards"]   # (S, T)
    rr = results["random_rewards"]    # (S, R)
    th = results["trained_hints"]     # (S, T)

    def _stats(arr):
        return {"mean": float(arr.mean()), "std": float(arr.std()),
                "ci95": float(1.96 * arr.std() / np.sqrt(len(arr)))}

    return {
        "trained_final_reward": _stats(tr[:, -10:].mean(axis=1)),
        "random_mean_reward":   _stats(rr.mean(axis=1)),
        "trained_final_hint":   _stats(th[:, -10:].mean(axis=1)),
        "improvement_pct": float(
            (tr[:, -10:].mean() - rr.mean()) / abs(rr.mean()) * 100
        ),
    }


# ── Plotting ───────────────────────────────────────────────────────────────────

def _smooth(arr: np.ndarray, w: int) -> np.ndarray:
    kernel = np.ones(w) / w
    return np.convolve(arr, kernel, mode="valid")


def plot_multiseed_reward(results: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "multiseed_reward.png")
    tr = results["trained_rewards"]   # (S, T)
    rr = results["random_rewards"]    # (S, R)
    w = EVAL_CONFIG["smoothing_window"]

    # Smooth each seed then aggregate
    smoothed = np.array([_smooth(tr[i], w) for i in range(tr.shape[0])])
    mean, std = smoothed.mean(axis=0), smoothed.std(axis=0)
    x = np.arange(len(mean)) + w

    r_mean = float(rr.mean())
    r_std = float(rr.std())

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(x, mean, color=_COLORS["trained"], lw=2.2, label="Trained — mean")
        ax.fill_between(x, mean - std, mean + std,
                        color=_COLORS["trained"], alpha=0.18, label="±1 std")
        ax.axhline(r_mean, color=_COLORS["random"], lw=1.8,
                   linestyle="--", label=f"Random baseline ({r_mean:.2f}±{r_std:.2f})")
        ax.fill_between(x, r_mean - r_std, r_mean + r_std,
                        color=_COLORS["random"], alpha=0.10)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode Reward")
        ax.set_title(f"Multi-Seed Reward Curve  (n={len(results['seeds'])} seeds, "
                     f"{results['n_episodes']} episodes)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


def plot_multiseed_hint_rate(results: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "multiseed_hint_rate.png")
    th = results["trained_hints"]
    w = EVAL_CONFIG["smoothing_window"]

    smoothed = np.array([_smooth(th[i], w) for i in range(th.shape[0])])
    mean, std = smoothed.mean(axis=0), smoothed.std(axis=0)
    x = np.arange(len(mean)) + w

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(x, mean, color=_COLORS["trained"], lw=2.2, label="Hints/question — mean")
        ax.fill_between(x, np.clip(mean - std, 0, None), mean + std,
                        color=_COLORS["trained"], alpha=0.18, label="±1 std")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Hints per Question (avg)")
        ax.set_title("Multi-Seed Hint Rate over Training")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


def plot_final_bar(results: dict, out_dir: str) -> str:
    path = os.path.join(out_dir, "multiseed_final_bar.png")
    tr = results["trained_rewards"]
    rr = results["random_rewards"]

    final_trained = tr[:, -50:].mean(axis=1)   # last 50 eps per seed
    mean_random   = rr.mean(axis=1)

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        seeds_str = [f"s={s}" for s in results["seeds"]]
        x = np.arange(len(results["seeds"]))
        w = 0.35
        ax.bar(x - w/2, mean_random,   w, label="Random",  color=_COLORS["random"],  alpha=0.8)
        ax.bar(x + w/2, final_trained, w, label="Trained", color=_COLORS["trained"], alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(seeds_str)
        ax.set_ylabel("Mean Episode Reward")
        ax.set_title("Per-Seed Final Performance: Random vs Trained")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Multi-seed evaluation for DebugMentor")
    p.add_argument("--seeds", type=int, default=len(MULTISEED_CONFIG["seeds"]))
    p.add_argument("--episodes", type=int, default=MULTISEED_CONFIG["n_episodes"])
    p.add_argument("--persona", default="intermediate")
    p.add_argument("--output-dir", default=EVAL_CONFIG["output_dir"])
    args = p.parse_args()

    seeds = list(range(args.seeds)) if args.seeds != len(MULTISEED_CONFIG["seeds"]) \
            else MULTISEED_CONFIG["seeds"]
    os.makedirs(args.output_dir, exist_ok=True)

    results = run_multi_seed(seeds=seeds, persona=args.persona, n_episodes=args.episodes)
    stats = summarize(results)

    print("\n── Multi-Seed Summary ──────────────────────────────────────")
    print(f"  Trained final reward : {stats['trained_final_reward']['mean']:.3f} "
          f"± {stats['trained_final_reward']['std']:.3f} "
          f"(95% CI ±{stats['trained_final_reward']['ci95']:.3f})")
    print(f"  Random mean reward   : {stats['random_mean_reward']['mean']:.3f} "
          f"± {stats['random_mean_reward']['std']:.3f}")
    print(f"  Improvement          : +{stats['improvement_pct']:.1f}%")
    print(f"  Trained hint rate    : {stats['trained_final_hint']['mean']:.3f} "
          f"± {stats['trained_final_hint']['std']:.3f}")
    print("────────────────────────────────────────────────────────────\n")

    # Save stats to JSON
    json_path = os.path.join(args.output_dir, "multiseed_stats.json")
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  → {json_path}")

    print(f"\n[MultiSeed] Saving plots to '{args.output_dir}/'")
    plot_multiseed_reward(results, args.output_dir)
    plot_multiseed_hint_rate(results, args.output_dir)
    plot_final_bar(results, args.output_dir)
    print("[MultiSeed] Done.\n")


if __name__ == "__main__":
    main()
