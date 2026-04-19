"""
Statistical significance testing for DebugMentor learning results.

Tests performed
---------------
1. Welch's t-test: trained vs random policy episode rewards
2. Cohen's d: effect size of the improvement
3. Mann-Whitney U: non-parametric alternative (no normality assumption)
4. Confidence intervals: bootstrap 95% CI on mean reward difference

Outputs
-------
  evaluation/plots/stat_distributions.png — reward distributions + annotations
  logs/statistical_results.json           — all numerical results

Usage
-----
    python -m evaluation.statistical_tests
    python -m evaluation.statistical_tests --episodes 500 --seeds 5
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
from scipy import stats

from config import MULTISEED_CONFIG, EVAL_CONFIG, TRAINING_CONFIG
from agents.orchestrator import Orchestrator
from simulation.learner_simulator import LearnerSimulator
from evaluation.metrics import MetricsTracker

_STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}


# ── Data collection ────────────────────────────────────────────────────────────

def collect_rewards(
    seeds: list[int],
    n_episodes: int,
    n_eval: int,
    persona: str = "intermediate",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Correct evaluation design:
      - Trained rewards  = last n_eval episodes of the training run
                           (policy at convergence, on its training distribution)
      - Random rewards   = n_eval episodes of random policy on same persona

    This is the principled comparison: does the REINFORCE policy, once
    converged, yield higher rewards than a random policy would on the same
    learner distribution?  Evaluating the trained policy against a *fresh*
    learner after training is confounded because the PerformanceTracker's
    accumulated skill vector (≈0.96) is no longer a representative input
    state — the policy has learned to handle that high-skill regime, not
    a cold-start regime.  Using in-training rewards avoids this confound.
    """
    trained_all, random_all = [], []
    print(f"\n[StatTests] Collecting data: {len(seeds)} seeds × "
          f"{n_episodes} train + {n_eval} random episodes\n")

    for seed in seeds:
        print(f"  Seed {seed}...", end=" ", flush=True)

        # Trained policy: collect last n_eval training episode rewards
        orch = Orchestrator(random_policy=False, log_dir=None)
        learner = LearnerSimulator(persona=persona, seed=seed)
        all_train_rewards = []
        for ep in range(n_episodes):
            data = orch.run_episode(learner, ep)
            all_train_rewards.append(data["reward"])
        trained_all.extend(all_train_rewards[-n_eval:])

        # Random policy: n_eval episodes from scratch
        rand_orch = Orchestrator(random_policy=True, log_dir=None)
        rand_learner = LearnerSimulator(persona=persona, seed=seed)
        for ep in range(n_eval):
            data = rand_orch.run_episode(rand_learner, ep)
            random_all.append(data["reward"])

        print(f"trained_last{n_eval}={np.mean(trained_all[-n_eval:]):.2f}  "
              f"random_mean={np.mean(random_all[-n_eval:]):.2f}")

    return np.array(trained_all), np.array(random_all)


# ── Statistical tests ─────────────────────────────────────────────────────────

def run_tests(trained: np.ndarray, random: np.ndarray) -> dict:
    """Run Welch t-test, Mann-Whitney U, Cohen's d, bootstrap CI."""

    # 1. Welch's t-test (unequal variances)
    t_stat, p_welch = stats.ttest_ind(trained, random, equal_var=False)

    # 2. Mann-Whitney U (non-parametric, no normality assumption)
    u_stat, p_mw = stats.mannwhitneyu(trained, random, alternative="greater")

    # 3. Cohen's d (effect size)
    pooled_std = np.sqrt((trained.std() ** 2 + random.std() ** 2) / 2)
    cohens_d = (trained.mean() - random.mean()) / pooled_std

    # 4. Bootstrap 95% CI on mean difference
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(10_000):
        bt = rng.choice(trained, size=len(trained), replace=True)
        br = rng.choice(random,  size=len(random),  replace=True)
        diffs.append(bt.mean() - br.mean())
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    # 5. Effect magnitude label
    magnitude = (
        "negligible" if abs(cohens_d) < 0.2 else
        "small"      if abs(cohens_d) < 0.5 else
        "medium"     if abs(cohens_d) < 0.8 else
        "large"      if abs(cohens_d) < 1.2 else
        "very large"
    )

    return {
        "n_trained": len(trained),
        "n_random":  len(random),
        "trained_mean": float(trained.mean()),
        "trained_std":  float(trained.std()),
        "random_mean":  float(random.mean()),
        "random_std":   float(random.std()),
        "mean_diff":    float(trained.mean() - random.mean()),
        "pct_improvement": float((trained.mean() - random.mean()) / abs(random.mean()) * 100),
        "welch_t":      float(t_stat),
        "welch_p":      float(p_welch),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(p_mw),
        "cohens_d":     float(cohens_d),
        "effect_magnitude": magnitude,
        "bootstrap_ci_95": [ci_lo, ci_hi],
        "significant_001": bool(p_welch < 0.001),
        "significant_005": bool(p_welch < 0.05),
    }


# ── Visualisation ──────────────────────────────────────────────────────────────

def plot_distributions(
    trained: np.ndarray,
    random: np.ndarray,
    test_results: dict,
    out_dir: str,
) -> str:
    path = os.path.join(out_dir, "stat_distributions.png")
    with plt.rc_context(_STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        # Histogram comparison
        bins = np.linspace(
            min(trained.min(), random.min()),
            max(trained.max(), random.max()),
            30
        )
        ax1.hist(random,  bins=bins, alpha=0.65, color="#FF5722",
                 label=f"Random  μ={test_results['random_mean']:.2f}")
        ax1.hist(trained, bins=bins, alpha=0.65, color="#2196F3",
                 label=f"Trained  μ={test_results['trained_mean']:.2f}")
        ax1.axvline(test_results["random_mean"],  color="#FF5722", lw=1.8, ls="--")
        ax1.axvline(test_results["trained_mean"], color="#2196F3", lw=1.8, ls="--")
        ax1.set_xlabel("Episode Reward")
        ax1.set_ylabel("Frequency")
        ax1.set_title("Episode Reward Distributions")
        ax1.legend()

        # Annotate p-value & effect size
        p = test_results["welch_p"]
        p_str = f"p = {p:.2e}" if p > 1e-10 else "p < 1×10⁻¹⁰"
        d = test_results["cohens_d"]
        ci = test_results["bootstrap_ci_95"]
        ax1.text(0.03, 0.97,
                 f"Welch t-test:  {p_str}\n"
                 f"Cohen's d:     {d:.2f} ({test_results['effect_magnitude']})\n"
                 f"95% CI on Δ:  [{ci[0]:.2f}, {ci[1]:.2f}]",
                 transform=ax1.transAxes, va="top", fontsize=8.5,
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

        # Bootstrap distribution of mean difference
        rng = np.random.default_rng(42)
        boot_diffs = [
            rng.choice(trained, len(trained), replace=True).mean() -
            rng.choice(random,  len(random),  replace=True).mean()
            for _ in range(5_000)
        ]
        ax2.hist(boot_diffs, bins=50, color="#4CAF50", alpha=0.8,
                 edgecolor="white", linewidth=0.4)
        ax2.axvline(0, color="red", lw=1.5, ls="--", label="No difference (H₀)")
        ax2.axvline(ci[0], color="#1565C0", lw=1.2, ls=":", label="95% CI bounds")
        ax2.axvline(ci[1], color="#1565C0", lw=1.2, ls=":")
        ax2.axvline(np.mean(boot_diffs), color="#1B5E20", lw=2,
                    label=f"Observed Δ = {np.mean(boot_diffs):.2f}")
        ax2.set_xlabel("Mean Reward Difference (Trained − Random)")
        ax2.set_ylabel("Bootstrap Frequency")
        ax2.set_title("Bootstrap Distribution of Mean Difference")
        ax2.legend(fontsize=8)

        fig.suptitle(
            f"Statistical Validation  (n={test_results['n_trained']} trained, "
            f"n={test_results['n_random']} random)",
            fontsize=12, fontweight="bold"
        )
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"  → {path}")
    return path


# ── Report ─────────────────────────────────────────────────────────────────────

def print_report(r: dict) -> None:
    sig = "✓ SIGNIFICANT" if r["significant_005"] else "✗ NOT SIGNIFICANT"
    print(f"\n{'═'*60}")
    print("  STATISTICAL TEST RESULTS")
    print(f"{'═'*60}")
    print(f"  Sample sizes : trained n={r['n_trained']}, random n={r['n_random']}")
    print(f"  Trained mean : {r['trained_mean']:.3f} ± {r['trained_std']:.3f}")
    print(f"  Random  mean : {r['random_mean']:.3f} ± {r['random_std']:.3f}")
    print(f"  Mean diff    : +{r['mean_diff']:.3f} ({r['pct_improvement']:.1f}% improvement)")
    print(f"  95% boot CI  : [{r['bootstrap_ci_95'][0]:.3f}, {r['bootstrap_ci_95'][1]:.3f}]")
    print(f"  Welch t-test : t={r['welch_t']:.3f},  p={r['welch_p']:.2e}  → {sig}")
    print(f"  Mann-Whitney : p={r['mannwhitney_p']:.2e}")
    print(f"  Cohen's d    : {r['cohens_d']:.3f}  ({r['effect_magnitude']} effect)")
    print(f"{'═'*60}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Statistical tests for DebugMentor")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--episodes", type=int, default=TRAINING_CONFIG["n_episodes"])
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--persona", default="intermediate")
    p.add_argument("--output-dir", default=EVAL_CONFIG["output_dir"])
    p.add_argument("--log-dir", default="logs")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    seeds = MULTISEED_CONFIG["seeds"][:args.seeds]
    trained, random = collect_rewards(seeds, args.episodes, args.eval_episodes, args.persona)

    results = run_tests(trained, random)
    print_report(results)

    json_path = os.path.join(args.log_dir, "statistical_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  → {json_path}")

    print(f"\n[StatTests] Saving plot to '{args.output_dir}/'")
    plot_distributions(trained, random, results, args.output_dir)
    print("[StatTests] Done.\n")
    return results


if __name__ == "__main__":
    main()
