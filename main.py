"""
DebugMentor — entry point.

Usage
-----
    python main.py                          # train intermediate persona, 500 episodes
    python main.py --persona beginner       # beginner persona
    python main.py --episodes 200 --seed 7  # shorter run with fixed seed
    python main.py --no-eval                # skip evaluation/plots
"""

import argparse
import logging
import os
import sys

# ── Fix import paths ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # fallback if tqdm not installed
        total = kwargs.get("total", "?")
        print(f"Running {total} episodes ...")
        return iterable

from config import TRAINING_CONFIG, EVAL_CONFIG, PERSONAS
from agents.orchestrator import Orchestrator
from simulation.learner_simulator import LearnerSimulator
from evaluation.metrics import MetricsTracker, compare_policies
from evaluation.visualizer import Visualizer

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(name)s | %(message)s",
)


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    persona: str = "intermediate",
    n_episodes: int = TRAINING_CONFIG["n_episodes"],
    seed: int | None = None,
    verbose: bool = False,
) -> tuple[Orchestrator, MetricsTracker]:
    """
    Train DebugMentor for n_episodes with the given learner persona.

    Returns the trained orchestrator and collected metrics.
    """
    print(f"\n{'='*60}")
    print(f"  DebugMentor — Training ({persona} persona, {n_episodes} episodes)")
    print(f"{'='*60}\n")

    orchestrator = Orchestrator(random_policy=False)
    learner = LearnerSimulator(persona=persona, seed=seed)
    metrics = MetricsTracker()

    for ep in tqdm(range(n_episodes), total=n_episodes, desc="Training"):
        episode_data = orchestrator.run_episode(learner, ep)
        metrics.record_episode(episode_data)

        if verbose and (ep + 1) % 50 == 0:
            summary = metrics.summarize()
            print(
                f"  Ep {ep+1:>4} | reward={summary['mean_reward']:+.3f} "
                f"| hints/q={summary['mean_hint_rate']:.2f} "
                f"| loss={episode_data['policy_loss']:.4f}"
            )

    return orchestrator, metrics


# ── Random baseline ────────────────────────────────────────────────────────────

def run_random_baseline(
    persona: str = "intermediate",
    n_episodes: int | None = None,
    seed: int | None = None,
) -> MetricsTracker:
    n = n_episodes or EVAL_CONFIG["n_eval_episodes"]
    print(f"\n[Baseline] Running random policy for {n} episodes ...")
    random_orch = Orchestrator(random_policy=True)
    learner = LearnerSimulator(persona=persona, seed=seed)
    metrics = MetricsTracker()
    for ep in range(n):
        data = random_orch.run_episode(learner, ep)
        metrics.record_episode(data)
    return metrics


# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate(
    trained_orch: Orchestrator,
    persona: str = "intermediate",
    n_eval: int | None = None,
    seed: int | None = None,
) -> MetricsTracker:
    n = n_eval or EVAL_CONFIG["n_eval_episodes"]
    print(f"\n[Eval] Evaluating trained policy for {n} episodes ...")
    eval_metrics = MetricsTracker()
    learner = LearnerSimulator(persona=persona, seed=seed)
    for ep in range(n):
        data = trained_orch.run_episode(learner, ep)
        eval_metrics.record_episode(data)
    return eval_metrics


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_summary(
    trained_metrics: MetricsTracker,
    random_metrics: MetricsTracker,
    trained_orch: Orchestrator,
) -> None:
    print("\n" + "="*60)
    print("  RESULTS SUMMARY")
    print("="*60)

    comp = compare_policies(trained_metrics, random_metrics)
    col_w = 22
    print(f"\n{'Metric':<{col_w}} {'Random':>10} {'Trained':>10} {'Δ %':>8}")
    print("-" * (col_w + 32))
    for m, r, t, p in zip(
        comp["metric"], comp["random"], comp["trained"], comp["improvement_%"]
    ):
        sign = "+" if p >= 0 else ""
        print(f"{m:<{col_w}} {r:>10.3f} {t:>10.3f} {sign}{p:>7.1f}%")

    print("\nTopic mastery at end of training:")
    mastery = trained_metrics.topic_mastery_at_end()
    for topic, skill in mastery.items():
        bar = "█" * int(skill * 20)
        print(f"  {topic:<10} {skill:.3f}  {bar}")

    print("\nDebug strategy stats (Thompson Sampling):")
    stats = trained_orch.debug_coach.strategy_stats()
    for strategy, s in stats.items():
        print(f"  {strategy:<20} selections={s['selections']:>4}  "
              f"win_rate={s['win_rate']:.3f}")

    print(f"\nDebug Coach success rate: {trained_orch.debug_coach.success_rate():.1%}")
    print("="*60 + "\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DebugMentor — RL Interview Coach")
    p.add_argument("--persona", choices=PERSONAS, default="intermediate")
    p.add_argument("--episodes", type=int, default=TRAINING_CONFIG["n_episodes"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-eval", action="store_true", help="Skip evaluation and plots")
    p.add_argument("--verbose", action="store_true", help="Print progress every 50 episodes")
    p.add_argument("--output-dir", default=EVAL_CONFIG["output_dir"],
                   help="Directory for saved plots")
    p.add_argument("--multi-seed", action="store_true",
                   help="Run multi-seed statistical evaluation after training")
    p.add_argument("--ablation", action="store_true",
                   help="Run Thompson Sampling vs UCB1 ablation study")
    p.add_argument("--trace", action="store_true",
                   help="Show step-by-step interaction trace (before/after)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Train ────────────────────────────────────────────────────────────────
    trained_orch, train_metrics = train(
        persona=args.persona,
        n_episodes=args.episodes,
        seed=args.seed,
        verbose=args.verbose,
    )

    if args.no_eval:
        print("\nSkipping evaluation (--no-eval).")
        return

    # ── Random baseline ───────────────────────────────────────────────────────
    random_metrics = run_random_baseline(
        persona=args.persona,
        n_episodes=min(args.episodes, EVAL_CONFIG["n_eval_episodes"]),
        seed=args.seed,
    )

    # ── Print summary ─────────────────────────────────────────────────────────
    print_summary(train_metrics, random_metrics, trained_orch)

    # ── Standard plots ────────────────────────────────────────────────────────
    viz = Visualizer(output_dir=args.output_dir)
    viz.plot_all(
        trained=train_metrics,
        random_baseline=random_metrics,
        debug_coach=trained_orch.debug_coach,
    )

    # ── Optional: multi-seed statistical evaluation ───────────────────────────
    if args.multi_seed:
        from evaluation.multi_seed_eval import run_multi_seed, summarize
        from evaluation.multi_seed_eval import (plot_multiseed_reward,
                                                 plot_multiseed_hint_rate,
                                                 plot_final_bar)
        results = run_multi_seed(persona=args.persona, n_episodes=args.episodes)
        stats = summarize(results)
        print(f"\n[Multi-Seed] Trained final reward: "
              f"{stats['trained_final_reward']['mean']:.3f} "
              f"± {stats['trained_final_reward']['std']:.3f} "
              f"(95% CI ±{stats['trained_final_reward']['ci95']:.3f})")
        print(f"[Multi-Seed] Improvement over random: "
              f"+{stats['improvement_pct']:.1f}%")
        plot_multiseed_reward(results, args.output_dir)
        plot_multiseed_hint_rate(results, args.output_dir)
        plot_final_bar(results, args.output_dir)

    # ── Optional: ablation study ──────────────────────────────────────────────
    if args.ablation:
        from evaluation.ablation import (run_ablation, print_ablation_summary,
                                          plot_ablation_reward, plot_ablation_winrate,
                                          plot_ablation_strategy_dist)
        ab_results = run_ablation(persona=args.persona, n_episodes=args.episodes)
        print_ablation_summary(ab_results)
        plot_ablation_reward(ab_results, args.output_dir)
        plot_ablation_winrate(ab_results, args.output_dir)
        plot_ablation_strategy_dist(ab_results, args.output_dir)

    # ── Optional: interaction trace ───────────────────────────────────────────
    if args.trace:
        from demo.interaction_trace import run_trace
        run_trace(persona=args.persona, train_episodes=args.episodes, seed=args.seed)


if __name__ == "__main__":
    main()
