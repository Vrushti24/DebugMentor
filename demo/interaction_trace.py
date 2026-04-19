"""
Interaction trace: side-by-side walkthrough of an untrained vs trained agent.

Prints a human-readable step-by-step session showing:
  - Which (topic, difficulty) each agent selects and WHY (probability mass)
  - Whether the learner solves it and how many hints were needed
  - When debug mode fires and which strategy the coach selects
  - Final before/after comparison

Usage
-----
    python -m demo.interaction_trace
    python -m demo.interaction_trace --persona beginner --train-episodes 300
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from tqdm import tqdm

from config import TOPICS, DIFFICULTIES, TRAINING_CONFIG
from agents.orchestrator import Orchestrator
from agents.interview_agent import _action_to_topic_diff
from simulation.learner_simulator import LearnerSimulator
from evaluation.metrics import MetricsTracker

_W = 65  # terminal width

# ── ANSI helpers ───────────────────────────────────────────────────────────────
_GREEN  = "\033[32m"
_RED    = "\033[31m"
_YELLOW = "\033[33m"
_CYAN   = "\033[36m"
_BOLD   = "\033[1m"
_DIM    = "\033[2m"
_RESET  = "\033[0m"

def _bold(s):  return f"{_BOLD}{s}{_RESET}"
def _green(s): return f"{_GREEN}{s}{_RESET}"
def _red(s):   return f"{_RED}{s}{_RESET}"
def _cyan(s):  return f"{_CYAN}{s}{_RESET}"
def _dim(s):   return f"{_DIM}{s}{_RESET}"
def _yellow(s): return f"{_YELLOW}{s}{_RESET}"


# ── Verbose episode runner ─────────────────────────────────────────────────────

def _trace_episode(
    orchestrator: Orchestrator,
    learner: LearnerSimulator,
    episode_num: int,
    label: str,
    max_questions: int = 6,
) -> dict:
    """Run one episode with step-by-step printing. Returns summary metrics."""

    orchestrator.tracker.reset_session_hints()

    total_reward = 0.0
    total_hints = 0
    solved_count = 0
    debug_sessions = 0
    questions_asked = 0

    for q_step in range(max_questions):
        state = orchestrator._build_state(episode_num)

        # ── Action probabilities (for annotation) ─────────────────────────────
        probs = orchestrator.interview_agent.rl.get_action_probs(state)
        top3_idx = np.argsort(probs)[-3:][::-1]

        question, action_idx = orchestrator.interview_agent.select_question(state)
        if question is None:
            continue
        questions_asked += 1
        topic, difficulty = orchestrator.interview_agent.last_topic_difficulty()

        # Annotate: is this the top-probability action?
        is_top = (action_idx == top3_idx[0])
        action_prob = probs[action_idx]
        annotation = _green(" ← top choice") if is_top else _dim(f" ← p={action_prob:.2f}")

        print(f"\n  {_bold(f'[Q{q_step+1}]')} Selected: "
              f"{_cyan(topic.upper())} / {difficulty.upper()}{annotation}")
        print(f"         Question: \"{question.title}\"")

        # Show top-3 probabilities
        top3_str = "  ".join(
            f"{_action_to_topic_diff(i)[0][:3]}/{_action_to_topic_diff(i)[1][:1].upper()}:"
            f"{probs[i]:.2f}"
            for i in top3_idx
        )
        print(_dim(f"         Policy top-3: [ {top3_str} ]"))

        # ── Learner simulation ─────────────────────────────────────────────────
        skill_before = orchestrator.tracker.get_skill_vector().copy()
        solved, hints_needed, time_bucket = learner.attempt_question(topic, difficulty)

        total_hints += hints_needed
        if solved:
            solved_count += 1

        outcome_str = _green("✓ SOLVED") if solved else _red("✗ FAILED")
        print(f"         Learner: {outcome_str}  "
              f"(hints needed: {hints_needed})")

        # ── Debug mode ─────────────────────────────────────────────────────────
        debug_reward = 0.0
        if not solved and hints_needed >= TRAINING_CONFIG["hint_threshold"]:
            debug_sessions += 1
            bug_type = learner.sample_bug_type()
            frustration = learner.get_frustration(hints_needed)
            found_bug = False

            print(f"\n         {_yellow('⚡ DEBUG MODE')} "
                  f"(frustration={['low','medium','high'][frustration]})")

            for attempt in range(TRAINING_CONFIG["max_debug_attempts"]):
                arm, strategy = orchestrator.debug_coach.select_strategy(
                    bug_type, frustration, time_bucket
                )
                learner_state = {"frustration": frustration,
                                 "hints_used": hints_needed + attempt,
                                 "topic": question.topic}
                hint = orchestrator.debug_coach.apply_strategy(
                    strategy, question, learner_state
                )
                print(f"         Strategy: {_cyan(strategy)}")
                print(_dim(f"           Coach: \"{hint[:75]}...\"") if len(hint) > 75
                      else _dim(f"           Coach: \"{hint}\""))

                found_bug, frustration = learner.respond_to_debug_strategy(
                    strategy, attempt, frustration
                )
                orchestrator.debug_coach.update(
                    bug_type, frustration, time_bucket, arm, found_bug
                )
                if found_bug:
                    print(f"           Learner: {_green('found the bug!')}  "
                          f"(attempt {attempt+1})")
                    debug_reward = 0.5
                    break
                else:
                    print(f"           Learner: {_red('still stuck')}  "
                          f"(attempt {attempt+1})")

        # ── Reward ─────────────────────────────────────────────────────────────
        orchestrator.tracker.record_attempt(topic, difficulty, solved, hints_needed)
        skill_after = orchestrator.tracker.get_skill_vector().copy()
        step_reward = orchestrator.interview_agent.compute_reward(
            solved, hints_needed, difficulty, skill_before, skill_after
        )
        step_reward += debug_reward
        total_reward += step_reward
        orchestrator.interview_agent.record_step_reward(step_reward)
        print(f"         Step reward: {step_reward:+.2f}")

    orchestrator.interview_agent.finalize_episode()
    orchestrator._profile["skill_vector"] = orchestrator.tracker.get_skill_vector()
    orchestrator._profile["episode_count"] += 1
    orchestrator.tracker.record_episode_reward(total_reward)

    return {
        "reward": total_reward,
        "solved": solved_count,
        "questions": questions_asked,
        "hints": total_hints,
        "debug_sessions": debug_sessions,
        "hint_rate": total_hints / max(questions_asked, 1),
    }


# ── Main demo ──────────────────────────────────────────────────────────────────

def run_trace(
    persona: str = "intermediate",
    train_episodes: int = 500,
    seed: int = 42,
    max_q: int = 6,
) -> None:
    print("\n" + "═" * _W)
    print(_bold("  DebugMentor — Live Interaction Trace"))
    print("  Comparing: Untrained Agent (episode 1) vs Trained Agent (post-training)")
    print("═" * _W)
    print(f"\n  Learner persona : {_cyan(persona)}")
    print(f"  Seed            : {seed}")

    learner = LearnerSimulator(persona=persona, seed=seed)
    print(f"\n  True hidden skills (unknown to agents):")
    skills = learner.get_skill_vector()
    for t, s in zip(TOPICS, skills):
        bar = "█" * int(s * 20)
        print(f"    {t:<10} {s:.3f}  {bar}")

    # ── UNTRAINED SESSION ──────────────────────────────────────────────────────
    print("\n" + "━" * _W)
    print(_bold("  UNTRAINED AGENT  (random policy — episode 1)"))
    print("━" * _W)

    untrained_orch = Orchestrator(random_policy=True)
    untrained_learner = LearnerSimulator(persona=persona, seed=seed)
    untrained_stats = _trace_episode(
        untrained_orch, untrained_learner, 0, "untrained", max_questions=max_q
    )

    # ── TRAIN IN BACKGROUND ────────────────────────────────────────────────────
    print(f"\n\n{'─'*_W}")
    print(f"  Training for {train_episodes} episodes (silent)...")
    trained_orch = Orchestrator(random_policy=False)
    trained_learner_train = LearnerSimulator(persona=persona, seed=seed + 1000)
    for ep in tqdm(range(train_episodes), desc="  Training", ncols=60):
        trained_orch.run_episode(trained_learner_train, ep)
    print(f"  Training complete.")
    print(f"{'─'*_W}\n")

    # ── TRAINED SESSION ────────────────────────────────────────────────────────
    print("━" * _W)
    print(_bold(f"  TRAINED AGENT  (after {train_episodes} episodes)"))
    print("━" * _W)

    # Fresh tracker for the demo episode (don't carry training state)
    from tools.performance_tracker import PerformanceTracker
    trained_orch.tracker = PerformanceTracker()
    trained_learner_eval = LearnerSimulator(persona=persona, seed=seed)
    trained_stats = _trace_episode(
        trained_orch, trained_learner_eval, train_episodes, "trained", max_questions=max_q
    )

    # ── SUMMARY ────────────────────────────────────────────────────────────────
    print("\n" + "═" * _W)
    print(_bold("  BEFORE / AFTER SUMMARY"))
    print(_dim("  Note: single-episode results are noisy. "
               "See evaluation/plots/ for 500-episode averages."))
    print(_dim("  Key signal: trained agent selects HARDER questions "
               "(higher difficulty bonus = more ambitious curriculum)."))
    print("═" * _W)

    metrics = [
        ("Episode Reward", untrained_stats["reward"], trained_stats["reward"], True),
        ("Solved / Questions",
         f"{untrained_stats['solved']}/{untrained_stats['questions']}",
         f"{trained_stats['solved']}/{trained_stats['questions']}", True),
        ("Hints per Question",
         untrained_stats["hint_rate"], trained_stats["hint_rate"], False),
        ("Debug Sessions",
         untrained_stats["debug_sessions"], trained_stats["debug_sessions"], False),
    ]

    print(f"\n  {'Metric':<25} {'Untrained':>12} {'Trained':>12} {'Change':>10}")
    print("  " + "─" * 63)
    for row in metrics:
        name, before, after, higher_better = row
        if isinstance(before, float):
            delta = after - before
            pct = (delta / abs(before) * 100) if before != 0 else 0
            sign = "+" if delta >= 0 else ""
            good = (delta > 0) == higher_better
            delta_str = _green(f"{sign}{pct:.1f}%") if good else _red(f"{sign}{pct:.1f}%")
            print(f"  {name:<25} {before:>12.2f} {after:>12.2f} {delta_str:>18}")
        else:
            print(f"  {name:<25} {str(before):>12} {str(after):>12}")
    print()


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="DebugMentor Interaction Trace")
    p.add_argument("--persona", default="intermediate",
                   choices=["beginner", "intermediate", "advanced"])
    p.add_argument("--train-episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--questions", type=int, default=6,
                   help="Max questions per traced episode")
    args = p.parse_args()

    run_trace(
        persona=args.persona,
        train_episodes=args.train_episodes,
        seed=args.seed,
        max_q=args.questions,
    )


if __name__ == "__main__":
    main()
