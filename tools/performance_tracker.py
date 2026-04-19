"""
Built-in tool: tracks learner performance across questions and episodes.

Skill estimation uses Laplace-smoothed success rate so the prior starts
at 0.5 and converges toward the true rate as evidence accumulates.
"""

from __future__ import annotations

import numpy as np
from config import TOPICS, DIFFICULTIES


class PerformanceTracker:
    """
    Maintains cumulative statistics for a learner.

    Usage:
        tracker = PerformanceTracker()
        tracker.record_attempt("arrays", "easy", solved=True, hints_used=1)
        skill_vec = tracker.get_skill_vector()  # np.ndarray, shape (5,)
    """

    def __init__(self) -> None:
        self.topic_attempts: dict[str, int] = {t: 0 for t in TOPICS}
        self.topic_successes: dict[str, int] = {t: 0 for t in TOPICS}
        self.topic_hints: dict[str, int] = {t: 0 for t in TOPICS}
        self.difficulty_attempts: dict[str, int] = {d: 0 for d in DIFFICULTIES}
        self.difficulty_successes: dict[str, int] = {d: 0 for d in DIFFICULTIES}

        # Per-episode reward history (appended by the orchestrator)
        self.episode_rewards: list[float] = []
        # Per-question hint counts within the current episode
        self.session_hints: list[int] = []
        # Running skill snapshots (one per episode end)
        self.skill_history: list[np.ndarray] = []

    # ── Recording ──────────────────────────────────────────────────────────────

    def record_attempt(
        self, topic: str, difficulty: str, solved: bool, hints_used: int
    ) -> None:
        self.topic_attempts[topic] += 1
        self.difficulty_attempts[difficulty] += 1
        if solved:
            self.topic_successes[topic] += 1
            self.difficulty_successes[difficulty] += 1
        self.topic_hints[topic] += hints_used
        self.session_hints.append(hints_used)

    def record_episode_reward(self, reward: float) -> None:
        self.episode_rewards.append(reward)
        self.skill_history.append(self.get_skill_vector().copy())

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def get_skill_vector(self) -> np.ndarray:
        """
        Laplace-smoothed success rate per topic.
        Starts at 0.5; moves toward true rate as data accumulates.
        """
        skills = []
        for t in TOPICS:
            a = self.topic_attempts[t]
            s = self.topic_successes[t]
            skills.append((s + 1) / (a + 2))
        return np.array(skills, dtype=np.float32)

    def get_topic_skill(self, topic: str) -> float:
        a = self.topic_attempts[topic]
        s = self.topic_successes[topic]
        return (s + 1) / (a + 2)

    def avg_hints_per_question(self) -> float:
        if not self.session_hints:
            return 0.0
        return float(np.mean(self.session_hints))

    def overall_success_rate(self) -> float:
        total = sum(self.topic_attempts.values())
        correct = sum(self.topic_successes.values())
        return (correct + 1) / (total + 2)

    def summary(self) -> dict:
        return {
            "skill_vector": self.get_skill_vector().tolist(),
            "overall_success_rate": self.overall_success_rate(),
            "avg_hints_per_question": self.avg_hints_per_question(),
            "total_attempts": sum(self.topic_attempts.values()),
            "per_topic": {
                t: {
                    "attempts": self.topic_attempts[t],
                    "successes": self.topic_successes[t],
                    "skill": self.get_topic_skill(t),
                }
                for t in TOPICS
            },
        }

    # ── Utilities ──────────────────────────────────────────────────────────────

    def weakest_topic(self) -> str:
        """Return the topic with the lowest estimated skill."""
        return min(TOPICS, key=lambda t: self.get_topic_skill(t))

    def strongest_topic(self) -> str:
        return max(TOPICS, key=lambda t: self.get_topic_skill(t))

    def reset_session_hints(self) -> None:
        """Clear within-episode hint counter (call at episode start)."""
        self.session_hints.clear()
