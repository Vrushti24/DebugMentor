"""
Learner simulator: models three learner personas for training DebugMentor.

Personas
--------
beginner     — weak across all topics, high hint demand, low solve probability on medium/hard
intermediate — moderate competence, uses hints on hard problems
advanced     — strong across topics, rarely needs hints

The simulator is deterministic given a seed, making training reproducible.
"""

from __future__ import annotations

import numpy as np
from config import TOPICS, DIFFICULTIES, DIFFICULTY_IDX, BUG_TYPES, PERSONAS


# ── Per-persona base skill levels (topic order = config.TOPICS) ───────────────
_BASE_SKILLS: dict[str, np.ndarray] = {
    "beginner":     np.array([0.20, 0.18, 0.15, 0.18, 0.22], dtype=np.float32),
    "intermediate": np.array([0.55, 0.50, 0.45, 0.52, 0.58], dtype=np.float32),
    "advanced":     np.array([0.85, 0.80, 0.75, 0.82, 0.88], dtype=np.float32),
}

# Difficulty multiplier applied to skill to get solve probability
_DIFF_MULT: dict[str, float] = {"easy": 1.40, "medium": 1.00, "hard": 0.55}

# Max hints a persona will accept before giving up (avg, Poisson)
_HINT_LAMBDA: dict[str, dict[str, float]] = {
    "beginner":     {"easy": 1.5, "medium": 2.5, "hard": 3.5},
    "intermediate": {"easy": 0.5, "medium": 1.2, "hard": 2.2},
    "advanced":     {"easy": 0.1, "medium": 0.4, "hard": 0.9},
}

# Strategy effectiveness: P(bug found on this attempt | strategy) per persona
_STRATEGY_EFFECTIVENESS: dict[str, dict[str, float]] = {
    "beginner": {
        "trace_through":   0.40,
        "edge_case_test":  0.25,
        "rubber_duck":     0.20,
        "hypothesis_test": 0.30,
        "direct_hint":     0.70,
    },
    "intermediate": {
        "trace_through":   0.55,
        "edge_case_test":  0.60,
        "rubber_duck":     0.45,
        "hypothesis_test": 0.65,
        "direct_hint":     0.75,
    },
    "advanced": {
        "trace_through":   0.70,
        "edge_case_test":  0.80,
        "rubber_duck":     0.75,
        "hypothesis_test": 0.85,
        "direct_hint":     0.60,
    },
}


class LearnerSimulator:
    """
    Simulates a learner with one of three fixed personas.

    Methods
    -------
    attempt_question(topic, difficulty)
        Returns (solved: bool, hints_needed: int, time_bucket: int).

    respond_to_debug_strategy(strategy, attempt_num)
        Returns (found_bug: bool, new_frustration: int).

    get_frustration(hints_so_far)
        Returns 0/1/2 based on how many hints the learner has consumed.
    """

    def __init__(self, persona: str = "intermediate", seed: int | None = None) -> None:
        assert persona in PERSONAS, f"Unknown persona '{persona}'"
        self.persona = persona
        self.rng = np.random.default_rng(seed)

        # True hidden skill (fixed for this simulator, unknown to the agents)
        self._true_skill = _BASE_SKILLS[persona].copy()
        # Add small per-instance noise so repeated runs differ slightly
        noise = self.rng.normal(0, 0.03, size=len(TOPICS))
        self._true_skill = np.clip(self._true_skill + noise, 0.05, 0.98).astype(np.float32)

        # Tracks skill growth over the session (small learning effect)
        self._attempt_count: dict[str, int] = {t: 0 for t in TOPICS}

    # ── Question interaction ───────────────────────────────────────────────────

    def attempt_question(
        self, topic: str, difficulty: str
    ) -> tuple[bool, int, int]:
        """
        Simulate a learner attempting a question.

        Returns
        -------
        solved      : did the learner solve it (possibly after hints)?
        hints_needed: how many hints were required (0 if solved immediately)
        time_bucket : 0=<2min, 1=2–5min, 2=>5min
        """
        topic_idx = TOPICS.index(topic)
        skill = self._true_skill[topic_idx]
        diff_mult = _DIFF_MULT[difficulty]

        # Probability of solving without any hints
        p_solve_cold = float(np.clip(skill * diff_mult, 0.03, 0.97))
        solved_cold = self.rng.random() < p_solve_cold

        if solved_cold:
            hints_needed = 0
            time_bucket = self._sample_time_bucket(difficulty, solved_fast=True)
        else:
            # Number of hints before either solving or giving up
            lam = _HINT_LAMBDA[self.persona][difficulty]
            hints_needed = int(self.rng.poisson(lam)) + 1
            hints_needed = max(1, min(hints_needed, 4))

            # Each hint improves the marginal solve probability
            p_solve_with_hints = float(np.clip(p_solve_cold + hints_needed * 0.12, 0.0, 0.97))
            solved_with_hints = self.rng.random() < p_solve_with_hints
            solved_cold = solved_with_hints  # rename for return
            time_bucket = self._sample_time_bucket(difficulty, solved_fast=False)

        # Slight skill growth on every attempt (learning effect)
        self._attempt_count[topic] += 1
        if solved_cold:
            growth = 0.005 * (1.0 - self._true_skill[topic_idx])
            self._true_skill[topic_idx] = min(0.98, self._true_skill[topic_idx] + growth)

        return solved_cold, hints_needed, time_bucket

    # ── Debug interaction ──────────────────────────────────────────────────────

    def respond_to_debug_strategy(
        self, strategy: str, attempt_num: int, frustration: int
    ) -> tuple[bool, int]:
        """
        Simulate learner's response to a debugging strategy.

        Returns
        -------
        found_bug    : did the learner find the bug?
        new_frustration: updated frustration level (0–2)
        """
        p_find = _STRATEGY_EFFECTIVENESS[self.persona].get(strategy, 0.4)
        # Frustration slightly degrades performance
        p_find = max(0.05, p_find - frustration * 0.08)
        found = self.rng.random() < p_find

        # Frustration increases with each failed attempt
        new_frust = min(2, frustration + (0 if found else 1))
        return found, new_frust

    # ── Context helpers ────────────────────────────────────────────────────────

    def get_frustration(self, hints_consumed: int) -> int:
        """Map hint count to discrete frustration level (0/1/2)."""
        if hints_consumed <= 1:
            return 0
        elif hints_consumed <= 2:
            return 1
        return 2

    def sample_bug_type(self) -> int:
        """Sample a bug type index; advanced learners make subtler bugs."""
        weights = {
            "beginner":     [0.30, 0.30, 0.20, 0.15, 0.05],
            "intermediate": [0.20, 0.25, 0.15, 0.20, 0.20],
            "advanced":     [0.15, 0.15, 0.10, 0.20, 0.40],
        }[self.persona]
        return int(self.rng.choice(len(BUG_TYPES), p=weights))

    def get_skill_vector(self) -> np.ndarray:
        """Return the simulator's current true skill vector (agents cannot see this)."""
        return self._true_skill.copy()

    # ── Internal ───────────────────────────────────────────────────────────────

    def _sample_time_bucket(self, difficulty: str, solved_fast: bool) -> int:
        diff_idx = DIFFICULTY_IDX[difficulty]
        if solved_fast:
            probs = [0.70 - diff_idx * 0.15, 0.25 + diff_idx * 0.10, 0.05 + diff_idx * 0.05]
        else:
            probs = [0.10, 0.35, 0.55]
        probs_arr = np.array(probs)
        probs_arr /= probs_arr.sum()
        return int(self.rng.choice(3, p=probs_arr))
