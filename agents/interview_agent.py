"""
Interview Agent: selects the next coding question using REINFORCE.

State  : [skill_arrays, skill_trees, skill_graphs, skill_dp, skill_strings,
          avg_difficulty_norm, session_norm]           (dim = 7)
Actions: topic × difficulty combinations               (15 actions, flat index)
Reward : shaped by solve outcome, hints used, and skill improvement.
"""

from __future__ import annotations

import logging
import numpy as np

from config import (
    TOPICS, DIFFICULTIES, DIFFICULTY_IDX, ACTION_DIM,
    REWARD_CONFIG, TRAINING_CONFIG,
)
from rl.reinforce import REINFORCEAgent
from tools.question_bank import Question, QuestionBank
from tools.hint_generator import HintGenerator

logger = logging.getLogger(__name__)


def _action_to_topic_diff(action_idx: int) -> tuple[str, str]:
    """Map flat action index → (topic, difficulty)."""
    n_diff = len(DIFFICULTIES)
    topic = TOPICS[action_idx // n_diff]
    difficulty = DIFFICULTIES[action_idx % n_diff]
    return topic, difficulty


def _topic_diff_to_action(topic: str, difficulty: str) -> int:
    return TOPICS.index(topic) * len(DIFFICULTIES) + DIFFICULTIES.index(difficulty)


class InterviewAgent:
    """
    RL-powered interview agent.

    Wraps REINFORCEAgent and exposes a high-level interface:
        select_question(state) → (Question, action_idx)
        compute_reward(...)    → float
        The orchestrator calls record_step_reward() after each question,
        then finalize_episode() at episode end.
    """

    def __init__(self, random_policy: bool = False) -> None:
        self.rl = REINFORCEAgent()
        self.question_bank = QuestionBank()
        self.hint_generator = HintGenerator()
        self.random_policy = random_policy  # used for baseline comparison
        self._last_action: int = 0

    # ── Core interaction ───────────────────────────────────────────────────────

    def select_question(
        self, state: np.ndarray
    ) -> tuple[Question | None, int]:
        """
        Given learner state, select (topic, difficulty) and return a question.

        Returns (question_or_None, action_idx).
        """
        if self.random_policy:
            action_idx = int(np.random.randint(ACTION_DIM))
        else:
            action_idx, _ = self.rl.select_action(state)
        self._last_action = action_idx

        topic, difficulty = _action_to_topic_diff(action_idx)
        question = self.question_bank.get_question(topic, difficulty)
        if question is None:
            logger.warning("No question for (%s, %s) — skipping", topic, difficulty)
        return question, action_idx

    def get_hint(self, question: Question) -> str:
        """Request the next Socratic hint for the current question."""
        return self.hint_generator.generate_hint(question)

    def compute_reward(
        self,
        solved: bool,
        hints_used: int,
        difficulty: str,
        skill_before: np.ndarray,
        skill_after: np.ndarray,
    ) -> float:
        """Shape reward from question outcome."""
        r = 0.0
        if solved:
            r += REWARD_CONFIG["solve_reward"]
            r += REWARD_CONFIG["difficulty_bonus"][difficulty]
        else:
            r += REWARD_CONFIG["timeout_penalty"]

        r += hints_used * REWARD_CONFIG["hint_penalty"]

        # Improvement bonus: mean skill increase
        improvement = float(np.mean(skill_after - skill_before))
        if improvement > 0:
            r += REWARD_CONFIG["improvement_bonus"] * improvement / 0.1  # scale by 10%

        return r

    def record_step_reward(self, reward: float) -> None:
        """Pass reward to REINFORCE buffer for the current timestep."""
        if not self.random_policy:
            self.rl.store_reward(reward)

    def finalize_episode(self) -> float:
        """Trigger REINFORCE gradient update; returns loss scalar."""
        if self.random_policy:
            return 0.0
        return self.rl.update_policy()

    # ── Utilities ──────────────────────────────────────────────────────────────

    def last_topic_difficulty(self) -> tuple[str, str]:
        return _action_to_topic_diff(self._last_action)

    def save(self, path: str) -> None:
        self.rl.save(path)

    def load(self, path: str) -> None:
        self.rl.load(path)
