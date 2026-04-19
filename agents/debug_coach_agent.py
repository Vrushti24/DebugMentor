"""
Debug Coach Agent: selects debugging strategies via Thompson Sampling or UCB1.

Arms    : 5 strategies  (trace_through, edge_case_test, rubber_duck,
                          hypothesis_test, direct_hint)
Context : (bug_type, frustration_level, time_bucket)
Reward  : 1.0 if the learner finds the bug within 2 follow-up attempts, else 0.0

bandit_type = "thompson"  →  Beta-posterior Thompson Sampling (default)
bandit_type = "ucb"       →  UCB1 contextual bandit (ablation)
"""

from __future__ import annotations

import logging
from config import DEBUG_STRATEGIES
from rl.thompson_sampling import ThompsonSamplingBandit
from rl.ucb import UCBBandit
from tools.hint_generator import HintGenerator
from tools.question_bank import Question

logger = logging.getLogger(__name__)


class DebugCoachAgent:
    """
    RL-powered debug coach.

    Usage (per debug session):
        arm, strategy = coach.select_strategy(bug_type, frustration, time_bucket)
        hint_text     = coach.apply_strategy(strategy, question, learner_state)
        coach.update(bug_type, frustration, time_bucket, arm, reward)
    """

    def __init__(
        self, random_policy: bool = False, bandit_type: str = "thompson"
    ) -> None:
        if bandit_type == "ucb":
            self.bandit = UCBBandit()
        else:
            self.bandit = ThompsonSamplingBandit()
        self.bandit_type = bandit_type
        self.hint_generator = HintGenerator()
        self.random_policy = random_policy

        # Session counters
        self.total_debug_sessions: int = 0
        self.successful_sessions: int = 0

    # ── Core API ───────────────────────────────────────────────────────────────

    def select_strategy(
        self, bug_type: int, frustration: int, time_bucket: int
    ) -> tuple[int, str]:
        """
        Choose a debugging strategy.

        Returns (arm_index, strategy_name).
        """
        if self.random_policy:
            import numpy as np
            arm = int(np.random.randint(len(DEBUG_STRATEGIES)))
            return arm, DEBUG_STRATEGIES[arm]
        return self.bandit.select_arm(bug_type, frustration, time_bucket)

    def apply_strategy(
        self, strategy: str, question: Question, learner_state: dict
    ) -> str:
        """
        Generate the coaching hint for the selected strategy.

        learner_state may contain keys: 'frustration', 'hints_used', 'topic'.
        """
        return self.hint_generator.generate_strategic_hint(
            strategy, question, learner_state
        )

    def update(
        self,
        bug_type: int,
        frustration: int,
        time_bucket: int,
        arm: int,
        found_bug: bool,
    ) -> None:
        """
        Update Thompson Sampling posterior after observing outcome.

        reward = 1.0 if learner found the bug within 2 attempts, else 0.0.
        """
        reward = 1.0 if found_bug else 0.0
        self.total_debug_sessions += 1
        if found_bug:
            self.successful_sessions += 1

        if not self.random_policy:
            self.bandit.update(bug_type, frustration, time_bucket, arm, reward)

        logger.debug(
            "DebugCoach: strategy=%s bug_type=%d frustration=%d reward=%.1f",
            DEBUG_STRATEGIES[arm], bug_type, frustration, reward,
        )

    # ── Diagnostics ────────────────────────────────────────────────────────────

    def success_rate(self) -> float:
        if self.total_debug_sessions == 0:
            return 0.0
        return self.successful_sessions / self.total_debug_sessions

    def strategy_stats(self) -> dict:
        return self.bandit.get_arm_stats()

    def arm_selection_counts(self):
        return self.bandit.arm_selection_counts()
