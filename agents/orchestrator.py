"""
Orchestrator: master controller that manages a full coaching session.

Responsibilities
----------------
* Decide when to run interview mode vs debug mode.
* Maintain the learner profile (skill vector, attempt history) across episodes.
* Route errors with graceful fallbacks.
* Log all decisions with reasoning.
"""

from __future__ import annotations

import json
import logging
import os
import traceback
from copy import deepcopy

import numpy as np

from config import TOPICS, DIFFICULTIES, TRAINING_CONFIG, STATE_DIM
from agents.interview_agent import InterviewAgent
from agents.debug_coach_agent import DebugCoachAgent
from tools.performance_tracker import PerformanceTracker
from simulation.learner_simulator import LearnerSimulator

logger = logging.getLogger(__name__)

_MAX_Q = TRAINING_CONFIG["max_questions_per_episode"]
_MAX_DEBUG = TRAINING_CONFIG["max_debug_attempts"]
_HINT_THRESH = TRAINING_CONFIG["hint_threshold"]


class Orchestrator:
    """
    Master controller agent.

    Parameters
    ----------
    random_policy : bool
        If True, both sub-agents use random action selection.
    log_dir : str | None
        Directory for persistent JSONL episode logs. None disables disk logging.
    """

    def __init__(
        self, random_policy: bool = False, log_dir: str | None = "logs"
    ) -> None:
        self.interview_agent = InterviewAgent(random_policy=random_policy)
        self.debug_coach = DebugCoachAgent(random_policy=random_policy)
        self.tracker = PerformanceTracker()
        self.random_policy = random_policy
        self.log_dir = log_dir

        # Persistent learner profile (updated at end of each episode)
        self._profile: dict = {
            "skill_vector": np.full(len(TOPICS), 0.5, dtype=np.float32),
            "episode_count": 0,
        }

        # In-memory decision log for post-hoc inspection
        self.decision_log: list[dict] = []

        # Set up disk logging
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            tag = "random" if random_policy else "trained"
            self._episode_log_path = os.path.join(log_dir, f"episodes_{tag}.jsonl")
            self._decision_log_path = os.path.join(log_dir, f"decisions_{tag}.jsonl")

    # ── Episode entry point ────────────────────────────────────────────────────

    def run_episode(
        self, learner: LearnerSimulator, episode_num: int
    ) -> dict:
        """
        Run one complete coaching episode.

        Returns a metrics dict consumed by MetricsTracker.
        """
        self.tracker.reset_session_hints()

        episode_reward = 0.0
        total_hints = 0
        questions_asked = 0
        debug_sessions = 0
        skill_start = self.tracker.get_skill_vector().copy()

        for q_step in range(_MAX_Q):
            # ── Build state ────────────────────────────────────────────────────
            state = self._build_state(episode_num)

            # ── Interview mode: select and attempt a question ──────────────────
            try:
                question, action_idx = self.interview_agent.select_question(state)
                if question is None:
                    logger.warning("Episode %d step %d: no question returned, skipping",
                                   episode_num, q_step)
                    continue
            except Exception:
                logger.error("InterviewAgent failed:\n%s", traceback.format_exc())
                # Fallback: pick random action
                action_idx = int(np.random.randint(15))
                from agents.interview_agent import _action_to_topic_diff
                from tools.question_bank import QuestionBank
                _fb_topic, _fb_diff = _action_to_topic_diff(action_idx)
                question = QuestionBank().get_question(_fb_topic, _fb_diff)
                if question is None:
                    continue

            topic, difficulty = self.interview_agent.last_topic_difficulty()
            self._log("interview", episode=episode_num, step=q_step,
                      topic=topic, difficulty=difficulty, qid=question.qid)

            # ── Simulate learner attempt ───────────────────────────────────────
            skill_before = self.tracker.get_skill_vector().copy()
            solved, hints_needed, time_bucket = learner.attempt_question(topic, difficulty)
            questions_asked += 1
            total_hints += hints_needed

            # ── Debug mode: triggered when learner struggles ───────────────────
            debug_reward = 0.0
            if not solved and hints_needed >= _HINT_THRESH:
                debug_reward, debug_sessions = self._run_debug_session(
                    learner, question, hints_needed, time_bucket,
                    episode_num, debug_sessions
                )

            # ── Record outcome ─────────────────────────────────────────────────
            self.tracker.record_attempt(topic, difficulty, solved, hints_needed)
            skill_after = self.tracker.get_skill_vector().copy()

            # ── Compute and record reward for REINFORCE ────────────────────────
            step_reward = self.interview_agent.compute_reward(
                solved, hints_needed, difficulty, skill_before, skill_after
            )
            step_reward += debug_reward
            episode_reward += step_reward
            self.interview_agent.record_step_reward(step_reward)

            self._log("outcome", episode=episode_num, step=q_step,
                      solved=solved, hints=hints_needed, reward=round(step_reward, 3))

        # ── End-of-episode policy update ──────────────────────────────────────
        policy_loss = self.interview_agent.finalize_episode()

        # Update persistent profile
        self._profile["skill_vector"] = self.tracker.get_skill_vector().copy()
        self._profile["episode_count"] += 1
        self.tracker.record_episode_reward(episode_reward)

        result = {
            "episode": episode_num,
            "reward": episode_reward,
            "questions": questions_asked,
            "hints": total_hints,
            "debug_sessions": debug_sessions,
            "skill_vector": self.tracker.get_skill_vector().tolist(),
            "policy_loss": policy_loss,
            "hint_rate": total_hints / max(questions_asked, 1),
        }

        # ── Persist episode summary to disk ───────────────────────────────────
        if self.log_dir:
            with open(self._episode_log_path, "a") as f:
                f.write(json.dumps(result) + "\n")

        return result

    # ── Debug sub-session ──────────────────────────────────────────────────────

    def _run_debug_session(
        self,
        learner: LearnerSimulator,
        question,
        hints_consumed: int,
        time_bucket: int,
        episode_num: int,
        debug_sessions: int,
    ) -> tuple[float, int]:
        """
        Run up to _MAX_DEBUG debug coaching rounds.
        Returns (cumulative_debug_reward, updated_debug_session_count).
        """
        debug_sessions += 1
        bug_type = learner.sample_bug_type()
        frustration = learner.get_frustration(hints_consumed)
        found_bug = False
        debug_reward = 0.0

        for attempt in range(_MAX_DEBUG):
            try:
                arm, strategy = self.debug_coach.select_strategy(
                    bug_type, frustration, time_bucket
                )
            except Exception:
                logger.error("DebugCoach failed:\n%s", traceback.format_exc())
                arm, strategy = 0, "trace_through"

            learner_state = {
                "frustration": frustration,
                "hints_used": hints_consumed + attempt,
                "topic": question.topic,
            }
            hint_text = self.debug_coach.apply_strategy(strategy, question, learner_state)

            self._log("debug", episode=episode_num, attempt=attempt,
                      strategy=strategy, bug_type=bug_type, frustration=frustration)

            found_bug, frustration = learner.respond_to_debug_strategy(
                strategy, attempt, frustration
            )

            # Reward: +0.5 for finding the bug; update Thompson Sampling
            if found_bug:
                debug_reward += 0.5
                self.debug_coach.update(bug_type, frustration, time_bucket, arm, True)
                break
            else:
                self.debug_coach.update(bug_type, frustration, time_bucket, arm, False)

        return debug_reward, debug_sessions

    # ── State construction ─────────────────────────────────────────────────────

    def _build_state(self, episode_num: int) -> np.ndarray:
        """
        Concatenate skill vector + normalised difficulty + normalised episode.

        difficulty_norm: mean difficulty of solved questions (0–1 scale).
        episode_norm   : episode / n_episodes, saturates at 1.
        """
        skill_vec = self.tracker.get_skill_vector()  # (5,)

        # Proxy for average difficulty attempted: skill-weighted
        avg_diff = float(np.mean([
            self.tracker.difficulty_attempts.get(d, 0) * i
            for i, d in enumerate(DIFFICULTIES)
        ])) / max(sum(self.tracker.difficulty_attempts.values()), 1)
        avg_diff_norm = avg_diff / (len(DIFFICULTIES) - 1)

        max_ep = TRAINING_CONFIG["n_episodes"]
        episode_norm = min(episode_num / max_ep, 1.0)

        state = np.concatenate([
            skill_vec,
            [avg_diff_norm, episode_norm]
        ]).astype(np.float32)
        assert state.shape == (STATE_DIM,), f"State dim mismatch: {state.shape}"
        return state

    # ── Decision logging ───────────────────────────────────────────────────────

    def _log(self, mode: str, **kwargs) -> None:
        entry = {"mode": mode, **kwargs}
        self.decision_log.append(entry)
        logger.debug("[Orchestrator] %s", entry)

    # ── Persistence ────────────────────────────────────────────────────────────

    def save_agents(self, base_path: str) -> None:
        self.interview_agent.save(f"{base_path}_interview.pt")

    def load_agents(self, base_path: str) -> None:
        self.interview_agent.load(f"{base_path}_interview.pt")

    def flush_decision_log(self) -> None:
        """Write the full in-memory decision log to disk (call after training)."""
        if not self.log_dir or not self.decision_log:
            return
        with open(self._decision_log_path, "w") as f:
            for entry in self.decision_log:
                f.write(json.dumps(entry) + "\n")
        logger.info("Flushed %d decisions to %s",
                    len(self.decision_log), self._decision_log_path)
