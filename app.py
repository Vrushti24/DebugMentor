"""
Flask web UI for DebugMentor.

Usage
-----
    python app.py
    # then open http://localhost:5000
"""

from __future__ import annotations

import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template, request, jsonify, redirect, url_for

from config import TOPICS, TRAINING_CONFIG
from agents.orchestrator import Orchestrator
from tools.hint_generator import HintGenerator
from simulation.learner_simulator import LearnerSimulator
import numpy as np

app = Flask(__name__)
app.secret_key = os.urandom(24)

_sessions: dict[str, "InteractiveSession"] = {}
_MAX_Q = TRAINING_CONFIG["max_questions_per_episode"]
_HINT_THRESH = TRAINING_CONFIG["hint_threshold"]
_HINT_GEN = HintGenerator()


class InteractiveSession:
    """Wraps Orchestrator for step-by-step real-user interaction."""

    def __init__(self, persona: str, seed: int = 42) -> None:
        self.orch = Orchestrator(random_policy=False, log_dir=None)
        self.learner = LearnerSimulator(persona=persona, seed=seed)
        self.persona = persona

        # Episode-level counters
        self.episode_num: int = 0
        self.q_step: int = 0
        self.episode_reward: float = 0.0
        self.episode_hints: int = 0
        self.episode_questions: int = 0

        # History for display
        self.reward_history: list[float] = []
        self.question_history: list[dict] = []

        # Per-question state
        self.current_question = None
        self.current_topic: str = ""
        self.current_difficulty: str = ""
        self.hints_given: int = 0
        self.skill_before: np.ndarray | None = None
        self.hint_texts: list[str] = []

        # Debug-coaching state
        self.in_debug: bool = False
        self.debug_attempts: int = 0
        self.debug_arm: int = 0
        self.debug_strategy: str = ""
        self.bug_type: int = 0
        self.frustration: float = 0.0

        self._start_episode()

    # ── Episode management ─────────────────────────────────────────────────────

    def _start_episode(self) -> None:
        self.orch.tracker.reset_session_hints()
        self.q_step = 0
        self.episode_reward = 0.0
        self.episode_hints = 0
        self.episode_questions = 0
        self._load_question()

    def _end_episode(self) -> None:
        self.orch.interview_agent.finalize_episode()
        self.orch.tracker.record_episode_reward(self.episode_reward)
        self.reward_history.append(round(self.episode_reward, 2))
        self.episode_num += 1
        self._start_episode()

    def _load_question(self) -> None:
        state = self.orch._build_state(self.episode_num)
        question, _ = self.orch.interview_agent.select_question(state)
        self.current_question = question
        self.current_topic, self.current_difficulty = \
            self.orch.interview_agent.last_topic_difficulty()
        self.hints_given = 0
        self.hint_texts = []
        self.skill_before = self.orch.tracker.get_skill_vector().copy()
        self.in_debug = False
        self.debug_attempts = 0
        self.debug_strategy = ""

    # ── User actions ───────────────────────────────────────────────────────────

    def request_hint(self, user_code: str = "") -> dict:
        if self.in_debug:
            return self._debug_hint(user_code)

        self.hints_given += 1
        hint_text = _HINT_GEN.generate_hint(self.current_question, user_code)
        self.hint_texts.append(hint_text)

        entered_debug = False
        if self.hints_given >= _HINT_THRESH:
            self.in_debug = True
            self.debug_attempts = 0
            self.bug_type = self.learner.sample_bug_type()
            self.frustration = self.learner.get_frustration(self.hints_given)
            entered_debug = True

        return {
            "hint": hint_text,
            "hints_given": self.hints_given,
            "in_debug": self.in_debug,
            "entered_debug": entered_debug,
        }

    def _debug_hint(self, user_code: str = "") -> dict:
        time_bucket = min(self.debug_attempts, 2)
        arm, strategy = self.orch.debug_coach.select_strategy(
            self.bug_type, self.frustration, time_bucket
        )
        self.debug_arm = arm
        self.debug_strategy = strategy
        learner_state = {
            "frustration": self.frustration,
            "hints_used": self.hints_given + self.debug_attempts,
            "topic": self.current_question.topic,
        }
        hint_text = _HINT_GEN.generate_strategic_hint(
            strategy, self.current_question, learner_state, user_code
        )
        self.hint_texts.append(f"[Debug — {strategy}] {hint_text}")
        self.debug_attempts += 1
        return {
            "hint": hint_text,
            "hints_given": self.hints_given,
            "in_debug": True,
            "strategy": strategy,
            "entered_debug": False,
        }

    def submit_answer(self, solved: bool) -> dict:
        self.orch.tracker.record_attempt(
            self.current_topic, self.current_difficulty, solved, self.hints_given
        )
        skill_after = self.orch.tracker.get_skill_vector().copy()

        if self.in_debug and self.debug_strategy:
            self.orch.debug_coach.update(
                self.bug_type, self.frustration,
                min(self.debug_attempts, 2), self.debug_arm, solved
            )

        step_reward = self.orch.interview_agent.compute_reward(
            solved, self.hints_given, self.current_difficulty, self.skill_before, skill_after
        )
        if self.in_debug and solved:
            step_reward += 0.5

        self.episode_reward += step_reward
        self.episode_hints += self.hints_given
        self.episode_questions += 1
        self.q_step += 1
        self.orch.interview_agent.record_step_reward(step_reward)

        self.question_history.append({
            "topic": self.current_topic,
            "difficulty": self.current_difficulty,
            "solved": solved,
            "hints": self.hints_given,
            "reward": round(step_reward, 2),
        })

        episode_done = self.q_step >= _MAX_Q
        if episode_done:
            self._end_episode()
        else:
            self._load_question()

        return {
            "step_reward": round(step_reward, 2),
            "episode_done": episode_done,
            "skill_vector": self.orch.tracker.get_skill_vector().tolist(),
        }

    # ── State snapshot ─────────────────────────────────────────────────────────

    def state(self) -> dict:
        q = self.current_question
        return {
            "persona": self.persona,
            "episode": self.episode_num,
            "q_step": self.q_step,
            "max_q": _MAX_Q,
            "episode_reward": round(self.episode_reward, 2),
            "skill_vector": self.orch.tracker.get_skill_vector().tolist(),
            "topics": TOPICS,
            "reward_history": self.reward_history[-40:],
            "question_history": self.question_history[-6:],
            "question": {
                "title": q.title,
                "text": q.description,
                "topic": self.current_topic,
                "difficulty": self.current_difficulty,
                "hints_given": self.hints_given,
                "hint_texts": self.hint_texts,
                "in_debug": self.in_debug,
                "debug_attempts": self.debug_attempts,
                "examples": q.examples,
                "starter_code": q.starter_code,
            } if q else None,
        }


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/start", methods=["POST"])
def start():
    persona = request.form.get("persona", "intermediate")
    sid = str(uuid.uuid4())[:8]
    _sessions[sid] = InteractiveSession(persona=persona)
    return redirect(url_for("session_view", sid=sid))


@app.route("/session/<sid>")
def session_view(sid):
    if sid not in _sessions:
        return redirect(url_for("index"))
    return render_template("session.html", sid=sid, persona=_sessions[sid].persona)


@app.route("/api/session/<sid>")
def api_state(sid):
    if sid not in _sessions:
        return jsonify({"error": "session not found"}), 404
    data = _sessions[sid].state()
    data["dynamic_hints"] = _HINT_GEN.is_dynamic
    return jsonify(data)


@app.route("/api/session/<sid>/hint", methods=["POST"])
def api_hint(sid):
    if sid not in _sessions:
        return jsonify({"error": "session not found"}), 404
    data = request.get_json(force=True) or {}
    return jsonify(_sessions[sid].request_hint(user_code=data.get("code", "")))


@app.route("/api/session/<sid>/answer", methods=["POST"])
def api_answer(sid):
    if sid not in _sessions:
        return jsonify({"error": "session not found"}), 404
    data = request.get_json(force=True)
    result = _sessions[sid].submit_answer(bool(data.get("solved", False)))
    return jsonify(result)


if __name__ == "__main__":
    print("\n  DebugMentor Web UI → http://localhost:5001\n")
    app.run(debug=True, port=5001)
