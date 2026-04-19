"""
Custom tool: AI-powered (rule-based) hint generator.

Generates Socratic hints rather than direct answers.
Hint depth escalates with each call: broad → specific → targeted.
Also provides strategy-specific prompts used by the DebugCoachAgent.
"""

from __future__ import annotations

from config import TOPICS, DEBUG_STRATEGIES
from tools.question_bank import Question

# ── Socratic hint templates per topic ─────────────────────────────────────────
# Used as fallback when question-specific hints are exhausted.

_TOPIC_HINTS: dict[str, list[str]] = {
    "arrays": [
        "What if you used a hash map to trade space for time?",
        "Can you solve this in a single O(n) pass?",
        "Have you considered two pointers — one from each end?",
        "Would sorting the array first simplify the problem?",
        "What information do you need to carry forward as you iterate?",
    ],
    "trees": [
        "How would you express this recursively in terms of subproblems?",
        "What information must flow down from parent to child, or up from child to parent?",
        "BFS or DFS — which traversal order fits this problem better?",
        "What is the correct base case when the node is None?",
        "Can you define the answer for a single node, then generalise?",
    ],
    "graphs": [
        "Have you modelled the problem explicitly as nodes and edges?",
        "DFS explores depth-first; BFS finds shortest paths — which applies here?",
        "A visited set prevents infinite loops in cyclic graphs.",
        "Could Union-Find (disjoint sets) simplify the connectivity check?",
        "What does one 'level' in a BFS represent in this problem's context?",
    ],
    "dp": [
        "Can you define a subproblem? What are its parameters?",
        "What is the recurrence relation: how does dp[i] depend on smaller states?",
        "What are the base cases you need to initialise?",
        "Top-down (memoisation) vs bottom-up (tabulation) — which is clearer to you?",
        "Can you reduce a 2-D table to a 1-D array by noting which rows you actually need?",
    ],
    "strings": [
        "A sliding window often handles substring problems efficiently.",
        "Could sorting the string reveal useful structure?",
        "Have you considered expanding around a centre for palindrome problems?",
        "A frequency map gives O(1) character lookups.",
        "Two pointers on a string often replace O(n²) nested loops.",
    ],
}

# ── Strategy-specific coaching prompts ────────────────────────────────────────

_STRATEGY_PROMPTS: dict[str, list[str]] = {
    "trace_through": [
        "Let's trace your code line by line. What is the value of each variable after line 1?",
        "Walk me through your loop — what are the values at the start of iteration 2?",
        "Pause at the return statement: what value are you returning, and is it what you expect?",
    ],
    "edge_case_test": [
        "Have you tested with an empty input? What does your code return?",
        "What happens with a single-element input?",
        "Try an input where all elements are identical — does your logic still hold?",
        "What about negative numbers, or numbers at the integer boundary?",
    ],
    "rubber_duck": [
        "Explain your algorithm to me as if I know nothing. Start with the first line.",
        "Pretend you're teaching this to a complete beginner. What is the purpose of each step?",
        "Say out loud what your loop invariant is. Does it actually hold at every iteration?",
    ],
    "hypothesis_test": [
        "What do you think the bug is? Form a hypothesis and tell me what evidence would confirm or deny it.",
        "If you had to bet on which line contains the bug, which would it be and why?",
        "Add a print statement just before your suspected bug. What value do you expect vs. what do you see?",
    ],
    "direct_hint": [
        "Check your loop boundary carefully — are you going one step too far or stopping one step too early?",
        "Look at how you handle the base/empty case — is it correct for all inputs?",
        "The issue is likely in how you update your state variable after each iteration.",
    ],
}

# ── General Socratic questions (topic-agnostic fallback) ──────────────────────

_GENERIC_HINTS = [
    "What is the time complexity of your current approach? Can it be improved?",
    "If you were given only a pencil and paper, how would you solve a small example by hand?",
    "What invariant should hold at the end of each loop iteration?",
    "Have you considered what happens at the boundaries of your data structure?",
    "Can you break the problem into two simpler subproblems?",
]


class HintGenerator:
    """
    Custom tool: generates Socratic hints for a given question and learner state.

    Hint escalation ladder (per question):
        0  Question's own hint 0
        1  Question's own hint 1
        2  Question's own hint 2
        3+ Topic-specific Socratic template (cycling)
    """

    def __init__(self) -> None:
        # Maps qid → number of hints already given this session
        self._hint_counts: dict[str, int] = {}
        self.total_hints_given: int = 0

    # ── Core API ───────────────────────────────────────────────────────────────

    def generate_hint(self, question: Question, extra_context: str = "") -> str:
        """
        Return the next Socratic hint for question.
        Escalates through built-in hints then topic templates.
        """
        qid = question.qid
        idx = self._hint_counts.get(qid, 0)
        self._hint_counts[qid] = idx + 1
        self.total_hints_given += 1

        # Use the question's own curated hints first
        if idx < len(question.hints):
            return question.hints[idx]

        # Fall back to topic-level Socratic questions
        topic_hints = _TOPIC_HINTS.get(question.topic, _GENERIC_HINTS)
        fallback_idx = (idx - len(question.hints)) % len(topic_hints)
        return topic_hints[fallback_idx]

    def generate_strategic_hint(
        self, strategy: str, question: Question, learner_state: dict
    ) -> str:
        """
        Generate a coaching prompt tuned to a specific debugging strategy.
        Rotates through strategy-specific templates.
        """
        qid = question.qid
        count = self._hint_counts.get(qid, 0)
        prompts = _STRATEGY_PROMPTS.get(strategy, _GENERIC_HINTS)
        prompt = prompts[count % len(prompts)]

        # Personalise slightly based on available learner state
        frustration = learner_state.get("frustration", 0)
        if frustration >= 2:
            prompt = "Take a breath. " + prompt

        self._hint_counts[qid] = count + 1
        self.total_hints_given += 1
        return prompt

    # ── Session management ────────────────────────────────────────────────────

    def hints_given_for(self, qid: str) -> int:
        return self._hint_counts.get(qid, 0)

    def reset_for_question(self, qid: str) -> None:
        self._hint_counts.pop(qid, None)

    def reset_session(self) -> None:
        self._hint_counts.clear()
        self.total_hints_given = 0
