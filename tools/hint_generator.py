"""
Custom tool: AST-powered Socratic hint generator.

Parses the student's actual code with Python's `ast` module, detects
common algorithmic mistakes (nested loops, missing base cases, wrong data
structures, etc.), and returns a targeted Socratic hint specific to what
they wrote.  Falls back to curated template hints when no code-specific
issue is found.
"""

from __future__ import annotations

import ast
from config import DEBUG_STRATEGIES
from tools.question_bank import Question


# ── AST helper predicates ──────────────────────────────────────────────────────

def _has_nested_loops(tree: ast.AST) -> bool:
    """True if any for/while contains another for/while."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            for child in ast.walk(node):
                if child is not node and isinstance(child, (ast.For, ast.While)):
                    return True
    return False


def _has_dict_or_set(tree: ast.AST) -> bool:
    """True if code uses a dict, set, Counter, or defaultdict."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Dict, ast.Set)):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("dict", "set", "Counter", "defaultdict"):
                return True
    return False


def _has_none_check(tree: ast.AST) -> bool:
    """True if there's an `if not x` or `if x is None` guard."""
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            t = node.test
            if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not):
                return True
            if isinstance(t, ast.Compare):
                if any(isinstance(op, (ast.Is, ast.IsNot)) for op in t.ops):
                    return True
    return False


def _has_recursive_call(tree: ast.AST) -> bool:
    """True if any function calls itself (first function definition)."""
    func_names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            func_names.append(node.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in func_names:
                return True
    return False


def _has_return_value(tree: ast.AST) -> bool:
    """True if there is at least one `return <value>` (not bare return)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and node.value is not None:
            return True
    return False


def _has_sort(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "sort":
                return True
            if isinstance(fn, ast.Name) and fn.id == "sorted":
                return True
    return False


def _has_deque(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "deque":
                return True
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "deque" in alias.name:
                    return True
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "deque":
                    return True
    return False


def _has_division(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv)):
            return True
    return False


def _has_dp_array(tree: ast.AST) -> bool:
    """True if code builds a list or dict that looks like a DP table."""
    for node in ast.walk(tree):
        # dp = [0] * n  or  dp = {}
        if isinstance(node, (ast.Dict, ast.List)):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("dict", "list", "defaultdict"):
                return True
        # [0] * n
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            if isinstance(node.left, (ast.List, ast.Constant)):
                return True
    return False


def _has_visited(tree: ast.AST) -> bool:
    """True if code uses a variable named visited/seen/memo."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ("visited", "seen", "memo", "cache"):
            return True
    return False


def _has_two_pointers(tree: ast.AST) -> bool:
    """Heuristic: two separate index variables initialised to 0 and len-related."""
    assigns = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigns.append((t.id, node.value))
    zeros = [name for name, val in assigns if isinstance(val, ast.Constant) and val.value == 0]
    return len(zeros) >= 2


def _has_bfs_queue(tree: ast.AST) -> bool:
    return _has_deque(tree) or _has_visited(tree)


def _num_loops(tree: ast.AST) -> int:
    return sum(1 for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While)))


def _is_just_stub(code: str, starter: str) -> bool:
    """True if student hasn't changed the starter code meaningfully."""
    def _strip(s: str) -> str:
        return "\n".join(
            l for l in s.strip().splitlines()
            if l.strip() and not l.strip().startswith("#")
        )
    return _strip(code) == _strip(starter)


# ── Per-question AST analysis ──────────────────────────────────────────────────

# Each entry: list of (condition_fn, hint) pairs evaluated in order.
# condition_fn(tree, code) -> bool  (True = issue detected → emit this hint)
# Hints escalate: index 0 = broad, index 1 = specific, index 2 = targeted.

_QID_CHECKS: dict[str, list[tuple]] = {
    "A-E-1": [  # Two Sum
        (lambda t, c: _has_nested_loops(t) and not _has_dict_or_set(t),
         "You're using nested loops — what data structure gives O(1) lookups so you only need one pass?"),
        (lambda t, c: _has_nested_loops(t),
         "Even with a map, double-checking: your inner loop starts at j=0. Could i==j give a false positive?"),
        (lambda t, c: not _has_return_value(t),
         "Your function doesn't return anything yet — what should it return when the pair is found?"),
    ],
    "A-E-2": [  # Best Time to Buy and Sell Stock
        (lambda t, c: _has_nested_loops(t),
         "A nested loop is O(n²) — can you track the minimum price seen so far in a single pass?"),
        (lambda t, c: not _has_return_value(t),
         "What value should your function return if no profit is possible?"),
    ],
    "A-E-3": [  # Contains Duplicate
        (lambda t, c: not _has_dict_or_set(t) and _has_nested_loops(t),
         "Nested loops make this O(n²). What happens when you try to add a duplicate to a set?"),
        (lambda t, c: not _has_dict_or_set(t),
         "A set only stores unique elements — what would its length tell you?"),
    ],
    "A-M-1": [  # Product Except Self
        (lambda t, c: _has_division(t),
         "The problem says no division — can you compute prefix products and suffix products separately?"),
        (lambda t, c: _has_nested_loops(t),
         "Nested loops give O(n²). Can you make two separate O(n) passes — one left-to-right, one right-to-left?"),
    ],
    "A-M-2": [  # Maximum Subarray (Kadane's)
        (lambda t, c: _has_nested_loops(t),
         "O(n²) via nested loops works but Kadane's does it in O(n). At each step: extend or restart?"),
        (lambda t, c: not _has_return_value(t),
         "Are you tracking both the running sum and the global maximum?"),
    ],
    "A-M-3": [  # 3Sum
        (lambda t, c: not _has_sort(t),
         "Without sorting first, avoiding duplicates is very hard. What does sorting give you?"),
        (lambda t, c: _has_nested_loops(t) and _num_loops(t) > 2,
         "Three nested loops is O(n³). With the array sorted, can the inner two become two pointers?"),
    ],
    "A-H-1": [  # Trapping Rain Water
        (lambda t, c: _has_nested_loops(t),
         "O(n²) works but is slow. Can you precompute the max height to the left and right of each bar?"),
        (lambda t, c: not _has_two_pointers(t) and not _has_dp_array(t),
         "Water at position i = min(max_left, max_right) − height[i]. How will you track those two maxes?"),
    ],
    "A-H-2": [  # Sliding Window Maximum
        (lambda t, c: not _has_deque(t),
         "A deque lets you maintain a decreasing window in O(1) per element. Have you imported deque?"),
        (lambda t, c: _has_deque(t),
         "Good — you have a deque. When should you pop from the front? When from the back?"),
    ],
    "A-H-3": [  # First Missing Positive
        (lambda t, c: _has_dict_or_set(t),
         "A set works but uses O(n) extra space. The problem asks for O(1) — can you use the array itself as a hash?"),
        (lambda t, c: _has_nested_loops(t),
         "Can you do this without nested loops? Each element should be swapped to its 'correct' index once."),
    ],
    "T-E-1": [  # Maximum Depth
        (lambda t, c: not _has_none_check(t),
         "What should your function return when `root` is None? That's your base case."),
        (lambda t, c: not _has_recursive_call(t),
         "The depth of a tree is 1 + the deeper of its two subtrees — have you written the recursive step?"),
    ],
    "T-E-2": [  # Invert Binary Tree
        (lambda t, c: not _has_none_check(t),
         "What happens when you call your function on a None node? Add a guard for that."),
        (lambda t, c: not _has_recursive_call(t),
         "After swapping left and right, you need to recursively invert both subtrees."),
    ],
    "T-E-3": [  # Symmetric Tree
        (lambda t, c: not _has_recursive_call(t),
         "Try writing a helper `is_mirror(left, right)` — when are two subtrees mirrors of each other?"),
        (lambda t, c: not _has_none_check(t),
         "You need at least three base cases: both None, one None, and roots differ. Do you have all three?"),
    ],
    "T-M-1": [  # Level Order Traversal
        (lambda t, c: not _has_deque(t) and not _has_bfs_queue(t),
         "BFS uses a queue (collections.deque). Have you imported and initialised one with the root?"),
        (lambda t, c: _has_deque(t),
         "Good — you have a queue. How do you know where one level ends and the next begins?"),
    ],
    "T-M-2": [  # Validate BST
        (lambda t, c: not _has_recursive_call(t),
         "Each node must lie within a valid range (lo, hi). Can you pass those bounds down recursively?"),
        (lambda t, c: _has_recursive_call(t) and _num_loops(t) == 0,
         "For the left subtree the upper bound tightens; for the right the lower bound tightens. Are you doing that?"),
    ],
    "T-M-3": [  # LCA of BST
        (lambda t, c: not _has_recursive_call(t) and _num_loops(t) == 0,
         "Use the BST property: if both p and q are less than root, the LCA must be in the left subtree."),
        (lambda t, c: not _has_none_check(t),
         "What is your base case? When does the current node equal the answer?"),
    ],
    "T-H-1": [  # Max Path Sum
        (lambda t, c: not _has_recursive_call(t),
         "At each node the best path through it is node.val + max(0, left) + max(0, right). Have you written that?"),
        (lambda t, c: "nonlocal" not in c and "self" not in c and _has_recursive_call(t),
         "You need a global (or nonlocal) variable to track the best complete path seen so far. Do you have one?"),
    ],
    "G-E-1": [  # Number of Islands
        (lambda t, c: not _has_visited(t) and not ("grid" in c and "0" in c),
         "How do you mark a cell as visited so you don't count it twice? In-place or a visited set?"),
        (lambda t, c: not _has_recursive_call(t) and not _has_deque(t),
         "Once you find a '1', you need to flood-fill it. Have you written the DFS/BFS helper?"),
    ],
    "G-E-2": [  # Flood Fill
        (lambda t, c: not _has_none_check(t) and not _has_visited(t),
         "What are your base cases? Think: out of bounds, wrong colour, already visited."),
        (lambda t, c: not _has_recursive_call(t) and not _has_deque(t),
         "You need to explore all 4 neighbours recursively (or via a queue). Have you done that?"),
    ],
    "G-M-2": [  # Course Schedule
        (lambda t, c: not _has_visited(t),
         "Cycle detection needs to track which nodes are currently on the DFS stack. Do you have that?"),
        (lambda t, c: not _has_dict_or_set(t),
         "Build an adjacency list first — a dict mapping each course to its prerequisites."),
    ],
    "G-M-3": [  # Rotting Oranges
        (lambda t, c: not _has_deque(t),
         "Multi-source BFS: enqueue ALL initially rotten oranges before you start. Have you done that?"),
        (lambda t, c: _has_deque(t),
         "Each BFS level = 1 minute. After BFS, check if any fresh oranges remain."),
    ],
    "D-E-1": [  # Climbing Stairs
        (lambda t, c: _has_recursive_call(t) and not _has_dict_or_set(t) and not _has_dp_array(t),
         "Pure recursion recomputes the same subproblems. Can you memoize, or build a dp array bottom-up?"),
        (lambda t, c: not _has_return_value(t),
         "dp[i] = dp[i-1] + dp[i-2]. What are your base cases for dp[1] and dp[2]?"),
    ],
    "D-E-2": [  # House Robber
        (lambda t, c: not _has_dp_array(t) and not _has_two_pointers(t),
         "At house i you either rob it (prev_prev + nums[i]) or skip it (prev). Do you track both?"),
    ],
    "D-M-1": [  # LCS
        (lambda t, c: not _has_dp_array(t),
         "You need a 2-D table dp[i][j] for the LCS of the first i and j characters. Have you initialised it?"),
        (lambda t, c: _has_dp_array(t),
         "When s1[i-1] == s2[j-1], dp[i][j] = dp[i-1][j-1] + 1. Otherwise it's max of two neighbours."),
    ],
    "D-M-2": [  # Coin Change
        (lambda t, c: _has_recursive_call(t) and not _has_dict_or_set(t),
         "Recursive without memoization is exponential. Can you build a bottom-up dp array of size amount+1?"),
        (lambda t, c: _has_dp_array(t),
         "Initialise dp[0]=0, all others=infinity. For each amount i and each coin c: dp[i] = min(dp[i], dp[i-c]+1)."),
    ],
    "D-H-1": [  # Edit Distance
        (lambda t, c: not _has_dp_array(t),
         "You need a 2-D dp table. dp[i][j] = edit distance between word1[:i] and word2[:j]. Have you set it up?"),
        (lambda t, c: _has_dp_array(t),
         "When characters match, no operation needed. Otherwise it's 1 + min(insert, delete, replace)."),
    ],
    "S-E-1": [  # Valid Palindrome
        (lambda t, c: not _has_two_pointers(t) and _has_nested_loops(t),
         "Two pointers from both ends is cleaner than nested loops here — left and right moving inward."),
        (lambda t, c: not _has_return_value(t),
         "Remember to skip non-alphanumeric characters and compare case-insensitively."),
    ],
    "S-M-1": [  # Longest Substring No Repeat
        (lambda t, c: _has_nested_loops(t) and not _has_dict_or_set(t),
         "O(n²) works but sliding window does it in O(n). Track a window [left, right] and shrink from the left on duplicates."),
        (lambda t, c: not _has_dict_or_set(t),
         "A set or dict lets you check if a character is already in your window in O(1)."),
    ],
    "S-H-1": [  # Minimum Window Substring
        (lambda t, c: not _has_dict_or_set(t),
         "You need two frequency maps: one for the required characters in t, one for your current window."),
        (lambda t, c: _has_dict_or_set(t) and not _has_two_pointers(t),
         "Expand the right pointer until all required chars are covered, then shrink the left pointer."),
    ],
}

# ── General checks applied to every question ──────────────────────────────────

_GENERAL_CHECKS: list[tuple] = [
    (lambda t, c, q: not _has_return_value(t) and q.topic != "strings",
     "Your function doesn't return a value yet — what should it return?"),
    (lambda t, c, q: _has_nested_loops(t) and q.topic in ("arrays", "strings"),
     "You have nested loops — is O(n²) necessary, or is there a smarter data structure?"),
]


class _CodeAnalyzer:
    """Parses student code and returns a targeted Socratic hint, or None."""

    def analyze(self, question: Question, code: str, hint_num: int) -> str | None:
        # Syntax error — always surface
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            line = f" on line {e.lineno}" if e.lineno else ""
            return f"There's a syntax error{line}: `{e.text.strip() if e.text else '?'}` — fix that first before thinking about the algorithm."

        if _is_just_stub(code, question.starter_code):
            return None

        # Question-specific checks
        checks = _QID_CHECKS.get(question.qid, [])
        triggered = [hint for cond, hint in checks if cond(tree, code)]

        # General checks as fallback
        if not triggered:
            triggered = [
                hint for cond, hint, *_ in
                [(c, h, None) for c, h in _GENERAL_CHECKS]
                if c(tree, code, question)
            ]

        if not triggered:
            return None

        idx = min(hint_num - 1, len(triggered) - 1)
        return triggered[idx]


_ANALYZER = _CodeAnalyzer()


# ── Template fallbacks ─────────────────────────────────────────────────────────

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
        "Could Union-Find simplify the connectivity check?",
        "What does one 'level' in a BFS represent in this context?",
    ],
    "dp": [
        "Can you define a subproblem? What are its parameters?",
        "What is the recurrence relation: how does dp[i] depend on smaller states?",
        "What are the base cases you need to initialise?",
        "Top-down (memoisation) vs bottom-up (tabulation) — which is clearer to you?",
        "Can you reduce a 2-D table to a 1-D array?",
    ],
    "strings": [
        "A sliding window often handles substring problems efficiently.",
        "Could sorting the string reveal useful structure?",
        "Have you considered expanding around a centre for palindrome problems?",
        "A frequency map gives O(1) character lookups.",
        "Two pointers on a string often replace O(n²) nested loops.",
    ],
}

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
        "What about negative numbers, or values at the integer boundary?",
    ],
    "rubber_duck": [
        "Explain your algorithm to me as if I know nothing. Start with the first line.",
        "What is the purpose of each variable? Say it out loud.",
        "State your loop invariant. Does it actually hold at every iteration?",
    ],
    "hypothesis_test": [
        "What do you think the bug is? Tell me what evidence would confirm or deny it.",
        "If you had to bet on which line has the bug, which would it be and why?",
        "Add a print statement just before your suspected bug. What value do you expect?",
    ],
    "direct_hint": [
        "Check your loop boundary — are you going one step too far or stopping too early?",
        "Look at how you handle the base/empty case — is it correct for all inputs?",
        "The issue is likely in how you update your state variable after each iteration.",
    ],
}

_GENERIC_HINTS = [
    "What is the time complexity of your current approach? Can it be improved?",
    "If you were given only pencil and paper, how would you solve a small example?",
    "What invariant should hold at the end of each loop iteration?",
    "Have you considered what happens at the boundaries of your data structure?",
    "Can you break the problem into two simpler subproblems?",
]


# ── Public class ───────────────────────────────────────────────────────────────

class HintGenerator:
    """
    Custom tool: generates Socratic hints via AST analysis of the student's
    actual code, falling back to curated templates when no issue is detected.

    The is_dynamic property is always True — this tool never needs an API key.
    """

    def __init__(self) -> None:
        self._hint_counts: dict[str, int] = {}
        self.total_hints_given: int = 0
        self.dynamic_hints_used: int = 0

    @property
    def is_dynamic(self) -> bool:
        return True  # AST analysis works without any API key

    # ── Core API ───────────────────────────────────────────────────────────────

    def generate_hint(self, question: Question, user_code: str = "") -> str:
        """
        Return the next Socratic hint for question.
        Tries AST-based code analysis first; falls back to curated templates.
        """
        qid = question.qid
        idx = self._hint_counts.get(qid, 0)
        self._hint_counts[qid] = idx + 1
        self.total_hints_given += 1

        if user_code.strip():
            ast_hint = _ANALYZER.analyze(question, user_code, idx + 1)
            if ast_hint:
                self.dynamic_hints_used += 1
                return ast_hint

        # Curated question-specific hints
        if idx < len(question.hints):
            return question.hints[idx]

        # Topic-level fallback
        topic_hints = _TOPIC_HINTS.get(question.topic, _GENERIC_HINTS)
        return topic_hints[(idx - len(question.hints)) % len(topic_hints)]

    def generate_strategic_hint(
        self,
        strategy: str,
        question: Question,
        learner_state: dict,
        user_code: str = "",
    ) -> str:
        """
        Generate a debug-coaching prompt for a specific strategy.
        Runs AST analysis with the strategy context; falls back to templates.
        """
        qid = question.qid
        count = self._hint_counts.get(qid, 0)
        frustration = learner_state.get("frustration", 0)

        # AST analysis still applies in debug mode
        if user_code.strip():
            ast_hint = _ANALYZER.analyze(question, user_code, count + 1)
            if ast_hint:
                prefix = {
                    "trace_through":  "Let's trace your logic — ",
                    "edge_case_test": "Before we trace: ",
                    "rubber_duck":    "Explain to me — ",
                    "hypothesis_test":"Form a hypothesis — ",
                    "direct_hint":    "",
                }.get(strategy, "")
                if frustration >= 2:
                    prefix = "Take a breath. " + prefix
                self.dynamic_hints_used += 1
                self._hint_counts[qid] = count + 1
                self.total_hints_given += 1
                return prefix + ast_hint

        # Template fallback
        prompts = _STRATEGY_PROMPTS.get(strategy, _GENERIC_HINTS)
        prompt = prompts[count % len(prompts)]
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
