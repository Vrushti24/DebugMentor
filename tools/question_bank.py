"""
Built-in tool: coding question database.

45 questions across 5 topics × 3 difficulties (3 per combo).
Each Question carries its own Socratic hint ladder.
"""

import random
from dataclasses import dataclass, field
from typing import Optional

from config import TOPICS, DIFFICULTIES


@dataclass
class Question:
    qid: str
    topic: str
    difficulty: str
    title: str
    description: str
    hints: list[str]
    tags: list[str] = field(default_factory=list)


# ── Question Database ──────────────────────────────────────────────────────────

_DB: list[Question] = [
    # ═══════════════════════════════ ARRAYS ═══════════════════════════════════
    Question("A-E-1", "arrays", "easy", "Two Sum",
        "Given an array of integers and a target, return indices of the two numbers that add up to target.",
        ["What data structure gives O(1) membership checks?",
         "For each number x, ask: does (target − x) already exist in a map?",
         "Store the value as the key and its index as the value."]),
    Question("A-E-2", "arrays", "easy", "Best Time to Buy and Sell Stock",
        "Given daily prices, find the maximum profit from one buy and one sell.",
        ["Track the minimum price you've seen so far.",
         "At each day, would selling today beat your best profit?",
         "Can you do this in a single O(n) pass?"]),
    Question("A-E-3", "arrays", "easy", "Contains Duplicate",
        "Return True if any value appears at least twice in the array.",
        ["A set stores only unique elements — what happens when you try to add a duplicate?",
         "Alternatively, sort and compare adjacent pairs.",
         "Which approach is O(n) time and O(n) space?"]),
    Question("A-M-1", "arrays", "medium", "Product of Array Except Self",
        "Return output[i] = product of all elements except nums[i], without division.",
        ["Compute prefix products (all elements to the left of i).",
         "Compute suffix products (all elements to the right of i).",
         "output[i] = prefix[i] × suffix[i] — can you do this with O(1) extra space?"]),
    Question("A-M-2", "arrays", "medium", "Maximum Subarray (Kadane's)",
        "Find the contiguous subarray with the largest sum.",
        ["At each position: extend the running sum or restart at the current element?",
         "If current_sum + nums[i] < nums[i], what should you do?",
         "Track both current_sum and a global maximum."]),
    Question("A-M-3", "arrays", "medium", "3Sum",
        "Find all unique triplets that sum to zero.",
        ["Sorting first lets you use two-pointer efficiently.",
         "Fix one element and use two pointers on the remaining sorted slice.",
         "How do you skip duplicates to avoid repeating triplets?"]),
    Question("A-H-1", "arrays", "hard", "Trapping Rain Water",
        "Given an elevation map, compute how much water it can trap.",
        ["Water at position i is limited by min(max_left[i], max_right[i]) − height[i].",
         "Precompute prefix max from left and suffix max from right.",
         "Can two pointers eliminate the extra arrays?"]),
    Question("A-H-2", "arrays", "hard", "Sliding Window Maximum",
        "Given array and window size k, return the maximum of each window.",
        ["Brute force is O(nk) — a deque can do O(n).",
         "Maintain a monotonically decreasing deque of indices.",
         "When should you pop from the front? From the back?"]),
    Question("A-H-3", "arrays", "hard", "First Missing Positive",
        "Find the smallest missing positive integer in O(n) time, O(1) space.",
        ["The answer is between 1 and n+1 — no larger value matters.",
         "Can you use the array itself as a hash map (index → value)?",
         "Swap each number to its 'correct' index, then scan for the mismatch."]),

    # ═══════════════════════════════ TREES ════════════════════════════════════
    Question("T-E-1", "trees", "easy", "Maximum Depth of Binary Tree",
        "Return the maximum depth (length of longest root-to-leaf path).",
        ["Recursively: depth = 1 + max(left_depth, right_depth).",
         "What is the base case when the node is None?",
         "BFS counting levels also works — which is simpler here?"]),
    Question("T-E-2", "trees", "easy", "Invert Binary Tree",
        "Mirror a binary tree (swap left and right children at every node).",
        ["At each node, swap its two children.",
         "Then recursively invert both subtrees.",
         "Can you do this iteratively with a queue?"]),
    Question("T-E-3", "trees", "easy", "Symmetric Tree",
        "Check whether a binary tree is a mirror of itself.",
        ["Two subtrees are mirrors if their roots match and each left mirrors the other's right.",
         "Write a helper isMirror(left, right).",
         "What are the four base cases?"]),
    Question("T-M-1", "trees", "medium", "Binary Tree Level Order Traversal",
        "Return nodes grouped by level.",
        ["BFS with a queue gives level order naturally.",
         "How do you know where one level ends?",
         "Snapshot the queue size at the start of each level iteration."]),
    Question("T-M-2", "trees", "medium", "Validate BST",
        "Determine if a binary tree satisfies BST properties.",
        ["Each node must lie in a valid range (lo, hi).",
         "Pass updated bounds as you recurse into left and right subtrees.",
         "For the left subtree, what is the new upper bound?"]),
    Question("T-M-3", "trees", "medium", "Lowest Common Ancestor of BST",
        "Find the LCA of nodes p and q in a BST.",
        ["If both p and q are smaller than root, the LCA is in the left subtree.",
         "If both are larger, go right.",
         "Otherwise, the current node is the split point — why?"]),
    Question("T-H-1", "trees", "hard", "Binary Tree Maximum Path Sum",
        "Find the maximum path sum (path may start/end anywhere).",
        ["At each node, the best path through it is node + max(0,left) + max(0,right).",
         "But you can only extend one direction when returning to a parent.",
         "Use a global variable to track the best complete path seen so far."]),
    Question("T-H-2", "trees", "hard", "Serialize and Deserialize Binary Tree",
        "Design an algorithm to convert a tree to a string and back.",
        ["Preorder traversal with a null marker works cleanly.",
         "During deserialization, consume tokens with an index or deque.",
         "Make your null marker unambiguous (e.g., '#')."]),
    Question("T-H-3", "trees", "hard", "Binary Tree Cameras",
        "Find minimum cameras to monitor all nodes.",
        ["Greedy: place cameras at parents of leaves first.",
         "DFS with three states: NOT_COVERED, COVERED, HAS_CAMERA.",
         "When does a node force its parent to place a camera?"]),

    # ══════════════════════════════ GRAPHS ════════════════════════════════════
    Question("G-E-1", "graphs", "easy", "Number of Islands",
        "Count connected components of '1's in a 2-D grid.",
        ["Find an unvisited '1', increment count, and flood-fill it.",
         "Use DFS or BFS; mark cells visited as you go.",
         "How do you avoid revisiting? Overwrite the cell value or use a visited set."]),
    Question("G-E-2", "graphs", "easy", "Flood Fill",
        "Fill a starting pixel and all connected same-color pixels with a new color.",
        ["DFS/BFS exploring 4 neighbours — what are your base cases?",
         "What happens if the starting color already equals the new color?",
         "How do you avoid visiting the same cell twice?"]),
    Question("G-E-3", "graphs", "easy", "Find if Path Exists in Graph",
        "Given a bidirectional graph, does a path exist from source to destination?",
        ["BFS/DFS from source — did you reach destination?",
         "A visited set prevents cycling.",
         "Union-Find alternative: are source and destination in the same component?"]),
    Question("G-M-1", "graphs", "medium", "Clone Graph",
        "Deep-clone a connected undirected graph.",
        ["A hash map (original → clone) prevents re-visiting and handles cycles.",
         "During DFS, create a clone before recursing into neighbours.",
         "What do you return when the node is already in the map?"]),
    Question("G-M-2", "graphs", "medium", "Course Schedule",
        "Can you finish all courses given prerequisites? (Cycle detection in directed graph.)",
        ["Model as directed graph: prerequisite → course.",
         "A cycle means you cannot finish all courses.",
         "DFS with 3 colours (unvisited / in-stack / done) detects cycles."]),
    Question("G-M-3", "graphs", "medium", "Rotting Oranges",
        "Find minimum minutes for all oranges to rot (multi-source BFS).",
        ["Enqueue all initially rotten oranges simultaneously.",
         "Each BFS level corresponds to one minute.",
         "After BFS, are there any fresh oranges still remaining?"]),
    Question("G-H-1", "graphs", "hard", "Word Ladder",
        "Find shortest transformation sequence from beginWord to endWord.",
        ["Model as BFS: each word is a node; edges connect words differing by one letter.",
         "Generate neighbours by trying all 26 substitutions at each position.",
         "Bidirectional BFS can cut the search space dramatically."]),
    Question("G-H-2", "graphs", "hard", "Alien Dictionary",
        "Derive character ordering from a sorted list of alien-language words.",
        ["Compare adjacent words to extract ordering edges (a before b).",
         "Topological sort gives the character order.",
         "How do you detect an invalid ordering (cycle)?"]),
    Question("G-H-3", "graphs", "hard", "Min Cost to Connect All Points",
        "Minimum cost to connect all points (MST on complete graph).",
        ["This is a minimum spanning tree problem.",
         "Prim's algorithm: greedily pick cheapest edge to an unvisited node.",
         "A min-heap over (cost, node) keeps Prim's at O(n² log n)."]),

    # ═══════════════════════════════════ DP ═══════════════════════════════════
    Question("D-E-1", "dp", "easy", "Climbing Stairs",
        "Count distinct ways to climb n stairs (1 or 2 steps per move).",
        ["dp[i] = number of ways to reach stair i.",
         "How many ways lead to stair i?",
         "Base cases: dp[1]=1, dp[2]=2."]),
    Question("D-E-2", "dp", "easy", "House Robber",
        "Maximise money robbed without hitting two adjacent houses.",
        ["dp[i] = max money robbing houses 0..i.",
         "At house i: rob (dp[i-2] + nums[i]) or skip (dp[i-1]).",
         "You only ever need the previous two values."]),
    Question("D-E-3", "dp", "easy", "Min Cost Climbing Stairs",
        "Find minimum cost to reach the top, starting from step 0 or 1.",
        ["dp[i] = minimum cost to reach step i.",
         "dp[i] = cost[i] + min(dp[i-1], dp[i-2]).",
         "The 'top' is one step past the last cost entry."]),
    Question("D-M-1", "dp", "medium", "Longest Common Subsequence",
        "Length of the longest subsequence in both strings.",
        ["dp[i][j] = LCS of s1[:i] and s2[:j].",
         "If s1[i-1] == s2[j-1]: dp[i][j] = dp[i-1][j-1] + 1.",
         "Otherwise: max(dp[i-1][j], dp[i][j-1])."]),
    Question("D-M-2", "dp", "medium", "Coin Change",
        "Fewest coins summing to a target amount.",
        ["dp[i] = minimum coins needed for amount i.",
         "For each coin c: dp[i] = min(dp[i], dp[i-c] + 1) if i >= c.",
         "Initialise dp[0]=0, all others = ∞."]),
    Question("D-M-3", "dp", "medium", "0/1 Knapsack",
        "Maximise value fitting within weight capacity W.",
        ["dp[i][w] = max value using first i items with weight limit w.",
         "For item i: skip → dp[i-1][w]; take → dp[i-1][w-wt[i]] + val[i].",
         "Iterating weight backwards lets you collapse to a 1-D array."]),
    Question("D-H-1", "dp", "hard", "Edit Distance",
        "Minimum insert/delete/replace operations to convert word1 to word2.",
        ["dp[i][j] = edit distance between word1[:i] and word2[:j].",
         "Characters match: dp[i][j] = dp[i-1][j-1].",
         "Otherwise: 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])."]),
    Question("D-H-2", "dp", "hard", "Burst Balloons",
        "Burst balloons to maximise coins; bursting i gives nums[i-1]×nums[i]×nums[i+1].",
        ["Think in reverse: which balloon is burst LAST in range [l, r]?",
         "dp[l][r] = max coins from bursting all balloons strictly inside (l, r).",
         "Try each k as the last burst: dp[l][r] = max_k(dp[l][k] + nums[l]×nums[k]×nums[r] + dp[k][r])."]),
    Question("D-H-3", "dp", "hard", "Longest Increasing Subsequence O(n log n)",
        "Find the length of the longest strictly increasing subsequence.",
        ["The O(n²) DP is straightforward — can you reduce it to O(n log n)?",
         "Maintain a 'tails' array: tails[i] is the smallest tail of any LIS of length i+1.",
         "Use binary search to find where each new element slots into tails."]),

    # ══════════════════════════════ STRINGS ═══════════════════════════════════
    Question("S-E-1", "strings", "easy", "Valid Palindrome",
        "Is the string a palindrome ignoring non-alphanumerics and case?",
        ["Two pointers from both ends, skipping non-alphanumeric characters.",
         "Compare characters case-insensitively.",
         "What's the termination condition?"]),
    Question("S-E-2", "strings", "easy", "Valid Anagram",
        "Are two strings anagrams of each other?",
        ["Count character frequencies in both strings.",
         "A Counter/dict comparison works in O(n).",
         "Sorting both strings also works but takes O(n log n)."]),
    Question("S-E-3", "strings", "easy", "Reverse String",
        "Reverse a character array in-place.",
        ["Two pointers: swap from both ends moving toward the centre.",
         "What is the stopping condition?",
         "No extra memory needed."]),
    Question("S-M-1", "strings", "medium", "Longest Substring Without Repeating Characters",
        "Length of the longest substring with all unique characters.",
        ["Sliding window with a set tracking current characters.",
         "On finding a duplicate, shrink the window from the left.",
         "Track the maximum window length seen."]),
    Question("S-M-2", "strings", "medium", "Group Anagrams",
        "Group strings that are anagrams together.",
        ["What makes a good grouping key? (Hint: sorted string.)",
         "Use a defaultdict mapping key → list of anagrams.",
         "A character-frequency tuple also works as a key."]),
    Question("S-M-3", "strings", "medium", "Longest Palindromic Substring",
        "Find the longest palindromic substring.",
        ["Expand around each possible centre (character or between characters).",
         "There are 2n − 1 possible centres.",
         "Track the start index and length of the best palindrome found."]),
    Question("S-H-1", "strings", "hard", "Minimum Window Substring",
        "Smallest window in s containing all characters of t.",
        ["Expand right until all required chars are covered, then shrink left.",
         "A frequency map of t plus a counter for the window tells you when you're 'satisfied'.",
         "Track 'satisfied' character count to avoid rescanning the map each step."]),
    Question("S-H-2", "strings", "hard", "Regular Expression Matching",
        "Implement regex matching supporting '.' (any char) and '*' (zero or more).",
        ["dp[i][j] = does s[:i] match p[:j]?",
         "p[j]=='.' or p[j]==s[i]: dp[i][j] = dp[i-1][j-1].",
         "p[j]=='*': zero occurrences (dp[i][j-2]) or one+ (dp[i-1][j] if char matches)."]),
    Question("S-H-3", "strings", "hard", "Interleaving String",
        "Is s3 formed by interleaving s1 and s2?",
        ["dp[i][j] = can s3[:i+j] be formed by interleaving s1[:i] and s2[:j]?",
         "dp[i][j] = (dp[i-1][j] and s1[i-1]==s3[i+j-1]) or (dp[i][j-1] and s2[j-1]==s3[i+j-1]).",
         "Base case: dp[0][0] = True."]),
]


class QuestionBank:
    """
    Built-in tool: retrieves coding questions by topic and difficulty,
    preferring unused questions to reduce repetition.
    """

    def __init__(self) -> None:
        self._index: dict[tuple[str, str], list[Question]] = {
            (t, d): [] for t in TOPICS for d in DIFFICULTIES
        }
        for q in _DB:
            self._index[(q.topic, q.difficulty)].append(q)
        self._used: set[str] = set()

    def get_question(
        self, topic: str, difficulty: str, avoid_repeat: bool = True
    ) -> Optional[Question]:
        """Return a question for (topic, difficulty), preferring unseen ones."""
        pool = self._index.get((topic, difficulty), [])
        if not pool:
            return None
        candidates = [q for q in pool if q.qid not in self._used] if avoid_repeat else pool
        if not candidates:
            candidates = pool  # all seen → allow repeats
        q = random.choice(candidates)
        self._used.add(q.qid)
        return q

    def get_hint(self, question: Question, hint_idx: int) -> Optional[str]:
        """Return the hint at position hint_idx (0-based). None if exhausted."""
        if 0 <= hint_idx < len(question.hints):
            return question.hints[hint_idx]
        return None

    def reset_history(self) -> None:
        self._used.clear()

    @property
    def topics(self) -> list[str]:
        return TOPICS

    @property
    def difficulties(self) -> list[str]:
        return DIFFICULTIES
