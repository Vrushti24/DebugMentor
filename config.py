"""Central configuration — all hyperparameters and constants for DebugMentor."""

# ── Domain constants ───────────────────────────────────────────────────────────
TOPICS = ["arrays", "trees", "graphs", "dp", "strings"]
DIFFICULTIES = ["easy", "medium", "hard"]
DIFFICULTY_IDX = {d: i for i, d in enumerate(DIFFICULTIES)}

DEBUG_STRATEGIES = [
    "trace_through",
    "edge_case_test",
    "rubber_duck",
    "hypothesis_test",
    "direct_hint",
]

BUG_TYPES = [
    "logic_error",
    "off_by_one",
    "null_pointer",
    "infinite_loop",
    "wrong_algorithm",
]

PERSONAS = ["beginner", "intermediate", "advanced"]

# ── REINFORCE (policy gradient) ────────────────────────────────────────────────
# State: 5 topic skills + 1 normalised difficulty + 1 normalised session  = 7
# Actions: 5 topics × 3 difficulties = 15
STATE_DIM = len(TOPICS) + 2
ACTION_DIM = len(TOPICS) * len(DIFFICULTIES)

REINFORCE_CONFIG = {
    "learning_rate": 3e-4,
    "gamma": 0.99,          # discount factor
    "hidden_dim1": 64,
    "hidden_dim2": 32,
    "baseline_decay": 0.95,  # EMA decay for running baseline
    "entropy_coef": 0.01,    # entropy bonus — encourages exploration
    "grad_clip": 1.0,
}

# ── Thompson Sampling (contextual bandit) ──────────────────────────────────────
# Context buckets: n_bug_types × n_frustration × n_time = 5×3×3 = 45
THOMPSON_CONFIG = {
    "n_arms": len(DEBUG_STRATEGIES),
    "prior_alpha": 1.0,
    "prior_beta": 1.0,
    "n_bug_types": len(BUG_TYPES),
    "n_frustration_levels": 3,   # 0=low, 1=medium, 2=high
    "n_time_buckets": 3,         # 0=<2min, 1=2–5min, 2=>5min
}

# ── Training ───────────────────────────────────────────────────────────────────
TRAINING_CONFIG = {
    "n_episodes": 500,
    "max_questions_per_episode": 8,
    "max_debug_attempts": 4,      # hints before giving up on a question
    "hint_threshold": 1,          # hints before switching to debug mode
}

# ── Reward shaping ─────────────────────────────────────────────────────────────
REWARD_CONFIG = {
    "solve_reward": 1.0,
    "hint_penalty": -0.15,
    "difficulty_bonus": {"easy": 0.0, "medium": 0.3, "hard": 0.6},
    "improvement_bonus": 0.4,     # reward for measurable skill increase
    "timeout_penalty": -0.5,      # learner gave up without solving
}

# ── UCB1 (contextual bandit — ablation alternative to Thompson Sampling) ───────
# UCB1 formula: Q̄_k + c · sqrt(ln t / N_k)
UCB_CONFIG = {
    "n_arms": len(DEBUG_STRATEGIES),
    "exploration_constant": 1.414,  # sqrt(2) — theoretically optimal for Bernoulli rewards
    "n_bug_types": len(BUG_TYPES),
    "n_frustration_levels": 3,
    "n_time_buckets": 3,
}

# ── Evaluation ─────────────────────────────────────────────────────────────────
EVAL_CONFIG = {
    "n_eval_episodes": 50,
    "output_dir": "evaluation/plots",
    "smoothing_window": 20,       # window for rolling-average plots
}

# ── Multi-seed evaluation ──────────────────────────────────────────────────────
MULTISEED_CONFIG = {
    "n_seeds": 5,
    "seeds": [42, 7, 13, 99, 2024],
    "n_episodes": 500,
    "output_dir": "evaluation/plots",
}
