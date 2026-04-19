# DebugMentor

**RL-powered agentic technical interview coaching system.**

DebugMentor uses three reinforcement learning algorithms to personalise coding interview preparation:

| Agent | Algorithm | Task |
|---|---|---|
| Interview Agent | REINFORCE (Policy Gradient) | Selects next question (topic + difficulty) |
| Debug Coach Agent | Thompson Sampling (Contextual Bandit) | Selects best debugging strategy |
| Debug Coach Agent | UCB1 (Contextual Bandit) | Ablation alternative to Thompson Sampling |

**Results (500 episodes, intermediate persona, seed=42):**
- **+22.4%** reward improvement over random policy (final 10 episodes)
- **−44.6%** fewer hints per question
- All 5 topic skills reach ≥ 0.95 mastery by episode 500

---

## Architecture

![Architecture Diagram](evaluation/plots/architecture_diagram.png)

```
debugmentor/
├── agents/
│   ├── orchestrator.py        # Master controller — mode switching, error fallback
│   ├── interview_agent.py     # REINFORCE-based question selection
│   └── debug_coach_agent.py   # Thompson Sampling / UCB1 strategy selection
├── rl/
│   ├── reinforce.py           # PolicyNetwork + REINFORCEAgent
│   ├── thompson_sampling.py   # ThompsonSamplingBandit (45 context buckets)
│   └── ucb.py                 # UCBBandit (ablation, same API as TS)
├── tools/
│   ├── question_bank.py       # Built-in tool: 45-question database
│   ├── performance_tracker.py # Built-in tool: Laplace-smoothed skill tracking
│   └── hint_generator.py      # Custom tool: Socratic hint generation
├── simulation/
│   └── learner_simulator.py   # beginner / intermediate / advanced personas
├── evaluation/
│   ├── metrics.py             # MetricsTracker + policy comparison
│   ├── visualizer.py          # Learning curve plots (matplotlib)
│   ├── multi_seed_eval.py     # Multi-seed statistical evaluation
│   ├── ablation.py            # Thompson Sampling vs UCB1 ablation
│   └── architecture_diagram.py# Generates architecture PNG
├── demo/
│   └── interaction_trace.py   # Step-by-step before/after walkthrough
├── main.py                    # Entry point
├── config.py                  # All hyperparameters
├── report.md                  # Technical report (PDF-ready)
└── requirements.txt
```

---

## Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd debugmentor

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the System

### Standard training run (500 episodes)
```bash
python main.py
```

### Select learner persona
```bash
python main.py --persona beginner
python main.py --persona intermediate     # default
python main.py --persona advanced
```

### With statistical evaluation (multi-seed + ablation)
```bash
python main.py --multi-seed               # 5 seeds × 500 episodes, mean ± std plots
python main.py --ablation                 # Thompson Sampling vs UCB1 comparison
python main.py --multi-seed --ablation    # both together
```

### Step-by-step interaction trace (before/after demo)
```bash
python -m demo.interaction_trace
python -m demo.interaction_trace --persona beginner --train-episodes 300
```

### Run only multi-seed evaluation (standalone)
```bash
python -m evaluation.multi_seed_eval --seeds 5 --episodes 500
```

### Run only ablation study (standalone)
```bash
python -m evaluation.ablation --seeds 5 --episodes 500
```

### Regenerate architecture diagram
```bash
python -m evaluation.architecture_diagram
```

### All options
```
python main.py --help

optional arguments:
  --persona    {beginner,intermediate,advanced}  learner persona (default: intermediate)
  --episodes   N                                 training episodes (default: 500)
  --seed       N                                 random seed (default: 42)
  --verbose                                      print progress every 50 episodes
  --no-eval                                      skip evaluation and plots
  --multi-seed                                   run 5-seed statistical evaluation
  --ablation                                     run Thompson Sampling vs UCB1 ablation
  --trace                                        show step-by-step interaction trace
  --output-dir PATH                              directory for saved plots
```

---

## Reinforcement Learning Details

### 1. REINFORCE (Interview Agent)

**State** (dim = 7):

| Index | Feature | Description |
|---|---|---|
| 0–4 | `skill[topic]` | Laplace-smoothed success rate: (successes+1)/(attempts+2) |
| 5 | `avg_difficulty_norm` | Normalised average difficulty attempted |
| 6 | `episode_norm` | episode / total_episodes (curriculum signal) |

**Actions** (15): 5 topics × 3 difficulties (easy / medium / hard)

**Network**: `Linear(7→64) → ReLU → Linear(64→32) → ReLU → Linear(32→15) → Softmax`

**Update** (end of episode):
```
G_t  = Σ γᵏ rₜ₊ₖ          discount γ = 0.99
b    = EMA(G₀)              baseline decay = 0.95
Aₜ   = (Gₜ − b) / std(G)   normalised advantage
Loss = −Σ log π(aₜ|sₜ)·Aₜ − β·H[π]     entropy β = 0.01
```

**Reward shaping**:
```
r = +1.0  if solved
  + 0.0/0.3/0.6  difficulty bonus (easy/medium/hard)
  − 0.15 × hints_used
  + 0.4 × Δskill  if skill improved
  − 0.5  if learner timed out
```

### 2. Thompson Sampling (Debug Coach)

**Arms** (5): `trace_through`, `edge_case_test`, `rubber_duck`, `hypothesis_test`, `direct_hint`

**Context** (45 buckets): `bug_type` (5) × `frustration` (3) × `time_bucket` (3)

**Prior**: Beta(1, 1) per (context, arm)

**Update**: α_k += r, β_k += (1−r) where r=1 if bug found within 2 attempts

**Selection**: sample θ_k ~ Beta(α_k, β_k), pick argmax

### 3. UCB1 (Ablation)

```
k* = argmax_k [ Q̄_k + √2 · sqrt(ln t / N_k) ]
```

Where Q̄_k = running average reward, t = total pulls in context, N_k = arm pulls.

---

## Evaluation Outputs

All plots saved to `evaluation/plots/`:

| File | Content |
|---|---|
| `architecture_diagram.png` | Full system architecture |
| `reward_curve.png` | Smoothed episode reward — trained vs random |
| `hint_rate.png` | Hints per question over training |
| `topic_mastery.png` | Per-topic skill progression |
| `strategy_usage.png` | Thompson Sampling arm counts + win rates |
| `policy_comparison.png` | Bar chart: random vs trained final stats |
| `multiseed_reward.png` | Mean ± std reward curve (5 seeds) |
| `multiseed_hint_rate.png` | Mean ± std hint rate curve |
| `multiseed_final_bar.png` | Per-seed final performance |
| `ablation_reward.png` | TS vs UCB1 episode reward |
| `ablation_winrate.png` | TS vs UCB1 debug win rate |
| `ablation_strategy_dist.png` | TS vs UCB1 arm selection distribution |

---

## Learner Personas

| Persona | Base Skill | Hint Demand (medium) | Best Debug Strategy |
|---|---|---|---|
| beginner | 0.15–0.22 | λ ≈ 2.5 | direct_hint (p=0.70) |
| intermediate | 0.45–0.58 | λ ≈ 1.2 | hypothesis_test (p=0.65) |
| advanced | 0.75–0.88 | λ ≈ 0.4 | hypothesis_test (p=0.85) |

---

## Configuration

All hyperparameters in `config.py`:

```python
REINFORCE_CONFIG = {
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "hidden_dim1": 64,
    "hidden_dim2": 32,
    "baseline_decay": 0.95,
    "entropy_coef": 0.01,
}
TRAINING_CONFIG = {
    "n_episodes": 500,
    "max_questions_per_episode": 8,
    "max_debug_attempts": 4,
    "hint_threshold": 1,
}
UCB_CONFIG = {
    "exploration_constant": 1.414,   # sqrt(2) — Lai-Robbins optimal
}
```

---

## Extending DebugMentor

- **Add questions**: append `Question(...)` objects to `_DB` in `tools/question_bank.py`
- **New debug strategy**: add name to `DEBUG_STRATEGIES` in `config.py` and prompts to `tools/hint_generator.py`
- **Swap RL algorithm**: `DebugCoachAgent(bandit_type="ucb")` uses UCB1; implement any class with `select_arm` / `update` / `get_arm_stats` / `arm_selection_counts` to plug in a new bandit
- **Real learner**: replace `LearnerSimulator.attempt_question` with a live API call — the RL loop is data-source agnostic

---

## Dependencies

```
torch>=2.1.0        # REINFORCE policy network
numpy>=1.26.0       # Thompson Sampling, UCB1
matplotlib>=3.8.0   # Learning curve plots
scipy>=1.11.0       # Statistical utilities
tqdm>=4.66.0        # Training progress bar
```

---

## Report

See [`report.md`](report.md) for the full technical report including:
- Mathematical formulation of all three RL algorithms
- System architecture analysis
- Multi-seed statistical results
- Ablation study analysis
- Ethical considerations
- Future work directions
