"""
REINFORCE (Monte-Carlo Policy Gradient) for the Interview Agent.

Update rule (per episode):
    θ ← θ + α · Σ_t ∇ log π(aₜ|sₜ) · (Gₜ − b)

where Gₜ = Σ_{k≥0} γᵏ rₜ₊ₖ  and  b is a running EMA baseline.
Entropy bonus added to the loss to prevent premature convergence.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical

from config import REINFORCE_CONFIG, STATE_DIM, ACTION_DIM


class PolicyNetwork(nn.Module):
    """Two-hidden-layer MLP: state → action probabilities (softmax output)."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden1: int = REINFORCE_CONFIG["hidden_dim1"],
        hidden2: int = REINFORCE_CONFIG["hidden_dim2"],
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)


class REINFORCEAgent:
    """
    Stateful REINFORCE agent.

    Call select_action() at each step to sample an action and buffer the
    log-prob.  Call store_reward() after observing the reward.  At episode
    end call update_policy() to perform one gradient step and flush buffers.
    """

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM):
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(
            self.policy.parameters(), lr=REINFORCE_CONFIG["learning_rate"]
        )
        self.gamma = REINFORCE_CONFIG["gamma"]
        self.entropy_coef = REINFORCE_CONFIG["entropy_coef"]
        self.baseline_decay = REINFORCE_CONFIG["baseline_decay"]
        self.grad_clip = REINFORCE_CONFIG["grad_clip"]

        # Exponential-moving-average baseline (reduces variance)
        self.baseline: float = 0.0

        # Per-episode trajectory buffers
        self._log_probs: list[torch.Tensor] = []
        self._rewards: list[float] = []
        self._entropies: list[torch.Tensor] = []

    # ── Interaction API ────────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray) -> tuple[int, float]:
        """
        Sample action from π(·|state).

        Returns (action_idx, log_prob_scalar).
        Internally buffers log_prob and entropy for the update step.
        """
        s = torch.FloatTensor(state).unsqueeze(0)
        probs = self.policy(s)
        dist = Categorical(probs)
        action = dist.sample()
        self._log_probs.append(dist.log_prob(action))
        self._entropies.append(dist.entropy())
        return action.item(), dist.log_prob(action).item()

    def store_reward(self, reward: float) -> None:
        self._rewards.append(reward)

    # ── Learning ───────────────────────────────────────────────────────────────

    def _compute_returns(self) -> torch.Tensor:
        """Discounted returns Gₜ for each timestep (forward pass in reverse)."""
        returns, G = [], 0.0
        for r in reversed(self._rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        return torch.tensor(returns, dtype=torch.float32)

    def update_policy(self) -> float:
        """
        Perform one REINFORCE gradient step over the buffered episode.
        Returns scalar loss value.
        """
        if not self._rewards:
            return 0.0

        returns = self._compute_returns()

        # Update EMA baseline
        self.baseline = (
            self.baseline_decay * self.baseline
            + (1 - self.baseline_decay) * returns[0].item()
        )

        # Advantage = return − baseline; normalise for stable gradients
        adv = returns - self.baseline
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Loss = −Σ log π(aₜ|sₜ)·Aₜ − β·H[π]
        loss_terms = [
            -lp * a - self.entropy_coef * ent
            for lp, a, ent in zip(self._log_probs, adv, self._entropies)
        ]
        loss = torch.stack(loss_terms).sum()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip)
        self.optimizer.step()

        # Flush episode buffers
        self._log_probs.clear()
        self._rewards.clear()
        self._entropies.clear()

        return loss.item()

    # ── Utilities ──────────────────────────────────────────────────────────────

    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        """Action probability distribution (no gradient, for logging)."""
        with torch.no_grad():
            probs = self.policy(torch.FloatTensor(state).unsqueeze(0))
        return probs.numpy().flatten()

    def save(self, path: str) -> None:
        torch.save(self.policy.state_dict(), path)

    def load(self, path: str) -> None:
        self.policy.load_state_dict(torch.load(path, weights_only=True))
