"""Simulator-independent FPO objective and variable-duration chunk GAE.

Reference: McAllister et al., Flow Matching Policy Gradients, arXiv:2507.21053.
The exponential CFM-loss ratio is a surrogate, not an exact likelihood ratio.
"""

from __future__ import annotations

import torch
from torch import nn


def clipped_flow_loss(new_loss, old_loss, advantage, clip_ratio=0.2, loss_scale=1.0):
    """Per-decision CFM losses have already been averaged over fixed MC draws."""
    if new_loss.ndim != 1 or new_loss.shape != old_loss.shape or new_loss.shape != advantage.shape:
        raise ValueError("FPO expects matching one-dimensional loss and advantage tensors")
    log_ratio = loss_scale * (old_loss.detach() - new_loss)
    if not torch.isfinite(log_ratio).all() or log_ratio.detach().abs().max() > 20:
        raise FloatingPointError("FPO log ratio exceeded 20 or is non-finite; reduce LR/loss_scale")
    ratio = log_ratio.exp()
    advantage = advantage.detach()
    objective = torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage
    )
    return -objective.mean(), {
        "ratio_mean": float(ratio.detach().mean()),
        "clip_fraction": float(((ratio.detach() - 1).abs() > clip_ratio).float().mean()),
        # This is only a proxy diagnostic; it is not the policy's true KL.
        "ratio_divergence_proxy": float((torch.expm1(log_ratio.detach()) - log_ratio.detach()).mean().clamp_min(0)),
    }


def chunk_gae(rewards, values, next_values, durations, terminated, truncated, valid,
              gamma=0.99, gae_lambda=0.95):
    """Inputs [decisions, envs]. Reward is discounted WITHIN each executed prefix.

    Gamma/lambda are per simulator control step. A truncated transition can
    bootstrap from its final state. Task deadlines are marked terminal by the
    collector, so those transitions have zero continuation value.
    """
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        discount = gamma ** durations[t]
        delta = rewards[t] + discount * (~terminated[t]) * next_values[t] - values[t]
        continuation = ~(terminated[t] | truncated[t])
        carry = delta + discount * (gae_lambda ** durations[t]) * continuation * carry
        carry = torch.where(valid[t], carry, torch.zeros_like(carry))
        advantages[t] = carry
    return advantages, advantages + values


class ValueCritic(nn.Module):
    """Privileged-state critic. Its extra state is never passed to the actor."""

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1),
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)
