"""
Custom Actor-Critic policy with sigmoid-activated action means.

  - Financing scale (f)    → Sigmoid → [0, 1]
  - Timing decision (τ)    → Sigmoid → [0, 1]
  - Green investment (g)   → Sigmoid → [0, 1]

The shared feature extractor (7→256→256→256) feeds separate 128→128 branches
for Actor (π) and Critic (V).
"""
from __future__ import annotations

import torch as th
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import DiagGaussianDistribution


class SigmoidGaussianDistribution(DiagGaussianDistribution):
    """Gaussian distribution whose mean is forced through a sigmoid so that
    sampled actions naturally stay within [0, 1]."""

    def proba_distribution_net(self, latent_dim: int, log_std_init: float = 0.0):
        mean_actions = nn.Linear(latent_dim, self.action_dim)
        log_std = nn.Parameter(th.ones(self.action_dim) * log_std_init,
                               requires_grad=True)
        return mean_actions, log_std

    def proba_distribution(self, mean_actions: th.Tensor, log_std: th.Tensor):
        self.distribution = th.distributions.Normal(
            th.sigmoid(mean_actions),
            th.exp(th.clamp(log_std, -20, 2)),
        )
        return self


class CarbonTradingActorCriticPolicy(ActorCriticPolicy):
    """Actor-Critic policy using SigmoidGaussianDistribution for the Actor
    head."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("action_distribution_class",
                          SigmoidGaussianDistribution)
        super().__init__(*args, **kwargs)
