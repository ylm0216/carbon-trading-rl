"""
Shared feature extraction layer for Actor-Critic networks.

Input (7) → FC 256 (ReLU) → FC 256 (ReLU) → FC 256 (ReLU) → shared features (256)

The Actor and Critic branches share these 3 fully-connected layers,
achieving parameter-efficient representation learning.
"""
from __future__ import annotations

import gymnasium as gym
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class SharedFeatureExtractor(BaseFeaturesExtractor):
    """
    Three-layer shared feature extractor for the carbon trading environment.

    Input (7-dim state) → FC 256 (ReLU) → FC 256 (ReLU) → FC 256 (ReLU) → output (256-dim)
    """

    def __init__(self, observation_space: gym.Space, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        input_dim = observation_space.shape[0]  # 7

        self.shared_net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

    def forward(self, observations):
        return self.shared_net(observations)
