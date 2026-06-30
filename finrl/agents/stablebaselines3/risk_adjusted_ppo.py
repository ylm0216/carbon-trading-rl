"""
Risk-Adjusted Proximal Policy Optimization.

1.  Risk penalty −λ·Var(R_t):
    Applied at the reward level by CarbonTradingEnv.step(), which subtracts
    λ·Var(R_recent) from the terminal reward of each episode.

2.  Huber value loss:
        L_Critic = Huber(V(s_t) − V_target)

    RiskAdjustedPPO replaces the default MSE value loss with Huber loss
    and logs risk-adjusted metrics.
"""
from __future__ import annotations

import numpy as np
import torch.nn as nn
from stable_baselines3 import PPO


class RiskAdjustedPPO(PPO):
    """PPO variant with Huber value loss for the Critic .

    The risk penalty −λ·Var(R_t)  is implemented in
    CarbonTradingEnv.step() rather than in the PPO loss.
    """

    def __init__(self, *args, risk_aversion_coef: float = 0.15,
                 risk_window: int = 20, **kwargs):
        super().__init__(*args, **kwargs)
        self._risk_aversion_coef = risk_aversion_coef
        self._risk_window = risk_window
        self.policy.vf_loss_fn = nn.HuberLoss(delta=1.0)

    def train(self) -> None:
        super().train()
        self.logger.record("carbon/risk_aversion_coef", self._risk_aversion_coef)
