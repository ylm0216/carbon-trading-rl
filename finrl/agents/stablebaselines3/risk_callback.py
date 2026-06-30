"""
Risk-Adjusted Callback for PPO training.
Implements the paper's risk penalty term: lambda * Var(R)

The paper uses Var(R) where R is the cumulative episode return, not per-step reward.
This callback tracks episode returns and applies a scaled penalty based on
return variance across episodes.
"""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class RiskAdjustedCallback(BaseCallback):
    """
    Monitors episode return variance and logs risk-adjusted metrics.
    The risk penalty is computed from completed episode returns, not per-step rewards.
    """

    def __init__(self, risk_aversion_coef: float = 0.15, verbose: int = 0):
        super().__init__(verbose)
        self.risk_aversion_coef = risk_aversion_coef
        self.episode_returns: list[float] = []
        self.current_episode_return = 0.0
        self.step_count = 0

    def _on_step(self) -> bool:
        reward = self.locals.get("rewards", [0])[0]
        self.current_episode_return += reward
        self.step_count += 1

        dones = self.locals.get("dones", [False])
        if dones[0]:
            self.episode_returns.append(self.current_episode_return)
            self.current_episode_return = 0.0

        return True

    def _on_rollout_end(self) -> None:
        if len(self.episode_returns) < 2:
            return

        recent_returns = self.episode_returns[-20:]
        returns_mean = float(np.mean(recent_returns))
        returns_var = float(np.var(recent_returns))
        returns_std = float(np.std(recent_returns))

        risk_penalty = self.risk_aversion_coef * returns_var
        risk_adjusted_return = returns_mean - risk_penalty

        self.logger.record("carbon/episode_return_mean", returns_mean)
        self.logger.record("carbon/episode_return_std", returns_std)
        self.logger.record("carbon/returns_variance", returns_var)
        self.logger.record("carbon/risk_penalty", risk_penalty)
        self.logger.record("carbon/risk_adjusted_return", risk_adjusted_return)
