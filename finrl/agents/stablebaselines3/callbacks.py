"""
Training callbacks implementing exploration and convergence mechanisms.

Callbacks:
    EntropyDecayCallback    — entropy coefficient decay 0.995/epoch
    GaussianNoiseCallback   — action noise with exponential decay
    ConvergenceCallback     — convergence criterion via return change rate
"""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EntropyDecayCallback(BaseCallback):
    """
    Decays the entropy coefficient after each training epoch.

    
        L_total = L_CLIP+Risk + c_1·L_Critic + c_2·H(π)

    Initial entropy coefficient: 0.01
    Decay rate: 0.995 per epoch
    """

    def __init__(
        self,
        initial_ent_coef: float = 0.01,
        decay_rate: float = 0.995,
        min_ent_coef: float = 0.0001,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.ent_coef = initial_ent_coef
        self.decay_rate = decay_rate
        self.min_ent_coef = min_ent_coef

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        """Decay entropy after each training update (rollout end)."""
        if self.model is not None:
            current = self.model.ent_coef
            new_val = max(current * self.decay_rate, self.min_ent_coef)
            self.model.ent_coef = new_val
            self.logger.record("carbon/entropy_coef", new_val)


class GaussianNoiseCallback(BaseCallback):
    """
    Injects Gaussian noise into actions with exponential decay.

    
        a = π(s) + ε,  ε ~ N(0, σ_t²)
        σ_t = σ_0 · exp(−decay_rate · t)

    Implements smooth transition from exploration to exploitation.
    """

    def __init__(
        self,
        initial_std: float = 0.1,
        decay_rate: float = 0.001,
        min_std: float = 0.001,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.action_std = initial_std
        self.decay_rate = decay_rate
        self.min_std = min_std
        self._step_count = 0

    def _on_step(self) -> bool:
        self._step_count += 1

        # Decay noise standard deviation
        self.action_std = max(
            self.action_std * np.exp(-self.decay_rate),
            self.min_std,
        )
        # Push updated noise level to all env instances
        if self.model is not None:
            try:
                self.model.get_env().env_method("set_action_noise_std", self.action_std)
            except Exception:
                pass

        self.logger.record("carbon/action_noise_std", self.action_std)
        return True


class ConvergenceCallback(BaseCallback):
    """
    Monitors average return change rate for convergence detection.

    
        |R̄_t − R̄_{t-1}| / R̄_{t-1} < δ_threshold  for T_stable epochs

    Logs convergence status — training loop can check this to early-stop.
    """

    def __init__(
        self,
        delta_threshold: float = 0.01,
        stable_epochs: int = 10,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.delta_threshold = delta_threshold
        self.stable_epochs = stable_epochs
        self.episode_returns: list[float] = []
        self._current_ep_return = 0.0
        self.converged = False
        self._stable_count = 0
        self._prev_avg_return = None

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards", [0])
        self._current_ep_return += rewards[0]

        dones = self.locals.get("dones", [False])
        if dones[0]:
            self.episode_returns.append(float(self._current_ep_return))
            self._current_ep_return = 0.0
        return True

    def _on_rollout_end(self) -> None:
        """Check convergence criterion after each rollout."""
        if len(self.episode_returns) < 2:
            return

        current_mean = float(np.mean(self.episode_returns[-5:]))

        if self._prev_avg_return is not None and self._prev_avg_return > 0:
            change_rate = abs(current_mean - self._prev_avg_return) / self._prev_avg_return
            self.logger.record("carbon/return_change_rate", change_rate)

            if change_rate < self.delta_threshold:
                self._stable_count += 1
            else:
                self._stable_count = 0

            if self._stable_count >= self.stable_epochs:
                self.converged = True
                if self.verbose > 0:
                    print(f"\n[Convergence] Policy stabilised after {self._stable_count} "
                          f"epochs with change rate < {self.delta_threshold}")

        self._prev_avg_return = current_mean

    @property
    def has_converged(self) -> bool:
        return self.converged
