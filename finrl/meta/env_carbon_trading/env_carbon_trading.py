"""
Carbon Trading Environment for Green Financing Decisions.

Implements the MDP framework :

    State (7-dim):  [c_t, σ_t, k_t, d_t, e_t, q_t, r_cost]
    Action (3-dim): [f_t, τ_t, g_t]  — all in [0, 1]

    Reward (4 components, ):
        R(s, a) = R_net + R_carbon + R_subsidy − R_penalty
        where:
          R_net    = r_g·f·k·g + r_c·f·k·(1−g) − r_cost·f·k·τ
          R_carbon = α·c·E_reduce   (emission reduction value via carbon price)
          R_subsidy= β·c·E_reduce   (policy incentive)
          R_penalty= γ·c·max(0, e'−q)  (quota excess penalty)

    Debt constraint :
        f_t ≤ (d_max − d_t)·k_t

    Risk penalty :
        −λ·Var(R_recent)  applied at episode end

    The raw reward is returned unscaled; training-time normalisation is
    handled externally via a running-std wrapper .
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv


class CarbonTradingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        carbon_prices: np.ndarray,
        # Enterprise parameters
        enterprise_type: str = "high",
        initial_capital: float = 100.0,
        initial_debt_ratio: float = 0.3,
        initial_emission: float = 500.0,
        initial_quota: float | None = None,
        # Market parameters
        volatility: float = 0.42,
        quota_intensity: float = 0.7,
        # Reward function coefficients 
        green_return_rate: float = 0.08,
        conventional_return_rate: float = 0.04,
        carbon_benefit_coef: float = 1.0,
        subsidy_coef: float = 0.12,
        penalty_coef: float = 1.5,
        emission_reduction_efficiency: float = 0.08,
        # Debt capacity 
        max_debt_ratio: float = 0.7,
        # Financing cost calibration 
        green_bond_rate: float = 0.04,
        # Risk adjustment 
        risk_aversion_coef: float = 0.15,
        # Environment
        reward_scaling: float = 1.0,
        quarterly_quota_decay: float = 0.98,
        print_verbosity: int = 50,
        **kwargs,
    ):
        super().__init__()

        self.carbon_prices = carbon_prices
        self.max_steps = len(carbon_prices) - 1
        self.enterprise_type = enterprise_type
        self.initial_capital = initial_capital
        self.initial_debt_ratio = initial_debt_ratio
        self.initial_emission_val = initial_emission
        self.initial_quota_val = (
            initial_quota if initial_quota is not None
            else initial_emission * quota_intensity
        )
        self.base_volatility = volatility
        self.quota_intensity = quota_intensity

        self.r_g = green_return_rate
        self.r_c = conventional_return_rate
        self.alpha = carbon_benefit_coef
        self.subsidy_coef = subsidy_coef
        self.penalty_coef = penalty_coef
        self.eta = emission_reduction_efficiency
        self.d_max = max_debt_ratio
        self.green_bond_rate = green_bond_rate

        self.risk_aversion_coef = risk_aversion_coef
        self._episode_returns: list[float] = []
        self._current_ep_return: float = 0.0
        self._risk_window: int = 20

        self.reward_scaling = reward_scaling
        self.quarterly_quota_decay = quarterly_quota_decay
        self.print_verbosity = print_verbosity

        self.action_noise_std: float = 0.1

        self.observation_space = spaces.Box(
            low=np.array([5.0, 0.05, 10.0, 0.0, 0.0, 0.0, 0.03], dtype=np.float32),
            high=np.array([150.0, 1.0, 1000.0, 0.7, 1000.0, 1000.0, 0.15], dtype=np.float32),
        )
        self.action_space = spaces.Box(
            low=np.zeros(3, dtype=np.float32),
            high=np.ones(3, dtype=np.float32),
        )

        self.episode = 0
        self.rewards_memory: list[float] = []
        self.actions_memory: list[np.ndarray] = []
        self.state_memory: list[np.ndarray] = []
        self.asset_memory: list[float] = []
        self.debt_constraint_memory: list[tuple[float, float]] = []

        self.state = np.zeros(7, dtype=np.float32)
        self.current_step = 0
        self.terminal = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.terminal = False

        self.state = np.array([
            self.carbon_prices[0],
            self.base_volatility,
            self.initial_capital,
            self.initial_debt_ratio,
            self.initial_emission_val,
            self.initial_quota_val,
            self.green_bond_rate,
        ], dtype=np.float32)

        self.rewards_memory = []
        self.actions_memory = []
        self.state_memory = [self.state.copy()]
        self.asset_memory = [self.initial_capital]
        self.debt_constraint_memory = []
        self._current_ep_return = 0.0
        self.episode += 1

        return self.state.copy(), {}

    def step(self, action: np.ndarray):
        action = np.clip(action, 0.0, 1.0)

        if self.action_noise_std > 0:
            noise = np.random.normal(0, self.action_noise_std, size=action.shape)
            action = np.clip(action + noise, 0.0, 1.0)

        raw_reward, info = self._compute_reward(action)
        self._update_state(action, info)

        self.current_step += 1
        self.terminal = self.current_step >= self.max_steps

        self._current_ep_return += raw_reward

        # Risk penalty at episode end: −λ·Var(R_recent)  
        risk_penalty = 0.0
        if self.terminal:
            if len(self._episode_returns) >= 2:
                recent = self._episode_returns[-self._risk_window:]
                returns_var = float(np.var(recent))
                risk_penalty = self.risk_aversion_coef * returns_var
            self._episode_returns.append(float(self._current_ep_return))
            raw_reward -= risk_penalty

        self.rewards_memory.append(raw_reward)
        self.actions_memory.append(action.copy())
        self.state_memory.append(self.state.copy())
        self.asset_memory.append(float(self.state[2]))

        scaled_reward = raw_reward * self.reward_scaling

        if self.terminal and self.episode % self.print_verbosity == 0:
            print(
                f"Episode {self.episode} | "
                f"Total reward: {sum(self.rewards_memory):.2f} | "
                f"Risk penalty: {risk_penalty:.4f} | "
                f"Final capital: {self.state[2]:.2f} | "
                f"Final emission: {self.state[4]:.2f} | "
                f"Final debt: {self.state[3]:.3f}"
            )

        return self.state.copy(), scaled_reward, self.terminal, False, info

    def _compute_reward(self, action: np.ndarray) -> tuple[float, dict]:
        financing_scale, timing, green_ratio = action

        carbon_price = self.state[0]
        capital = self.state[2]
        debt_ratio = self.state[3]
        emission = self.state[4]
        quota = self.state[5]
        r_cost = self.state[6]

        # Debt capacity constraint : f_t ≤ (d_max − d_t)·k_t
        # total_financing = f_t · k_t  (without extraneous scaling factor)
        max_allowed_financing = max(0.0, (self.d_max - debt_ratio) * capital)
        raw_financing = financing_scale * capital
        total_financing = min(raw_financing, max_allowed_financing)
        constraint_active = raw_financing > max_allowed_financing

        green_investment = total_financing * green_ratio
        conventional_investment = total_financing * (1.0 - green_ratio)

        # R_net = r_g·f·k·g + r_c·f·k·(1−g) − r_cost·f·k·τ  
        green_return = green_investment * self.r_g
        conventional_return = conventional_investment * self.r_c
        financing_cost_paid = total_financing * r_cost * timing
        r_net = green_return + conventional_return - financing_cost_paid

        # E_reduce = η · g_t · I_t   
        emission_reduction = self.eta * green_investment

        # R_carbon = α · c_t · E_reduce
        r_carbon = self.alpha * emission_reduction * carbon_price

        # R_subsidy = β · c_t · E_reduce
        r_subsidy = self.subsidy_coef * emission_reduction * carbon_price

        # R_penalty = γ · c_t · max(0, e_t − E_reduce − q_t)
        next_emission = emission - emission_reduction
        excess = max(0.0, next_emission - quota)
        r_penalty = self.penalty_coef * excess * carbon_price

        # Total reward 
        reward = r_net + r_carbon + r_subsidy - r_penalty

        self.debt_constraint_memory.append((raw_financing, max_allowed_financing))

        info = {
            "r_net": r_net,
            "r_carbon": r_carbon,
            "r_subsidy": r_subsidy,
            "r_penalty": r_penalty,
            "green_return": green_return,
            "conventional_return": conventional_return,
            "financing_cost_paid": financing_cost_paid,
            "emission_reduction": emission_reduction,
            "green_investment": green_investment,
            "conventional_investment": conventional_investment,
            "total_financing": total_financing,
            "raw_financing": raw_financing,
            "max_allowed_financing": max_allowed_financing,
            "constraint_active": constraint_active,
            "next_emission": max(next_emission, 0.0),
            "excess": excess,
        }
        return reward, info

    def _update_state(self, action: np.ndarray, info: dict):
        if self.current_step < len(self.carbon_prices) - 1:
            new_price = self.carbon_prices[self.current_step + 1]
        else:
            new_price = self.state[0]
        new_price = np.clip(new_price, 5.0, 150.0)

        new_volatility = self._estimate_volatility()

        capital = self.state[2]
        operating_cf = capital * 0.02
        debt_amortisation = info["total_financing"] * 0.01
        new_capital = capital + operating_cf + info["r_net"] - debt_amortisation
        new_capital = max(new_capital, 10.0)

        existing_debt = self.state[3] * capital
        new_debt_issued = info["total_financing"] * 0.3
        new_debt_ratio = min(
            (existing_debt + new_debt_issued) / (new_capital + 1e-8),
            self.d_max,
        )

        new_emission = max(info["next_emission"], 0.0)

        new_quota = self.state[5]
        if self.current_step > 0 and self.current_step % 4 == 0:
            new_quota *= self.quarterly_quota_decay

        risk_premium = new_debt_ratio * 0.03
        market_premium = new_volatility * 0.02
        new_financing_cost = min(
            self.green_bond_rate + risk_premium + market_premium, 0.15,
        )

        self.state = np.array([
            new_price, new_volatility, new_capital, new_debt_ratio,
            new_emission, new_quota, new_financing_cost,
        ], dtype=np.float32)

    def _estimate_volatility(self, window: int = 4) -> float:
        if self.current_step < window:
            return self.base_volatility
        prices = self.carbon_prices[
            max(0, self.current_step - window):self.current_step + 1
        ]
        if len(prices) < 2:
            return self.base_volatility
        log_returns = np.diff(np.log(prices + 1e-8))
        vol = float(np.std(log_returns) * np.sqrt(4))
        return np.clip(vol, 0.05, 1.0)

    def render(self, mode="human"):
        print(
            f"Step {self.current_step}: price={self.state[0]:.2f}, "
            f"capital={self.state[2]:.2f}, emission={self.state[4]:.2f}, "
            f"debt={self.state[3]:.3f}"
        )
        return self.state

    def set_action_noise_std(self, value: float):
        self.action_noise_std = max(value, 0.0)

    def get_sb_env(self):
        e = DummyVecEnv([lambda: self])
        obs = e.reset()
        return e, obs

    def save_asset_memory(self):
        import pandas as pd
        return pd.DataFrame({
            "step": range(len(self.asset_memory)),
            "capital": self.asset_memory,
        })

    def save_action_memory(self):
        import pandas as pd
        if not self.actions_memory:
            return pd.DataFrame()
        arr = np.array(self.actions_memory)
        return pd.DataFrame(arr, columns=["financing_scale", "timing", "green_ratio"])
