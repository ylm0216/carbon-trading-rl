"""
Configuration for Carbon Trading Green Finance RL.
Parameters are calibrated to the paper:
  "Reinforcement Learning for Dynamic Green Financing Decisions
   under Carbon Emission Trading Schemes"
"""
from __future__ import annotations

# ===== PPO Hyperparameters  =====
CARBON_PPO_PARAMS = {
    "n_steps": 2048,
    "ent_coef": 0.01,
    "learning_rate": 3e-4,
    "batch_size": 256,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "n_epochs": 10,
}

# ===== SAC Hyperparameters =====
CARBON_SAC_PARAMS = {
    "batch_size": 256,
    "buffer_size": 100000,
    "learning_rate": 3e-4,
    "learning_starts": 1000,
    "ent_coef": "auto",
    "gamma": 0.99,
}

# ===== TD3 Hyperparameters =====
CARBON_TD3_PARAMS = {
    "batch_size": 256,
    "buffer_size": 100000,
    "learning_rate": 3e-4,
    "gamma": 0.99,
}

# ===== Carbon Market Parameters  =====
CARBON_MARKET_CONFIG = {
    # Market
    "volatility": 0.42,
    "quota_intensity": 0.7,

    # Reward coefficients 
    "green_return_rate": 0.08,
    "conventional_return_rate": 0.04,
    "carbon_benefit_coef": 1.0,
    "subsidy_coef": 0.12,
    "penalty_coef": 1.5,
    "emission_reduction_efficiency": 0.08,

    # Debt capacity 
    "max_debt_ratio": 0.7,

    # Financing cost 
    "green_bond_rate": 0.04,

    # Enterprise initial state
    "initial_capital": 100.0,
    "initial_debt_ratio": 0.3,
    "initial_emission": 500.0,

    # Carbon price scenarios
    "carbon_price_low": 30.0,
    "carbon_price_medium": 55.0,
    "carbon_price_high": 80.0,

    # Risk adjustment
    "risk_aversion_coef": 0.15,

    # Replay buffer
    "replay_buffer_capacity": 20000,
    "steps_per_cycle": 2048,

    # Training schedule ( 500 iterations × 2048 steps)
    "total_timesteps": 1_024_000,

    # Reward scaling: raw reward returned unscaled; VecNormalize handles
    # running-std normalisation during training 
    "reward_scaling": 1.0,
}

# ===== Exploration & Convergence  =====
EXPLORATION_CONFIG = {
    "ent_coef_initial": 0.01,
    "ent_coef_decay": 0.995,
    "ent_coef_min": 0.0001,
    "action_noise_initial_std": 0.1,
    "action_noise_decay": 0.001,
    "action_noise_min_std": 0.001,
    "convergence_threshold": 0.01,
    "convergence_stable_epochs": 10,
}

# ===== Data Splitting  =====
DATA_SPLIT_CONFIG = {
    "train_start": 2015,
    "train_end": 2020,
    "test_start": 2021,
    "test_end": 2023,
    "quarters_per_year": 4,
    "episode_length": 24,
    "forward_simulation_steps": 200,
    "walk_forward_step_quarters": 4,
    "walk_forward_folds": 5,
}

# ===== Enterprise Types  =====
ENTERPRISE_TYPES = {
    "high": {
        "initial_emission": 500.0,
        "initial_capital": 100.0,
        "initial_debt_ratio": 0.30,
    },
    "medium": {
        "initial_emission": 200.0,
        "initial_capital": 70.0,
        "initial_debt_ratio": 0.35,
    },
    "low": {
        "initial_emission": 80.0,
        "initial_capital": 50.0,
        "initial_debt_ratio": 0.40,
    },
}

# ===== Robustness Test Parameters  =====
ROBUSTNESS_CONFIG = {
    "price_shock_magnitude": 0.30,
    "policy_change": {
        "from_quota_intensity": 0.7,
        "to_quota_intensity_tight": 0.5,
        "to_quota_intensity_loose": 0.9,
    },
    "observation_noise_std_ratio": 0.10,
}
