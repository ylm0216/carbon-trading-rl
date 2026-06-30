"""
Training script for Carbon Trading Green Finance RL.

Implements the paper's complete training pipeline:
  - Risk-adjusted PPO with Huber value loss 
  - Shared feature extractor 7→256→256→256
  - Sigmoid-bounded action means + Gaussian exploration noise
  - Entropy decay, action noise decay, convergence detection
  - Temporal train/test split: 2015-2020 train, 2021-2023 test 
  - Walk-forward validation with 5 folds 

Usage:
    python train_carbon.py --data ./eex_daily.csv
    python train_carbon.py --data ./eex_daily.csv --enterprise-data ./csmar_firms.csv --walk-forward
"""
from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CallbackList

from finrl.config import (
    CARBON_PPO_PARAMS,
    CARBON_SAC_PARAMS,
    CARBON_TD3_PARAMS,
    CARBON_MARKET_CONFIG,
    EXPLORATION_CONFIG,
    DATA_SPLIT_CONFIG,
    ENTERPRISE_TYPES,
)
from finrl.meta.env_carbon_trading.data_loader import (
    load_carbon_prices_from_csv,
    aggregate_to_quarterly,
    load_enterprise_data_from_csv,
)
from finrl.meta.env_carbon_trading.env_carbon_trading import CarbonTradingEnv
from finrl.meta.env_carbon_trading.shared_feature_extractor import SharedFeatureExtractor
from finrl.meta.env_carbon_trading.carbon_policy import CarbonTradingActorCriticPolicy
from finrl.agents.stablebaselines3.risk_adjusted_ppo import RiskAdjustedPPO
from finrl.agents.stablebaselines3.callbacks import (
    EntropyDecayCallback,
    GaussianNoiseCallback,
    ConvergenceCallback,
)

ALGOS = {
    "ppo": (RiskAdjustedPPO, CARBON_PPO_PARAMS),
    "sac": (SAC, CARBON_SAC_PARAMS),
    "td3": (TD3, CARBON_TD3_PARAMS),
}


def split_train_test(prices: np.ndarray, split_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Temporal split: 2015-2020 train (24Q), 2021-2023 test (12Q)."""
    n_total = len(prices)
    episode_len = split_cfg["episode_length"]
    if n_total < episode_len * 2:
        raise ValueError(f"Need at least {episode_len * 2} quarterly observations, got {n_total}")
    train_end = n_total * 2 // 3
    train_prices = prices[:train_end]
    test_prices = prices[train_end - episode_len:]
    print(f"\nData split ({split_cfg['train_start']}-{split_cfg['train_end']} train, "
          f"{split_cfg['test_start']}-{split_cfg['test_end']} test):")
    print(f"  Train: {len(train_prices)} quarters, Test: {len(test_prices)} quarters")
    return train_prices, test_prices


def make_env(prices, config, enterprise_params=None):
    ent = enterprise_params or {}
    def _init():
        return CarbonTradingEnv(
            carbon_prices=prices,
            enterprise_type=ent.get("enterprise_type", "high"),
            initial_capital=ent.get("initial_capital", config["initial_capital"]),
            initial_debt_ratio=ent.get("initial_debt_ratio", config["initial_debt_ratio"]),
            initial_emission=ent.get("initial_emission", config["initial_emission"]),
            initial_quota=ent.get("initial_quota",
                ent.get("initial_emission", config["initial_emission"]) * config["quota_intensity"]),
            volatility=config["volatility"],
            quota_intensity=config["quota_intensity"],
            green_return_rate=config["green_return_rate"],
            conventional_return_rate=config["conventional_return_rate"],
            carbon_benefit_coef=config["carbon_benefit_coef"],
            subsidy_coef=config["subsidy_coef"],
            penalty_coef=config["penalty_coef"],
            emission_reduction_efficiency=config["emission_reduction_efficiency"],
            max_debt_ratio=config["max_debt_ratio"],
            green_bond_rate=config["green_bond_rate"],
            risk_aversion_coef=config["risk_aversion_coef"],
            reward_scaling=config.get("reward_scaling", 1.0),
        )
    return _init


def train_single(train_prices, eval_prices, config, algo_name,
                 total_timesteps, seed, save_dir, enterprise_params=None):
    os.makedirs(save_dir, exist_ok=True)
    expl_cfg = EXPLORATION_CONFIG

    print("=" * 60)
    print(f"  Carbon Trading RL Training — {algo_name.upper()}")
    print(f"  Total timesteps: {total_timesteps:,}")
    print(f"  Train steps: {len(train_prices)},  Eval steps: {len(eval_prices)}")
    print("=" * 60)

    train_env = DummyVecEnv([make_env(train_prices, config, enterprise_params)])
    eval_env = DummyVecEnv([make_env(eval_prices, config, enterprise_params)])

    AlgoClass, algo_params = ALGOS[algo_name]

    # Network: Shared extractor 7→256→256→256, branches 128→128
    # Custom CarbonTradingActorCriticPolicy with sigmoid-bounded action means
    policy_kwargs = {
        "features_extractor_class": SharedFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": 256},
        "net_arch": dict(pi=[128, 128], vf=[128, 128]),
    }

    model_kwargs = {
        "policy": CarbonTradingActorCriticPolicy,
        "env": train_env,
        "verbose": 1,
        "seed": seed,
        "policy_kwargs": policy_kwargs,
        "tensorboard_log": os.path.join(save_dir, "tb_logs"),
        **algo_params,
    }

    if algo_name == "ppo":
        model_kwargs["risk_aversion_coef"] = config["risk_aversion_coef"]
        model_kwargs["risk_window"] = 20

    model = AlgoClass(**model_kwargs)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(save_dir, "best_model"),
        log_path=os.path.join(save_dir, "eval_logs"),
        eval_freq=max(total_timesteps // 50, 2048),
        n_eval_episodes=5,
        deterministic=True,
    )

    callbacks = [
        eval_callback,
        EntropyDecayCallback(
            initial_ent_coef=expl_cfg["ent_coef_initial"],
            decay_rate=expl_cfg["ent_coef_decay"],
            min_ent_coef=expl_cfg["ent_coef_min"],
        ),
        GaussianNoiseCallback(
            initial_std=expl_cfg["action_noise_initial_std"],
            decay_rate=expl_cfg["action_noise_decay"],
            min_std=expl_cfg["action_noise_min_std"],
        ),
        ConvergenceCallback(
            delta_threshold=expl_cfg["convergence_threshold"],
            stable_epochs=expl_cfg["convergence_stable_epochs"],
        ),
    ]

    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks),
        tb_log_name=algo_name,
    )

    final_path = os.path.join(save_dir, f"{algo_name}_final")
    model.save(final_path)
    print(f"Model saved to: {final_path}")
    return model


def run_walk_forward(prices, config, algo_name, total_timesteps, seed,
                     save_dir, enterprise_params=None, folds=5, step_quarters=4):
    """Walk-forward validation."""
    print("\n" + "=" * 60)
    print(f"  Walk-Forward Validation ({folds} folds, step={step_quarters}Q)")
    print("=" * 60)
    episode_len = config.get("episode_length", 24)
    min_train_len = episode_len * 2
    total_len = len(prices)
    results = []
    for fold in range(min(folds, (total_len - min_train_len) // step_quarters)):
        train_end = min_train_len + fold * step_quarters
        test_end = train_end + step_quarters
        train_prices = prices[:train_end]
        test_prices = prices[train_end - episode_len:test_end]
        fold_dir = os.path.join(save_dir, f"fold_{fold + 1}")
        print(f"\n--- Fold {fold + 1}/{folds}: "
              f"train [0:{train_end}], test [{train_end - episode_len}:{test_end}] ---")
        model = train_single(
            train_prices=train_prices, eval_prices=test_prices,
            config=config, algo_name=algo_name,
            total_timesteps=total_timesteps, seed=seed + fold * 100,
            save_dir=fold_dir, enterprise_params=enterprise_params,
        )
        results.append({"fold": fold + 1, "model": model, "dir": fold_dir})
    print(f"\nWalk-forward complete: {len(results)}/{folds} folds trained.")
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Train Carbon Trading RL Agent")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--price-col", type=str, default="price")
    parser.add_argument("--date-col", type=str, default="date")
    parser.add_argument("--volume-col", type=str, default=None)
    parser.add_argument("--enterprise-data", type=str, default=None)
    parser.add_argument("--algo", type=str, default="ppo", choices=list(ALGOS.keys()))
    parser.add_argument("--timesteps", type=int, default=1_024_000)
    parser.add_argument("--enterprise-type", type=str, default="high",
                        choices=["high", "medium", "low"])
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="./results_carbon")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = CARBON_MARKET_CONFIG
    split_cfg = DATA_SPLIT_CONFIG

    daily_prices = load_carbon_prices_from_csv(args.data, args.price_col, args.date_col)
    volumes = None
    if args.volume_col:
        df = pd.read_csv(args.data)
        volumes = df[args.volume_col].values
    quarterly_prices = aggregate_to_quarterly(daily_prices, volumes)

    ent_params = ENTERPRISE_TYPES.get(args.enterprise_type, ENTERPRISE_TYPES["high"])
    if args.enterprise_data:
        ent_df = load_enterprise_data_from_csv(args.enterprise_data)
        latest = ent_df.sort_values("year", ascending=False)
        ent_params.update({
            "initial_capital": float(latest["capital"].iloc[0]),
            "initial_debt_ratio": float(latest["debt_ratio"].iloc[0]),
            "initial_emission": float(latest["emission"].iloc[0]),
            "initial_quota": float(latest["quota"].iloc[0]),
        })
        if "financing_cost" in ent_df.columns:
            avg_cost = float(ent_df["financing_cost"].dropna().mean())
            config["green_bond_rate"] = avg_cost
            print(f"Financing cost calibrated from CSMAR: {avg_cost:.4f}")

    train_prices, test_prices = split_train_test(quarterly_prices, split_cfg)

    if args.walk_forward:
        run_walk_forward(
            prices=quarterly_prices, config=config, algo_name=args.algo,
            total_timesteps=args.timesteps, seed=args.seed, save_dir=args.save_dir,
            enterprise_params=ent_params,
            folds=split_cfg["walk_forward_folds"],
            step_quarters=split_cfg["walk_forward_step_quarters"],
        )
    else:
        train_single(
            train_prices=train_prices, eval_prices=test_prices,
            config=config, algo_name=args.algo,
            total_timesteps=args.timesteps, seed=args.seed,
            save_dir=args.save_dir, enterprise_params=ent_params,
        )

    print("\nTraining complete!")
