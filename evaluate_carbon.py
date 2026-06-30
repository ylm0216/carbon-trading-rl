"""
Evaluation script for Carbon Trading RL models.

Evaluates trained models across:
  1. Standard test-set evaluation with 50 independent runs
  2. Carbon price scenarios: low / medium / high
  3. Extended forward simulation via GBM
  4. Robustness testing: price shock, policy change, observation noise

Risk-adjusted return :
  "incorporates both the mean cumulative return and a downside risk penalty
   computed from the lower tail of the return distribution across 50
   independent evaluation runs"

Usage:
    python evaluate_carbon.py --data ./eex_daily.csv --model-dir ./results_carbon
    python evaluate_carbon.py --data ./data.csv --compare ppo sac td3 --robustness
"""
from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv

from finrl.config import (
    CARBON_MARKET_CONFIG,
    DATA_SPLIT_CONFIG,
    ROBUSTNESS_CONFIG,
    ENTERPRISE_TYPES,
)
from finrl.meta.env_carbon_trading.data_loader import (
    load_carbon_prices_from_csv,
    aggregate_to_quarterly,
    CarbonPriceSimulator,
)
from finrl.meta.env_carbon_trading.env_carbon_trading import CarbonTradingEnv


ALGOS = {"ppo": PPO, "sac": SAC, "td3": TD3}


def generate_scenario_prices(
    base_prices: np.ndarray,
    target_means: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Scale base prices to low/medium/high carbon price scenarios."""
    if target_means is None:
        target_means = {"low": 30.0, "medium": 55.0, "high": 80.0}
    base_mean = np.mean(base_prices)
    scenarios = {}
    for name, target in target_means.items():
        scaled = base_prices * (target / base_mean)
        scenarios[name] = np.clip(scaled, 5.0, 150.0)
    return scenarios


def compute_risk_adjusted_return(returns: np.ndarray,
                                 risk_aversion_coef: float = 0.15) -> float:
    """Mean cumulative return minus a downside risk penalty
    computed from the lower tail of the return distribution."""
    mean_return = float(np.mean(returns))
    lower_tail_threshold = float(np.percentile(returns, 25))
    lower_tail_mask = returns < lower_tail_threshold
    if np.any(lower_tail_mask):
        downside_risk = float(np.mean(returns[lower_tail_mask]))
    else:
        downside_risk = lower_tail_threshold
    return mean_return - risk_aversion_coef * abs(downside_risk)


def evaluate_model(model, env, num_episodes: int = 50) -> dict:
    """Run evaluation episodes and collect performance metrics."""
    all_rewards = []
    all_reductions = []
    all_green_ratios = []
    all_financing_costs = []

    for _ in range(num_episodes):
        obs = env.reset()
        episode_reward = 0.0
        done = False
        initial_emission = None

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_reward += float(reward[0]) if isinstance(reward, np.ndarray) else float(reward)

            if initial_emission is None:
                initial_emission = (
                    info[0].get("next_emission", 500.0)
                    + info[0].get("emission_reduction", 0.0)
                )
            all_green_ratios.append(float(action[0][2]))
            all_financing_costs.append(float(info[0].get("total_financing", 0.0)))

        all_rewards.append(episode_reward)
        final_emission = float(obs[0][4])
        reduction_rate = (
            (initial_emission - final_emission) / initial_emission * 100
            if initial_emission and initial_emission > 0 else 0.0
        )
        all_reductions.append(reduction_rate)

    rewards_arr = np.array(all_rewards)
    risk_adj_return = compute_risk_adjusted_return(rewards_arr)

    return {
        "cumulative_return": float(rewards_arr.sum()),
        "mean_return": float(rewards_arr.mean()),
        "std_return": float(rewards_arr.std()),
        "risk_adjusted_return": risk_adj_return,
        "carbon_reduction_pct": float(np.mean(all_reductions)),
        "avg_green_ratio": float(np.mean(all_green_ratios)),
        "financing_efficiency": float(np.sum(all_green_ratios))
        / (np.sum(all_financing_costs) + 1e-8),
    }


def evaluate_robustness(model, base_env_fn, robustness_cfg, num_episodes=5) -> dict:
    """Evaluate under three perturbation types."""
    rcfg = robustness_cfg
    shock_results = _test_price_shock(model, base_env_fn, rcfg, num_episodes)
    policy_tight = _test_policy_change(
        model, base_env_fn, rcfg, num_episodes,
        from_qi=0.7, to_qi=0.5,
    )
    policy_loose = _test_policy_change(
        model, base_env_fn, rcfg, num_episodes,
        from_qi=0.7, to_qi=0.9,
    )
    noise_results = _test_observation_noise(model, base_env_fn, rcfg, num_episodes)
    return {
        "price_shock": shock_results,
        "policy_change_tighten": policy_tight,
        "policy_change_loosen": policy_loose,
        "observation_noise": noise_results,
    }


def _test_price_shock(model, base_env_fn, rcfg, n):
    """±30% price shock."""
    rewards, reductions = [], []
    for _ in range(n):
        env = base_env_fn()
        obs = env.reset()
        ep_reward, shock_applied = 0.0, False
        initial_emission = None
        done = False
        while not done:
            if not shock_applied and env.current_step > 5:
                shock = 1.0 + rcfg["price_shock_magnitude"]
                env.carbon_prices[env.current_step:] *= shock
                env.carbon_prices = np.clip(env.carbon_prices, 5.0, 150.0)
                shock_applied = True
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += float(reward[0]) if isinstance(reward, np.ndarray) else float(reward)
            if initial_emission is None:
                initial_emission = (info[0].get("next_emission", 500.0)
                                    + info[0].get("emission_reduction", 0.0))
        rewards.append(ep_reward)
        final_emission = float(obs[0][4])
        reductions.append(
            (initial_emission - final_emission) / initial_emission * 100
            if initial_emission and initial_emission > 0 else 0.0)
    return {"mean_return": float(np.mean(rewards)),
            "std_return": float(np.std(rewards)),
            "carbon_reduction_pct": float(np.mean(reductions))}


def _test_policy_change(model, base_env_fn, rcfg, n,
                        from_qi=0.7, to_qi=0.5):
    """Quota intensity 0.7 → 0.5 (tighten) or 0.7 → 0.9 (loosen)."""
    rewards, reductions = [], []
    for _ in range(n):
        env = base_env_fn()
        env.quota_intensity = from_qi
        obs = env.reset()
        ep_reward, policy_changed = 0.0, False
        initial_emission = None
        done = False
        while not done:
            if not policy_changed and env.current_step > 5:
                env.quota_intensity = to_qi
                env.state[5] *= (to_qi / from_qi)
                policy_changed = True
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += float(reward[0]) if isinstance(reward, np.ndarray) else float(reward)
            if initial_emission is None:
                initial_emission = (info[0].get("next_emission", 500.0)
                                    + info[0].get("emission_reduction", 0.0))
        rewards.append(ep_reward)
        final_emission = float(obs[0][4])
        reductions.append(
            (initial_emission - final_emission) / initial_emission * 100
            if initial_emission and initial_emission > 0 else 0.0)
    return {"mean_return": float(np.mean(rewards)),
            "std_return": float(np.std(rewards)),
            "carbon_reduction_pct": float(np.mean(reductions))}


def _test_observation_noise(model, base_env_fn, rcfg, n):
    """10% Gaussian noise on state observations."""
    rewards, reductions = [], []
    noise_ratio = rcfg["observation_noise_std_ratio"]
    for _ in range(n):
        env = base_env_fn()
        obs = env.reset()
        ep_reward = 0.0
        initial_emission = None
        done = False
        while not done:
            noisy_obs = obs + np.random.normal(
                0, noise_ratio * np.abs(obs) + 1e-8, size=obs.shape)
            action, _ = model.predict(noisy_obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += float(reward[0]) if isinstance(reward, np.ndarray) else float(reward)
            if initial_emission is None:
                initial_emission = (info[0].get("next_emission", 500.0)
                                    + info[0].get("emission_reduction", 0.0))
        rewards.append(ep_reward)
        final_emission = float(obs[0][4])
        reductions.append(
            (initial_emission - final_emission) / initial_emission * 100
            if initial_emission and initial_emission > 0 else 0.0)
    return {"mean_return": float(np.mean(rewards)),
            "std_return": float(np.std(rewards)),
            "carbon_reduction_pct": float(np.mean(reductions))}


def run_forward_simulation(model, config, historical_prices,
                           target_steps=200, enterprise_type="high"):
    """Extended forward simulation via calibrated GBM."""
    sim = CarbonPriceSimulator.calibrate(historical_prices)
    forward_prices = sim.simulate(
        n_steps=target_steps, initial_price=float(historical_prices[-1]))
    skip_keys = ("decision_periods", "initial_emission", "initial_capital",
                 "initial_debt_ratio", "total_timesteps", "reward_scaling",
                 "steps_per_cycle", "replay_buffer_capacity")
    env_kwargs = {k: v for k, v in config.items() if k not in skip_keys}
    ent = ENTERPRISE_TYPES.get(enterprise_type, ENTERPRISE_TYPES["high"])
    env = DummyVecEnv([lambda: CarbonTradingEnv(
        carbon_prices=forward_prices, enterprise_type=enterprise_type,
        initial_capital=ent.get("initial_capital", config["initial_capital"]),
        initial_debt_ratio=ent.get("initial_debt_ratio", config["initial_debt_ratio"]),
        initial_emission=ent.get("initial_emission", config["initial_emission"]),
        **env_kwargs,)])
    metrics = evaluate_model(model, env, num_episodes=5)
    print(f"\nForward simulation ({target_steps} steps):")
    print(f"  Return: {metrics['mean_return']:.2f} +/- {metrics['std_return']:.2f}")
    print(f"  Carbon reduction: {metrics['carbon_reduction_pct']:.1f}%")
    return metrics


def compare_algorithms(model_dir, algo_names, config, test_prices,
                       enterprise_type="high", run_robustness=False):
    """Compare multiple algorithms on test-set data with 50 evaluation runs."""
    skip_keys = ("decision_periods", "initial_emission", "initial_capital",
                 "initial_debt_ratio", "total_timesteps", "reward_scaling",
                 "steps_per_cycle", "replay_buffer_capacity")
    env_kwargs = {k: v for k, v in config.items() if k not in skip_keys}
    ent = ENTERPRISE_TYPES.get(enterprise_type, ENTERPRISE_TYPES["high"])
    scenarios = generate_scenario_prices(test_prices)
    rows = []

    for algo_name in algo_names:
        model_path = os.path.join(model_dir, f"{algo_name}_final.zip")
        if not os.path.exists(model_path):
            print(f"  [SKIP] {algo_name}: model not found at {model_path}")
            continue
        print(f"\n{'='*50}")
        print(f"Evaluating {algo_name.upper()}")
        print(f"{'='*50}")

        AlgoClass = ALGOS[algo_name]
        model = AlgoClass.load(model_path)

        def env_fn(prices=test_prices):
            return CarbonTradingEnv(
                carbon_prices=prices, enterprise_type=enterprise_type,
                initial_capital=ent.get("initial_capital", config["initial_capital"]),
                initial_debt_ratio=ent.get("initial_debt_ratio", config["initial_debt_ratio"]),
                initial_emission=ent.get("initial_emission", config["initial_emission"]),
                **env_kwargs,
            )

        env = DummyVecEnv([lambda: env_fn()])
        metrics = evaluate_model(model, env, num_episodes=50)
        metrics["algorithm"] = algo_name.upper()

        print("  Scenario evaluation:")
        for name, prices in scenarios.items():
            scenario_env = DummyVecEnv([lambda p=prices: CarbonTradingEnv(
                carbon_prices=p, enterprise_type=enterprise_type,
                initial_capital=ent.get("initial_capital", config["initial_capital"]),
                initial_debt_ratio=ent.get("initial_debt_ratio", config["initial_debt_ratio"]),
                initial_emission=ent.get("initial_emission", config["initial_emission"]),
                **env_kwargs,)])
            sm = evaluate_model(model, scenario_env, num_episodes=5)
            print(f"    {name}: return={sm['mean_return']:.2f}, "
                  f"reduction={sm['carbon_reduction_pct']:.1f}%")

        if run_robustness:
            print("  Robustness testing:")
            robust = evaluate_robustness(
                model, lambda: env_fn(), ROBUSTNESS_CONFIG, num_episodes=5)
            for test_name, r in robust.items():
                if isinstance(r, dict) and "mean_return" in r:
                    print(f"    {test_name}: return={r['mean_return']:.2f} +/- {r['std_return']:.2f}")
            metrics["robustness"] = robust

        fwd = run_forward_simulation(
            model, config, test_prices,
            target_steps=DATA_SPLIT_CONFIG["forward_simulation_steps"],
            enterprise_type=enterprise_type,
        )
        metrics["forward_simulation"] = fwd
        rows.append(metrics)

        print(f"\n  Test-set Return: {metrics['mean_return']:.2f} +/- {metrics['std_return']:.2f}")
        print(f"  Risk-adjusted (downside): {metrics['risk_adjusted_return']:.2f}")
        print(f"  Carbon reduction: {metrics['carbon_reduction_pct']:.1f}%")

    if rows:
        df = pd.DataFrame(rows)
        print("\n" + "=" * 70)
        print("  Performance Comparison")
        print("=" * 70)
        cols = ["algorithm", "mean_return", "std_return",
                "risk_adjusted_return", "carbon_reduction_pct",
                "financing_efficiency"]
        print(df[cols].to_string(index=False))
        save_path = os.path.join(model_dir, "comparison_table.csv")
        df.to_csv(save_path, index=False)
        print(f"\nSaved to: {save_path}")
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Carbon Trading RL Models")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--price-col", type=str, default="price")
    parser.add_argument("--date-col", type=str, default="date")
    parser.add_argument("--model-dir", type=str, default="./results_carbon")
    parser.add_argument("--compare", nargs="+", default=["ppo", "sac", "td3"])
    parser.add_argument("--enterprise-type", type=str, default="high",
                        choices=["high", "medium", "low"])
    parser.add_argument("--robustness", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = CARBON_MARKET_CONFIG
    daily_prices = load_carbon_prices_from_csv(args.data, args.price_col, args.date_col)
    quarterly_prices = aggregate_to_quarterly(daily_prices)
    n_total = len(quarterly_prices)
    test_start = n_total * 2 // 3
    test_prices = quarterly_prices[test_start - DATA_SPLIT_CONFIG["episode_length"]:]
    compare_algorithms(
        model_dir=args.model_dir, algo_names=args.compare, config=config,
        test_prices=test_prices, enterprise_type=args.enterprise_type,
        run_robustness=args.robustness,
    )
