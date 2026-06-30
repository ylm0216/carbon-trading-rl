"""
Carbon market data loader and forward simulation.

Implements the hybrid data design :
  - Training / test evaluation: historically replayed quarterly carbon prices from
    a user-provided CSV (e.g., EEX data aggregated to quarterly frequency).
  - Extended forward simulation & robustness analysis: Geometric Brownian Motion
    calibrated via maximum likelihood from historical data.

Also loads CSMAR enterprise characteristic data .

Usage:
    from finrl.meta.env_carbon_trading.data_loader import (
        load_carbon_prices_from_csv,
        aggregate_to_quarterly,
        load_enterprise_data_from_csv,
        CarbonPriceSimulator,
    )

    # Load & aggregate daily EEX data
    daily = load_carbon_prices_from_csv("./eex_daily.csv", price_col="price", date_col="date")
    quarterly = aggregate_to_quarterly(daily)

    # Load CSMAR enterprise data
    firms = load_enterprise_data_from_csv("./csmar_firms.csv")

    # Forward simulation for robustness
    sim = CarbonPriceSimulator(drift=0.05, sigma=0.42, seed=42)
    forward_prices = sim.simulate(n_steps=200, initial_price=quarterly[-1])
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd


# =========================================================================
# CSV data loading
# =========================================================================

def load_carbon_prices_from_csv(
    filepath: str,
    price_col: str = "price",
    date_col: str | None = None,
) -> np.ndarray:
    """Load daily carbon price time series from a CSV file.

    Expected CSV format:
        date,price,volume,...
        2015-01-01,15.32,5000,...
        2015-01-02,15.45,4500,...

    Args:
        filepath: Path to the CSV file.
        price_col: Column name for carbon prices.
        date_col: Optional date column name for chronological sorting.

    Returns:
        1D float32 array of daily carbon prices.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    df = pd.read_csv(filepath)

    if price_col not in df.columns:
        raise ValueError(
            f"Column '{price_col}' not found. Available: {df.columns.tolist()}"
        )

    if date_col is not None and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)

    prices = df[price_col].values.astype(np.float32)
    prices = prices[~np.isnan(prices)]
    prices = prices[prices > 0]

    print(f"Loaded {len(prices)} carbon price records from {filepath}")
    print(f"  Price range: [{prices.min():.2f}, {prices.max():.2f}]")
    print(f"  Mean price:  {prices.mean():.2f}")

    return prices


def aggregate_to_quarterly(
    daily_prices: np.ndarray,
    daily_volumes: np.ndarray | None = None,
    trading_days_per_year: int = 252,
) -> np.ndarray:
    """Aggregate daily carbon prices to quarterly frequency.

    "Daily carbon prices are aggregated to quarterly frequency
    by computing the volume-weighted average price within each calendar quarter."

    When volumes are unavailable, uses the simple average price per quarter
    (approximating equal-volume days, which is standard for EEX data).

    Args:
        daily_prices: 1D array of daily carbon prices.
        daily_volumes: 1D array of daily trading volumes (optional).
        trading_days_per_year: Number of trading days per year (default 252).

    Returns:
        1D float32 array of quarterly carbon prices.
    """
    days_per_quarter = trading_days_per_year // 4  # 63 days

    n_full_quarters = len(daily_prices) // days_per_quarter
    quarterly = np.zeros(n_full_quarters, dtype=np.float32)

    for q in range(n_full_quarters):
        start = q * days_per_quarter
        end = (q + 1) * days_per_quarter
        if daily_volumes is not None:
            vols = daily_volumes[start:end]
            prices = daily_prices[start:end]
            quarterly[q] = float(np.average(prices, weights=vols))
        else:
            quarterly[q] = float(np.mean(daily_prices[start:end]))

    print(f"Aggregated {len(daily_prices)} daily prices → {len(quarterly)} quarterly prices")
    print(f"  Quarterly range: [{quarterly.min():.2f}, {quarterly.max():.2f}]")
    print(f"  Quarterly mean:  {quarterly.mean():.2f}")

    return quarterly


def load_enterprise_data_from_csv(
    filepath: str,
) -> pd.DataFrame:
    """Load enterprise characteristic data from a CSV file.

    Expected CSV format (one row per enterprise-year observation):
        firm_id, year, capital, debt_ratio, emission, quota, financing_cost, ...

    This matches the CSMAR database structure .

    Args:
        filepath: Path to the CSMAR enterprise data CSV.

    Returns:
        DataFrame with enterprise financial and environmental characteristics.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    df = pd.read_csv(filepath)
    print(f"Loaded enterprise data: {len(df)} observations from {filepath}")
    return df


# =========================================================================
# Geometric Brownian Motion — forward simulation & robustness only
# =========================================================================

class CarbonPriceSimulator:
    """Geometric Brownian Motion model for carbon price evolution.

    "The geometric Brownian motion specification
        dc_t = μ·c_t·dt + σ·c_t·dW_t
    serves as the generative model exclusively for the extended forward
    simulation episodes and the robustness analysis."

    Parameters μ (drift) and σ (diffusion) are calibrated via maximum
    likelihood estimation from historical EEX price series.
    """

    def __init__(
        self,
        drift: float = 0.05,
        sigma: float = 0.42,
        price_min: float = 5.0,
        price_max: float = 150.0,
        seed: int = 42,
    ):
        self.drift = drift         # μ
        self.sigma = sigma         # σ
        self.price_min = price_min
        self.price_max = price_max
        self.rng = np.random.default_rng(seed)

    @classmethod
    def calibrate(cls, prices: np.ndarray, seed: int = 42) -> "CarbonPriceSimulator":
        """Maximum likelihood calibration from historical price series.

        Estimates μ and σ from a series of (quarterly) prices by computing
        log-returns and their moments.

        Args:
            prices: 1D array of historical prices.
            seed: Random seed for reproducibility.

        Returns:
            Calibrated CarbonPriceSimulator instance.
        """
        log_returns = np.diff(np.log(prices + 1e-8))
        N = len(log_returns)
        dl = 1.0  # quarterly step

        sigma_hat = float(np.std(log_returns) / np.sqrt(dl))
        mu_hat = float(np.mean(log_returns) / dl + 0.5 * sigma_hat ** 2)

        print(f"GBM calibrated from {N+1} price observations:")
        print(f"  μ (drift) = {mu_hat:.6f}")
        print(f"  σ (sigma) = {sigma_hat:.4f}")

        return cls(drift=mu_hat, sigma=sigma_hat, seed=seed)

    def simulate(
        self,
        n_steps: int,
        initial_price: float,
        dt: float = 1.0,
    ) -> np.ndarray:
        """Generate a forward price trajectory using GBM.

        Args:
            n_steps: Number of steps to simulate.
            initial_price: Starting price.
            dt: Time step size (1.0 = one quarter).

        Returns:
            1D float32 array of simulated prices.
        """
        prices = np.zeros(n_steps, dtype=np.float32)
        prices[0] = initial_price

        for t in range(1, n_steps):
            dW = self.rng.normal(0, np.sqrt(dt))
            prices[t] = prices[t - 1] * np.exp(
                (self.drift - 0.5 * self.sigma ** 2) * dt
                + self.sigma * dW
            )

        return np.clip(prices, self.price_min, self.price_max).astype(np.float32)

    def apply_price_shock(
        self,
        prices: np.ndarray,
        shock_magnitude: float = 0.30,
        shock_step: int | None = None,
    ) -> np.ndarray:
        """Apply an exogenous multiplicative price shock for robustness testing.

        "The 30% carbon price shock in the robustness test is
        implemented as an exogenous multiplicative perturbation applied to the
        GBM-generated trajectory at a randomly selected time step."
        """
        if shock_step is None:
            shock_step = self.rng.integers(0, len(prices))

        shocked = prices.copy()
        shocked[shock_step:] *= (1.0 + shock_magnitude)
        return np.clip(shocked, self.price_min, self.price_max).astype(np.float32)
