"""
risk_metrics.py

Foundational risk metrics used in Task 1 and referenced again in
Task 4/5: rolling volatility, historical Value at Risk (VaR), and
the Sharpe Ratio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def rolling_volatility(returns: pd.Series, window: int = 30) -> pd.Series:
    """Rolling standard deviation of daily returns (a common volatility proxy)."""
    return returns.rolling(window=window).std()


def historical_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
    """
    Historical (non-parametric) Value at Risk.

    Interpretation: at the given confidence level, the portfolio/asset
    is not expected to lose more than VaR in a single day, based purely
    on the empirical distribution of past returns.

    Returned as a POSITIVE number representing a loss magnitude
    (e.g., 0.032 means a 3.2% one-day loss at that confidence level).
    """
    returns = returns.dropna()
    var_quantile = 1 - confidence_level
    var = -np.percentile(returns, var_quantile * 100)
    return var


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """
    Annualized Sharpe Ratio from a series of daily returns.

    risk_free_rate is annualized (e.g., 0.04 for 4%); it is converted
    to a daily rate internally before computing excess returns.
    """
    returns = returns.dropna()
    daily_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess_returns = returns - daily_rf

    mean_excess = excess_returns.mean()
    std_excess = excess_returns.std()

    if std_excess == 0:
        return np.nan

    return (mean_excess / std_excess) * np.sqrt(periods_per_year)


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized return from daily simple returns, geometric compounding."""
    returns = returns.dropna()
    cumulative = (1 + returns).prod()
    n_periods = len(returns)
    if n_periods == 0:
        return np.nan
    return cumulative ** (periods_per_year / n_periods) - 1


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized volatility (std dev) from daily returns."""
    return returns.dropna().std() * np.sqrt(periods_per_year)


def max_drawdown(cumulative_returns: pd.Series) -> float:
    """
    Maximum drawdown from a cumulative returns series (e.g., (1+r).cumprod()).
    Returned as a negative number, e.g. -0.35 means a 35% peak-to-trough decline.
    """
    running_max = cumulative_returns.cummax()
    drawdown = (cumulative_returns - running_max) / running_max
    return drawdown.min()


def risk_summary_table(returns_dict: dict[str, pd.Series], confidence_level: float = 0.95) -> pd.DataFrame:
    """
    Build a summary table of annualized return, annualized volatility,
    Sharpe Ratio, and historical VaR for each asset in returns_dict.
    """
    rows = []
    for name, r in returns_dict.items():
        rows.append(
            {
                "Asset": name,
                "Annualized Return": annualized_return(r),
                "Annualized Volatility": annualized_volatility(r),
                "Sharpe Ratio": sharpe_ratio(r),
                f"VaR ({int(confidence_level*100)}%, 1-day)": historical_var(r, confidence_level),
            }
        )
    return pd.DataFrame(rows).set_index("Asset")
