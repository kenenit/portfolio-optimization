"""
data_loader.py

Handles fetching historical price data from YFinance for GMF's three
target assets (TSLA, BND, SPY), and basic cleaning so downstream
notebooks/scripts always work with a tidy, gap-free DataFrame.
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_TICKERS = ["TSLA", "BND", "SPY"]
DEFAULT_START = "2015-01-01"
DEFAULT_END = "2026-06-30"


def fetch_price_data(
    tickers: Iterable[str] = DEFAULT_TICKERS,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    save_dir: str | None = "data/raw",
) -> dict[str, pd.DataFrame]:
    """
    Download OHLCV data for each ticker from YFinance.

    Parameters
    ----------
    tickers : iterable of str
        Ticker symbols to download, e.g. ["TSLA", "BND", "SPY"].
    start, end : str
        Date range in "YYYY-MM-DD" format.
    save_dir : str or None
        If given, each ticker's raw data is saved as a CSV there.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of ticker -> DataFrame with columns
        [Open, High, Low, Close, Adj Close, Volume], indexed by Date.
    """
    data = {}
    for ticker in tickers:
        df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)

        if df.empty:
            raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol or date range.")

        # yfinance sometimes returns MultiIndex columns when downloading
        # a single ticker with certain versions - flatten if necessary.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.index.name = "Date"
        data[ticker] = df

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            df.to_csv(os.path.join(save_dir, f"{ticker}.csv"))

    return data


def combine_adj_close(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine the 'Adj Close' series of each ticker into a single wide
    DataFrame, aligned on Date. This is the main structure used for
    returns, correlation, and covariance calculations.
    """
    combined = pd.DataFrame({ticker: df["Adj Close"] for ticker, df in data.items()})
    combined = combined.sort_index()
    return combined


def clean_price_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean a wide price DataFrame (columns = tickers, index = Date):
      - Ensure a continuous business-day index (reindex to business days)
      - Forward-fill, then back-fill, any resulting gaps
        (forward-fill is standard for prices: a missing trading day
         means "market closed / no new info", so carry the last price
         forward rather than interpolate or drop it)
      - Ensure float dtype throughout
    """
    df = df.copy()
    full_index = pd.bdate_range(start=df.index.min(), end=df.index.max())
    df = df.reindex(full_index)
    df.index.name = "Date"

    n_missing_before = df.isna().sum().sum()

    df = df.ffill().bfill()
    df = df.astype(float)

    n_missing_after = df.isna().sum().sum()
    print(f"[clean_price_data] Missing values before: {n_missing_before}, after: {n_missing_after}")

    return df


def compute_daily_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """Simple (percentage) daily returns from a wide price DataFrame."""
    return price_df.pct_change().dropna()


def compute_log_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """Log daily returns - additive over time, often preferred for modeling."""
    return np.log(price_df / price_df.shift(1)).dropna()
