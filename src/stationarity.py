"""
stationarity.py

Augmented Dickey-Fuller (ADF) testing utilities.

Why this matters: ARIMA assumes the series being modeled is stationary
(constant mean/variance over time, no trend). Raw stock prices are
almost always non-stationary (they trend), while daily returns are
usually stationary. The ADF test's null hypothesis (H0) is that the
series HAS a unit root (i.e., is non-stationary). If the p-value is
below our significance level (typically 0.05), we reject H0 and
conclude the series is stationary.
"""

from __future__ import annotations

import pandas as pd
from statsmodels.tsa.stattools import adfuller


def adf_test(series: pd.Series, name: str = "", significance: float = 0.05) -> dict:
    """
    Run the Augmented Dickey-Fuller test on a single series.

    Returns
    -------
    dict with keys: name, adf_statistic, p_value, n_lags, n_obs,
    critical_values, is_stationary
    """
    series = series.dropna()
    result = adfuller(series, autolag="AIC")

    adf_statistic, p_value, n_lags, n_obs, critical_values, _ = result

    is_stationary = p_value < significance

    output = {
        "name": name,
        "adf_statistic": adf_statistic,
        "p_value": p_value,
        "n_lags": n_lags,
        "n_obs": n_obs,
        "critical_values": critical_values,
        "is_stationary": is_stationary,
    }

    print(f"--- ADF Test: {name} ---")
    print(f"ADF Statistic : {adf_statistic:.4f}")
    print(f"p-value       : {p_value:.4f}")
    for key, value in critical_values.items():
        print(f"Critical Value ({key}): {value:.4f}")
    conclusion = "STATIONARY" if is_stationary else "NON-STATIONARY"
    print(f"Conclusion @ {significance*100:.0f}% significance: {conclusion}\n")

    return output


def run_adf_on_prices_and_returns(prices: pd.Series, returns: pd.Series, asset_name: str) -> pd.DataFrame:
    """
    Convenience wrapper: run ADF on both the raw price series and its
    daily return series for one asset, and return a tidy comparison
    DataFrame (used to justify the 'd' parameter in ARIMA).
    """
    price_result = adf_test(prices, name=f"{asset_name} - Close Price")
    return_result = adf_test(returns, name=f"{asset_name} - Daily Returns")

    summary = pd.DataFrame(
        [
            {
                "Series": price_result["name"],
                "ADF Statistic": price_result["adf_statistic"],
                "p-value": price_result["p_value"],
                "Stationary?": price_result["is_stationary"],
            },
            {
                "Series": return_result["name"],
                "ADF Statistic": return_result["adf_statistic"],
                "p-value": return_result["p_value"],
                "Stationary?": return_result["is_stationary"],
            },
        ]
    )
    return summary
