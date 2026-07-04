import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.risk_metrics import (
    historical_var,
    sharpe_ratio,
    annualized_return,
    annualized_volatility,
    max_drawdown,
)


@pytest.fixture
def sample_returns():
    np.random.seed(42)
    return pd.Series(np.random.normal(loc=0.0005, scale=0.02, size=500))


def test_historical_var_is_positive(sample_returns):
    var = historical_var(sample_returns, confidence_level=0.95)
    assert var > 0


def test_sharpe_ratio_returns_float(sample_returns):
    sr = sharpe_ratio(sample_returns, risk_free_rate=0.0)
    assert isinstance(sr, float)
    assert not np.isnan(sr)


def test_annualized_return_reasonable_range(sample_returns):
    ann_ret = annualized_return(sample_returns)
    assert -1 < ann_ret < 10  # sanity bound, not a strict financial claim


def test_annualized_volatility_positive(sample_returns):
    vol = annualized_volatility(sample_returns)
    assert vol > 0


def test_max_drawdown_is_non_positive(sample_returns):
    cumulative = (1 + sample_returns).cumprod()
    mdd = max_drawdown(cumulative)
    assert mdd <= 0
