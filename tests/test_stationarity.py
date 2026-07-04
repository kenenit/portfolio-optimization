import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.stationarity import adf_test


def test_adf_detects_stationary_white_noise():
    np.random.seed(0)
    white_noise = pd.Series(np.random.normal(0, 1, 1000))
    result = adf_test(white_noise, name="white_noise_test")
    assert result["is_stationary"] is True


def test_adf_detects_nonstationary_random_walk():
    np.random.seed(0)
    steps = np.random.normal(0, 1, 1000)
    random_walk = pd.Series(np.cumsum(steps))
    result = adf_test(random_walk, name="random_walk_test")
    assert result["is_stationary"] is False
