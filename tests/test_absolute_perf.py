"""Absolute performance helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from capital_rotation.absolute_perf import (
    breadth_stats,
    equal_weight_index_path,
    slice_window,
    total_return_fraction,
)


def test_equal_weight_and_total_return_known():
    d = pd.date_range("2024-01-01", periods=3, freq="B")
    # A: 100 -> 110 (+10%), B: 100 -> 90 (-10%)
    win = pd.DataFrame({"A": [100.0, 105.0, 110.0], "B": [100.0, 95.0, 90.0]}, index=d)
    tr = total_return_fraction(win)
    assert np.isclose(tr["A"], 0.10)
    assert np.isclose(tr["B"], -0.10)
    ew = equal_weight_index_path(win)
    assert np.isclose(ew.iloc[0], 100.0)
    # EW at end: mean(110, 90) = 100
    assert np.isclose(ew.iloc[-1], 100.0)
    br = breadth_stats(tr)
    assert br["positive"] == 1 and br["negative"] == 1 and br["total"] == 2


def test_slice_window_shorter_than_requested():
    d = pd.date_range("2024-01-01", periods=4, freq="B")
    prices = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]}, index=d)
    w = slice_window(prices, trading_days=500)
    assert len(w) == 4


def test_breadth_empty():
    s = pd.Series([], dtype=float)
    b = breadth_stats(s)
    assert b["total"] == 0


def test_three_column_window_ew_mean():
    d = pd.date_range("2024-01-01", periods=2, freq="B")
    win = pd.DataFrame(
        {"A": [100.0, 120.0], "B": [100.0, 100.0], "C": [100.0, 80.0]},
        index=d,
    )
    tr = total_return_fraction(win)
    assert np.isclose(tr.mean(), (0.20 + 0.0 - 0.20) / 3)
    ew = equal_weight_index_path(win)
    assert np.isclose(ew.iloc[0], 100.0)
    assert np.isclose(ew.iloc[-1], (120.0 + 100.0 + 80.0) / 3)
