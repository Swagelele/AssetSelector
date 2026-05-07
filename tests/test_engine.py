"""Lightweight GSS sanity checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from capital_rotation.engine import (
    compute_returns_and_gss,
    gss_dataframe,
    gss_for_single_row,
    pairwise_breakdown_latest,
    relative_strength_ratio,
    x_day_total_returns,
)


def test_gss_for_single_row_ordering():
    # Three assets: best should win 2/2 * 100 = 100, middle 50, worst 0
    r = np.array([0.10, 0.05, -0.02])
    gss = gss_for_single_row(r)
    assert gss[0] == 100.0
    assert gss[2] == 0.0
    assert abs(gss[1] - 50.0) < 1e-9


def test_gss_dataframe_matches_manual_last_row():
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    close = pd.DataFrame(
        {
            "A": [100.0, 101.0, 102.0, 103.0, 110.0],
            "B": [100.0, 100.0, 100.0, 100.0, 105.0],
            "C": [100.0, 99.0, 98.0, 97.0, 95.0],
        },
        index=dates,
    )
    ret = x_day_total_returns(close, lookback=1)
    gss = gss_dataframe(ret)
    last = ret.iloc[-1].values
    manual = gss_for_single_row(last)
    assert np.allclose(gss.iloc[-1].values, manual)


def test_pairwise_breakdown_latest():
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    close = pd.DataFrame(
        {
            "A": [100.0, 100.0, 100.0, 110.0],
            "B": [100.0, 100.0, 100.0, 105.0],
            "C": [100.0, 100.0, 100.0, 100.0],
        },
        index=dates,
    )
    ret, _ = compute_returns_and_gss(close, lookback=1)
    bd = pairwise_breakdown_latest(ret, "A")
    assert set(bd["Peer"]) == {"B", "C"}
    row_b = bd[bd["Peer"] == "B"].iloc[0]
    assert row_b["Outcome"] == "WIN"
    assert row_b["Spread_pp"] > 0
    row_c = bd[bd["Peer"] == "C"].iloc[0]
    assert row_c["Outcome"] == "WIN"


def test_relative_strength_ratio():
    d = pd.date_range("2024-01-01", periods=3, freq="D")
    close = pd.DataFrame({"A": [100.0, 110.0, 121.0], "B": [100.0, 100.0, 100.0]}, index=d)
    rs = relative_strength_ratio(close, "A", "B")
    assert abs(float(rs.iloc[0]) - 1.0) < 1e-9
    assert float(rs.iloc[-1]) > 1.0


def test_x_day_returns_drops_incomplete_rows():
    close = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [1.0, 2.0, 3.0, 4.0]})
    close.index = pd.date_range("2024-01-01", periods=4, freq="D")
    r = x_day_total_returns(close, lookback=1)
    assert len(r) == len(close) - 1
