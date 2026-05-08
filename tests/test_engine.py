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


# ---------------------------------------------------------------------------
# Tests for the >= change in gss_dataframe (PR: strict > replaced with >=)
# ---------------------------------------------------------------------------

def test_gss_dataframe_tie_both_assets_count_win():
    """With >=, two tied assets each count the tie as a win for both."""
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    # A and B have identical returns; with >= both beat each other + themselves
    ret = pd.DataFrame({"A": [0.05], "B": [0.05]}, index=dates)
    gss = gss_dataframe(ret)
    # n=2: wins for each = 2 (self + tie with other), gss = 2/1 * 100 = 200
    assert np.isclose(float(gss.iloc[0]["A"]), 200.0)
    assert np.isclose(float(gss.iloc[0]["B"]), 200.0)


def test_gss_dataframe_clear_ranking_with_gte():
    """Three assets with distinct returns: verify GSS values under >= semantics."""
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    # A > B > C
    ret = pd.DataFrame({"A": [0.10], "B": [0.05], "C": [-0.02]}, index=dates)
    gss = gss_dataframe(ret)
    # n=3, divisor=2
    # A: A>=A,B,C → 3 wins → 3/2*100=150
    # B: B>=B,C → 2 wins → 2/2*100=100
    # C: C>=C → 1 win → 1/2*100=50
    assert np.isclose(float(gss.iloc[0]["A"]), 150.0)
    assert np.isclose(float(gss.iloc[0]["B"]), 100.0)
    assert np.isclose(float(gss.iloc[0]["C"]), 50.0)


def test_gss_dataframe_partial_tie_gte():
    """Two top assets tied, one lagging: both tied assets share equal GSS."""
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    # A == B > C
    ret = pd.DataFrame({"A": [0.08], "B": [0.08], "C": [-0.01]}, index=dates)
    gss = gss_dataframe(ret)
    # A: A>=A,B,C → 3 wins → 150
    # B: B>=A,B,C → 3 wins → 150
    # C: C>=C → 1 win → 50
    assert np.isclose(float(gss.iloc[0]["A"]), 150.0)
    assert np.isclose(float(gss.iloc[0]["B"]), 150.0)
    assert np.isclose(float(gss.iloc[0]["C"]), 50.0)


def test_gss_dataframe_all_same_returns_equal_gss():
    """All assets with identical returns should have equal GSS (each beats all including self)."""
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    ret = pd.DataFrame({"A": [0.03], "B": [0.03], "C": [0.03], "D": [0.03]}, index=dates)
    gss = gss_dataframe(ret)
    # n=4: each asset >=  all 4, so wins=4, gss=4/3*100
    expected = 4 / 3 * 100.0
    assert np.allclose(gss.iloc[0].values, expected)


def test_gss_dataframe_self_comparison_always_true():
    """Under >=, every asset beats itself, so min GSS > 0 even for the worst asset."""
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    ret = pd.DataFrame({"A": [0.10], "B": [0.05], "C": [0.01]}, index=dates)
    gss = gss_dataframe(ret)
    # C is the worst but still counts self-win: 1/2*100 = 50
    assert float(gss.iloc[0]["C"]) > 0.0


def test_gss_dataframe_bottom_asset_gss_equals_100_over_n_minus_1():
    """Worst asset in a strict ranking wins only vs itself: GSS = 1/(n-1)*100."""
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    ret = pd.DataFrame({"A": [0.15], "B": [0.10], "C": [0.05], "D": [-0.02]}, index=dates)
    gss = gss_dataframe(ret)
    n = 4
    expected_min = 1.0 / (n - 1) * 100.0
    assert np.isclose(float(gss.iloc[0]["D"]), expected_min)
