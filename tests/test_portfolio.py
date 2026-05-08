"""Tests for capital_rotation.portfolio — portfolio weight suggestions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from capital_rotation.portfolio import (
    _apply_cap,
    annualized_volatility,
    gss_tilt_weights,
    inverse_volatility_weights,
    suggest_portfolio,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_close(prices: dict, n_rows: int = 70) -> pd.DataFrame:
    """Build a close DataFrame with constant prices (zero vol) by default."""
    dates = pd.date_range("2020-01-01", periods=n_rows, freq="B")
    return pd.DataFrame(prices, index=dates)


def _make_trending_close(tickers: list[str], n_rows: int = 70, growth: float = 0.001) -> pd.DataFrame:
    """Build close prices that grow at a constant daily rate (non-zero vol via noise)."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n_rows, freq="B")
    data = {}
    for t in tickers:
        daily_returns = 1 + rng.normal(growth, 0.01, n_rows)
        daily_returns[0] = 1.0
        prices = 100.0 * np.cumprod(daily_returns)
        data[t] = prices
    return pd.DataFrame(data, index=dates)


# ---------------------------------------------------------------------------
# annualized_volatility
# ---------------------------------------------------------------------------

def test_annualized_volatility_raises_when_insufficient_rows():
    close = _make_trending_close(["A", "B"], n_rows=30)
    with pytest.raises(ValueError, match="Need at least 63"):
        annualized_volatility(close, window=63)


def test_annualized_volatility_exact_window_size_does_not_raise():
    close = _make_trending_close(["A", "B"], n_rows=63)
    result = annualized_volatility(close, window=63)
    assert isinstance(result, pd.Series)
    assert set(result.index) == {"A", "B"}


def test_annualized_volatility_returns_positive_values():
    close = _make_trending_close(["A", "B", "C"], n_rows=70)
    result = annualized_volatility(close, window=63)
    assert (result > 0).all()


def test_annualized_volatility_uses_only_tail_window():
    """Changing the first rows should not affect result when rows > window."""
    close1 = _make_trending_close(["A"], n_rows=100)
    close2 = close1.copy()
    close2.iloc[:10] *= 5  # perturb the head, not the tail
    vol1 = annualized_volatility(close1, window=63)
    vol2 = annualized_volatility(close2, window=63)
    assert np.isclose(float(vol1["A"]), float(vol2["A"]))


def test_annualized_volatility_constant_price_is_zero():
    """Constant prices → zero log-returns → zero volatility."""
    dates = pd.date_range("2020-01-01", periods=70, freq="B")
    close = pd.DataFrame({"A": [100.0] * 70}, index=dates)
    result = annualized_volatility(close, window=63)
    assert np.isclose(float(result["A"]), 0.0)


def test_annualized_volatility_scale_by_sqrt252():
    """Annualized vol = daily std * sqrt(252). Verify the scaling factor."""
    rng = np.random.default_rng(0)
    n = 70
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    returns = rng.normal(0, 0.02, n)
    prices = 100 * np.exp(np.cumsum(returns))
    close = pd.DataFrame({"A": prices}, index=dates)

    window = 63
    tail = close.tail(window)
    log_ret = np.log(tail / tail.shift(1)).dropna()
    expected_vol = log_ret["A"].std() * np.sqrt(252)

    result = annualized_volatility(close, window=window)
    assert np.isclose(float(result["A"]), expected_vol)


# ---------------------------------------------------------------------------
# inverse_volatility_weights
# ---------------------------------------------------------------------------

def test_inverse_volatility_weights_sums_to_one():
    vol = pd.Series({"A": 0.2, "B": 0.4, "C": 0.1})
    w = inverse_volatility_weights(vol)
    assert np.isclose(w.sum(), 1.0)


def test_inverse_volatility_weights_lower_vol_gets_higher_allocation():
    vol = pd.Series({"A": 0.1, "B": 0.4})
    w = inverse_volatility_weights(vol)
    assert w["A"] > w["B"]


def test_inverse_volatility_weights_equal_vol_equal_weights():
    vol = pd.Series({"A": 0.2, "B": 0.2, "C": 0.2})
    w = inverse_volatility_weights(vol)
    assert np.allclose(w.values, 1 / 3)


def test_inverse_volatility_weights_zero_vol_raises():
    vol = pd.Series({"A": 0.2, "B": 0.0})
    with pytest.raises(ValueError, match="positive"):
        inverse_volatility_weights(vol)


def test_inverse_volatility_weights_negative_vol_raises():
    vol = pd.Series({"A": 0.2, "B": -0.1})
    with pytest.raises(ValueError, match="positive"):
        inverse_volatility_weights(vol)


def test_inverse_volatility_weights_known_values():
    # A has vol=0.1, B has vol=0.2 → inv = [10, 5] → weights = [10/15, 5/15]
    vol = pd.Series({"A": 0.1, "B": 0.2})
    w = inverse_volatility_weights(vol)
    assert np.isclose(w["A"], 10 / 15)
    assert np.isclose(w["B"], 5 / 15)


# ---------------------------------------------------------------------------
# _apply_cap
# ---------------------------------------------------------------------------

def test_apply_cap_no_excess_unchanged():
    w = pd.Series({"A": 0.3, "B": 0.4, "C": 0.3})
    result = _apply_cap(w, cap=0.5)
    assert np.allclose(result.values, w.values)


def test_apply_cap_excess_redistributed_to_uncapped():
    w = pd.Series({"A": 0.7, "B": 0.2, "C": 0.1})
    cap = 0.4
    result = _apply_cap(w, cap=cap)
    assert result["A"] <= cap + 1e-9
    assert np.isclose(result.sum(), 1.0)


def test_apply_cap_sums_to_one():
    w = pd.Series({"A": 0.8, "B": 0.1, "C": 0.1})
    result = _apply_cap(w, cap=0.35)
    assert np.isclose(result.sum(), 1.0)


def test_apply_cap_all_weights_at_cap_when_uniform():
    # When all weights are equal and below the cap, they stay unchanged
    w = pd.Series({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
    result = _apply_cap(w, cap=0.35)
    assert np.allclose(result.values, 0.25)


def test_apply_cap_iterative_overflow():
    # If one asset is far over cap, redistribution may push others over cap too
    w = pd.Series({"A": 0.9, "B": 0.05, "C": 0.05})
    result = _apply_cap(w, cap=0.35)
    assert np.isclose(result.sum(), 1.0)
    assert (result <= 0.35 + 1e-9).all()


# ---------------------------------------------------------------------------
# gss_tilt_weights
# ---------------------------------------------------------------------------

def test_gss_tilt_weights_sums_to_one():
    gss_scores = pd.Series({"A": 80.0, "B": 60.0, "C": 40.0})
    vol = pd.Series({"A": 0.2, "B": 0.3, "C": 0.15})
    result = gss_tilt_weights(gss_scores, vol)
    assert np.isclose(result.sum(), 1.0)


def test_gss_tilt_weights_respects_max_cap():
    # Give one asset a huge GSS advantage
    gss_scores = pd.Series({"A": 99.0, "B": 1.0, "C": 1.0})
    vol = pd.Series({"A": 0.1, "B": 0.5, "C": 0.5})
    result = gss_tilt_weights(gss_scores, vol, max_single_weight=0.35)
    assert result["A"] <= 0.35 + 1e-9


def test_gss_tilt_weights_higher_gss_higher_weight_same_vol():
    """With equal volatility, higher GSS score should mean higher weight."""
    gss_scores = pd.Series({"A": 80.0, "B": 60.0, "C": 40.0})
    vol = pd.Series({"A": 0.2, "B": 0.2, "C": 0.2})
    result = gss_tilt_weights(gss_scores, vol)
    assert result["A"] >= result["B"] >= result["C"]


def test_gss_tilt_weights_custom_factors():
    gss_scores = pd.Series({"A": 60.0, "B": 40.0})
    vol = pd.Series({"A": 0.3, "B": 0.3})
    result = gss_tilt_weights(
        gss_scores, vol, momentum_factor=0.8, vol_factor=0.2, max_single_weight=0.9
    )
    assert np.isclose(result.sum(), 1.0)


def test_gss_tilt_weights_two_assets_no_cap():
    """Verify blending math with two assets, no cap triggered."""
    gss_scores = pd.Series({"A": 60.0, "B": 40.0})
    vol = pd.Series({"A": 0.2, "B": 0.4})
    # gss_norm: A=0.6, B=0.4; inv_vol: A=5, B=2.5 → A=2/3, B=1/3
    # raw = 0.6*[0.6, 0.4] + 0.4*[2/3, 1/3] = [0.36+0.267, 0.24+0.133] = [0.627, 0.373]
    result = gss_tilt_weights(gss_scores, vol, momentum_factor=0.6, vol_factor=0.4, max_single_weight=0.9)
    expected_a = 0.6 * 0.6 + 0.4 * (2 / 3)
    expected_b = 0.6 * 0.4 + 0.4 * (1 / 3)
    total = expected_a + expected_b
    assert np.isclose(result["A"], expected_a / total, atol=1e-6)
    assert np.isclose(result["B"], expected_b / total, atol=1e-6)


# ---------------------------------------------------------------------------
# suggest_portfolio
# ---------------------------------------------------------------------------

def _make_gss_df(scores: dict, n_rows: int = 5) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_rows, freq="B")
    return pd.DataFrame({t: [s] * n_rows for t, s in scores.items()}, index=dates, dtype=float)


def test_suggest_portfolio_all_below_min_gss_returns_empty():
    close = _make_trending_close(["A", "B"], n_rows=70)
    gss = _make_gss_df({"A": 20.0, "B": 15.0})
    result = suggest_portfolio(close, gss, min_gss=30.0)
    assert result.empty
    assert list(result.columns) == ["Ticker", "GSS", "Volatility", "Weight_pct"]


def test_suggest_portfolio_returns_expected_columns():
    close = _make_trending_close(["A", "B", "C"], n_rows=70)
    gss = _make_gss_df({"A": 80.0, "B": 60.0, "C": 40.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    assert list(result.columns) == ["Ticker", "GSS", "Volatility", "Weight_pct"]


def test_suggest_portfolio_weight_pct_sums_to_100():
    close = _make_trending_close(["A", "B", "C"], n_rows=70)
    gss = _make_gss_df({"A": 80.0, "B": 60.0, "C": 40.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    assert np.isclose(result["Weight_pct"].sum(), 100.0, atol=0.1)


def test_suggest_portfolio_top_n_limits_rows():
    close = _make_trending_close(["A", "B", "C", "D", "E"], n_rows=70)
    gss = _make_gss_df({"A": 80.0, "B": 70.0, "C": 60.0, "D": 50.0, "E": 40.0})
    result = suggest_portfolio(close, gss, top_n=3, min_gss=30.0, vol_window=63)
    assert len(result) <= 3


def test_suggest_portfolio_filters_below_min_gss():
    close = _make_trending_close(["A", "B", "C"], n_rows=70)
    # B is below threshold
    gss = _make_gss_df({"A": 80.0, "B": 20.0, "C": 50.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    assert "B" not in result["Ticker"].values


def test_suggest_portfolio_sorted_ascending_by_weight_pct():
    close = _make_trending_close(["A", "B", "C"], n_rows=70)
    gss = _make_gss_df({"A": 80.0, "B": 60.0, "C": 40.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    weights = result["Weight_pct"].tolist()
    assert weights == sorted(weights)


def test_suggest_portfolio_gss_column_reflects_scores():
    close = _make_trending_close(["A", "B"], n_rows=70)
    gss = _make_gss_df({"A": 75.0, "B": 55.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    ticker_to_gss = dict(zip(result["Ticker"], result["GSS"]))
    assert np.isclose(ticker_to_gss["A"], 75.0)
    assert np.isclose(ticker_to_gss["B"], 55.0)


def test_suggest_portfolio_weight_pct_max_cap():
    """No single position should exceed 35% (the default cap)."""
    close = _make_trending_close(["A", "B", "C", "D"], n_rows=70)
    gss = _make_gss_df({"A": 99.0, "B": 31.0, "C": 30.0, "D": 30.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    assert (result["Weight_pct"] <= 35.0 + 0.1).all()


def test_suggest_portfolio_insufficient_prices_raises():
    """If price history is shorter than vol_window, ValueError should propagate."""
    close = _make_trending_close(["A", "B"], n_rows=40)
    gss = _make_gss_df({"A": 80.0, "B": 60.0})
    with pytest.raises(ValueError, match="Need at least"):
        suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)


def test_suggest_portfolio_single_eligible_asset():
    """When only one asset meets min_gss, it should get 100% weight."""
    close = _make_trending_close(["A", "B"], n_rows=70)
    gss = _make_gss_df({"A": 80.0, "B": 10.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    assert len(result) == 1
    assert np.isclose(result["Weight_pct"].iloc[0], 100.0, atol=0.1)


def test_suggest_portfolio_reset_index():
    """Result index must be 0-based (reset_index was applied)."""
    close = _make_trending_close(["A", "B", "C"], n_rows=70)
    gss = _make_gss_df({"A": 80.0, "B": 60.0, "C": 40.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    assert list(result.index) == list(range(len(result)))


def test_suggest_portfolio_volatility_column_positive():
    close = _make_trending_close(["A", "B"], n_rows=70)
    gss = _make_gss_df({"A": 80.0, "B": 60.0})
    result = suggest_portfolio(close, gss, min_gss=30.0, vol_window=63)
    assert (result["Volatility"] >= 0).all()
