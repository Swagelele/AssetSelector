"""Absolute (non-pairwise) total returns and equal-weight basket — no Streamlit."""

from __future__ import annotations

from typing import Any

import pandas as pd

# Ordered UI labels → approximate trading days in the window
PERFORMANCE_HORIZON_TRADING_DAYS: dict[str, int] = {
    "1W": 5,
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "1Y": 252,
    "2Y": 504,
    "5Y": 1260,
}

PERFORMANCE_HORIZON_ORDER: tuple[str, ...] = tuple(PERFORMANCE_HORIZON_TRADING_DAYS.keys())


def slice_window(prices: pd.DataFrame, trading_days: int) -> pd.DataFrame:
    """
    Last ``min(trading_days, len(prices))`` rows, but at least 2 rows when possible
    so total return is defined.
    """
    if prices.empty:
        raise ValueError("Price window is empty")
    if len(prices) < 2:
        raise ValueError("Need at least 2 price rows for a return window")
    span = max(2, min(int(trading_days), len(prices)))
    return prices.tail(span).copy()


def total_return_fraction(window: pd.DataFrame) -> pd.Series:
    """Per-column total return (P_end / P_start) - 1 over the window."""
    first = window.iloc[0]
    last = window.iloc[-1]
    return (first / last) - 1.0


def equal_weight_index_path(window: pd.DataFrame) -> pd.Series:
    """
    Equal-weight basket: each column rebased to 100 at window start, then row-wise mean.
    First row equals 100 when all series are finite.
    """
    if window.shape[1] < 1:
        raise ValueError("Need at least one column")
    base = window.iloc[0]
    rebased = window.divide(base, axis=1) * 100.0
    return rebased.mean(axis=1).rename("equal_weight")


def breadth_stats(per_asset_returns: pd.Series) -> dict[str, Any]:
    """Counts and share of strictly positive total returns."""
    r = per_asset_returns.astype(float)
    n = int(r.shape[0])
    if n == 0:
        return {"positive": 0, "negative": 0, "flat": 0, "total": 0, "breadth_pct": 0.0}
    pos = int((r > 0).sum())
    neg = int((r < 0).sum())
    flat = int((r == 0).sum())
    return {
        "positive": pos,
        "negative": neg,
        "flat": flat,
        "total": n,
        "breadth_pct": float(pos / n),
    }
