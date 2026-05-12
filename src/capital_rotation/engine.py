"""Pairwise momentum (GSS) and dashboard snapshot — no Streamlit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from capital_rotation.config import (
    CHART_TRADING_DAYS,
    DELTA_LAG_TRADING_DAYS,
)
from capital_rotation.signals import classify_delta


def x_day_total_returns(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """R_t = P_t / P_{t-X} - 1; drop rows with any NaN."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    r = close / close.shift(lookback) - 1.0
    return r.dropna(how="any")


def compute_returns_and_gss(
    close: pd.DataFrame, lookback: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligned X-day returns and full GSS time series (same index)."""
    returns = x_day_total_returns(close, lookback)
    if returns.empty:
        raise ValueError("No overlapping rows after computing X-day returns (check data length).")
    gss = gss_dataframe(returns)
    return returns, gss


def gss_dataframe(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a Global Strength Score (GSS) percentage for each date and ticker from X-day returns.
    
    For each date and ticker, counts how many tickers (including the ticker itself) have a return less than or equal to that ticker's return, divides that count by (N - 1), and scales to percent: wins / (N - 1) * 100. Equal returns are counted as wins. Empty input yields an empty DataFrame with the same index and columns.
    
    Parameters:
        returns (pd.DataFrame): X-day total returns indexed by date with tickers as columns.
    
    Returns:
        pd.DataFrame: GSS percentages with the same index and columns as `returns`.
    
    Raises:
        ValueError: If `returns` contains fewer than 2 tickers.
    """
    r = returns.to_numpy(dtype=float)
    if r.size == 0:
        return pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)
    n = r.shape[1]
    if n < 2:
        raise ValueError("Need at least 2 tickers for GSS")
    # (T, N, 1) > (T, 1, N) -> (T, N, N); diagonal compares equal -> False
    cmp_ = r[:, :, np.newaxis] >= r[:, np.newaxis, :]
    wins = cmp_.sum(axis=-1)
    gss = wins.astype(float) / float(n - 1) * 100.0
    return pd.DataFrame(gss, index=returns.index, columns=returns.columns)


def leaderboard_from_gss(
    gss: pd.DataFrame,
    *,
    delta_lag: int | None = None,
) -> pd.DataFrame:
    """Build ranked leaderboard DataFrame from a GSS time series (latest row)."""
    lag = delta_lag if delta_lag is not None else DELTA_LAG_TRADING_DAYS
    delta = gss - gss.shift(lag)
    last_ts = gss.index[-1]
    gss_last = gss.loc[last_ts]
    delta_last = delta.loc[last_ts]
    rows: list[dict] = []
    for ticker in gss.columns:
        gv = float(gss_last[ticker])
        dv = float(delta_last[ticker]) if pd.notna(delta_last[ticker]) else float("nan")
        rows.append(
            {
                "Ticker": ticker,
                "Current GSS": gv,
                "Monthly Change": dv,
                "Signal": classify_delta(dv) if pd.notna(dv) else "STABLE",
            }
        )
    leaderboard = pd.DataFrame(rows)
    leaderboard = leaderboard.sort_values("Current GSS", ascending=False, ignore_index=True)
    leaderboard.insert(0, "Rank", range(1, len(leaderboard) + 1))
    return leaderboard


def build_snapshot(
    close: pd.DataFrame,
    lookback: int,
    *,
    delta_lag: int | None = None,
    chart_trading_days: int | None = None,
    top_n: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    From an aligned close matrix, compute current leaderboard and chart series.

    Returns
    -------
    leaderboard_df
        Columns: Rank, Ticker, Current GSS, Monthly Change, Signal — sorted by GSS descending.
    chart_df
        Last ``chart_trading_days`` rows of GSS for the top ``top_n`` tickers by *latest* GSS.
    """
    lag = delta_lag if delta_lag is not None else DELTA_LAG_TRADING_DAYS
    chart_window = chart_trading_days if chart_trading_days is not None else CHART_TRADING_DAYS

    _, gss = compute_returns_and_gss(close, lookback)
    leaderboard = leaderboard_from_gss(gss, delta_lag=lag)
    gss_last = gss.loc[gss.index[-1]]
    top_tickers = (
        gss_last.sort_values(ascending=False).head(top_n).index.tolist()
    )
    tail = gss.tail(chart_window)
    chart_df = tail[top_tickers]

    return leaderboard, chart_df


def pairwise_breakdown_latest(
    returns: pd.DataFrame, focus: str
) -> pd.DataFrame:
    """
    For the latest date in ``returns``, compare ``focus`` asset X-day return vs every peer.

    Columns: Peer, Outcome (WIN / LOSE / TIE), Focus_ret_pct, Peer_ret_pct, Spread_pp
    (spread = focus minus peer, in percentage points). Sorted: wins first, then by spread desc.
    """
    if focus not in returns.columns:
        raise KeyError(f"Unknown ticker: {focus}")
    last = returns.iloc[-1]
    rf = float(last[focus])
    rows: list[dict] = []
    for col in returns.columns:
        if col == focus:
            continue
        rp = float(last[col])
        if rf > rp:
            outcome = "WIN"
        elif rf < rp:
            outcome = "LOSE"
        else:
            outcome = "TIE"
        rows.append(
            {
                "Peer": col,
                "Outcome": outcome,
                "Focus_ret_pct": rf * 100.0,
                "Peer_ret_pct": rp * 100.0,
                "Spread_pp": (rf - rp) * 100.0,
            }
        )
    df = pd.DataFrame(rows)
    order = {"WIN": 0, "TIE": 1, "LOSE": 2}
    df["_ord"] = df["Outcome"].map(order)
    df = df.sort_values(["_ord", "Spread_pp"], ascending=[True, False]).drop(columns=["_ord"])
    return df.reset_index(drop=True)


def relative_strength_ratio(close: pd.DataFrame, asset_a: str, asset_b: str) -> pd.Series:
    """
    Relative strength: (A/A0) / (B/B0) using first available observation as base = 1.
    Values > 1 mean A has outperformed B cumulatively since the start of the series.
    """
    if asset_a not in close.columns or asset_b not in close.columns:
        raise KeyError("Both assets must exist in the price matrix.")
    if asset_a == asset_b:
        raise ValueError("asset_a and asset_b must differ.")
    a = close[asset_a].astype(float)
    b = close[asset_b].astype(float)
    aligned = pd.concat([a, b], axis=1).dropna(how="any")
    if aligned.empty:
        raise ValueError("No overlapping price history for the two assets.")
    a0 = float(aligned[asset_a].iloc[0])
    b0 = float(aligned[asset_b].iloc[0])
    if a0 == 0 or b0 == 0:
        raise ValueError("Zero base price; cannot compute ratio.")
    ra = aligned[asset_a] / a0
    rb = aligned[asset_b] / b0
    return (ra / rb).rename("relative_strength")


def gss_for_single_row(returns_row: np.ndarray) -> np.ndarray:
    """Debug helper: GSS for one period (1, N) return vector."""
    r = np.asarray(returns_row, dtype=float).ravel()
    n = r.size
    if n < 2:
        raise ValueError("Need at least 2 assets")
    wins = (r[:, np.newaxis] > r[np.newaxis, :]).sum(axis=-1)
    return wins.astype(float) / float(n - 1) * 100.0
