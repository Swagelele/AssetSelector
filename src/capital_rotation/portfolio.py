"""Portfolio weight suggestions based on GSS scores and volatility."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_volatility(close: pd.DataFrame, window: int = 63) -> pd.Series:
    """
    Trailing annualized volatility (standard deviation of daily log-returns * sqrt(252)).
    Uses the last ``window`` trading days.
    """
    if len(close) < window:
        raise ValueError(f"Need at least {window} rows, got {len(close)}")
    tail = close.tail(window)
    log_ret = np.log(tail / tail.shift(1)).dropna()
    daily_vol = log_ret.std()
    return daily_vol * np.sqrt(252)


def inverse_volatility_weights(vol: pd.Series) -> pd.Series:
    """
    Inverse-volatility weighting: assets with lower vol get higher allocation.
    Returns weights summing to 1.0.
    """
    if (vol <= 0).any():
        raise ValueError("All volatilities must be positive")
    inv = 1.0 / vol
    return inv / inv.sum()


def gss_tilt_weights(
    gss_scores: pd.Series,
    vol: pd.Series,
    *,
    momentum_factor: float = 0.6,
    vol_factor: float = 0.4,
    max_single_weight: float = 0.35,
) -> pd.Series:
    """
    Blend GSS momentum score with inverse-volatility for suggested portfolio weights.

    Parameters
    ----------
    gss_scores : pd.Series
        Latest GSS values (0–100) per ticker.
    vol : pd.Series
        Annualized volatility per ticker.
    momentum_factor : float
        Weight given to the GSS-based component (default 0.6).
    vol_factor : float
        Weight given to the inverse-volatility component (default 0.4).
    max_single_weight : float
        Hard cap on any single asset weight (default 0.35 = 35%).

    Returns
    -------
    pd.Series with suggested weights summing to 1.0, indexed by ticker.
    """
    # Normalize GSS to [0, 1] range and use as weight basis
    gss_norm = gss_scores / gss_scores.sum()

    # Inverse vol component
    inv_vol = inverse_volatility_weights(vol)

    # Blend
    raw = momentum_factor * gss_norm + vol_factor * inv_vol

    # Apply max cap — redistribute excess proportionally
    raw = _apply_cap(raw, max_single_weight)

    return raw


def _apply_cap(weights: pd.Series, cap: float) -> pd.Series:
    """Cap individual weights and redistribute excess to uncapped assets."""
    capped = weights.copy()
    for _ in range(10):  # iterative capping
        excess_mask = capped > cap
        if not excess_mask.any():
            break
        excess = (capped[excess_mask] - cap).sum()
        capped[excess_mask] = cap
        uncapped = ~excess_mask
        if uncapped.sum() == 0:
            break
        capped[uncapped] += excess / uncapped.sum()
    # Ensure sums to 1
    return capped / capped.sum()


def suggest_portfolio(
    close: pd.DataFrame,
    gss: pd.DataFrame,
    *,
    top_n: int = 8,
    min_gss: float = 30.0,
    momentum_factor: float = 0.6,
    vol_factor: float = 0.4,
    vol_window: int = 63,
) -> pd.DataFrame:
    """
    Generate suggested portfolio weights for top assets by GSS.

    Filters to assets with GSS >= min_gss, takes top_n, and computes
    blended weights using GSS tilt + inverse-vol.

    Returns DataFrame with columns: Ticker, GSS, Volatility, Weight_pct
    """
    latest_gss = gss.iloc[-1]

    # Filter: only assets above minimum GSS threshold
    eligible = latest_gss[latest_gss >= min_gss].sort_values(ascending=True)

    if len(eligible) == 0:
        return pd.DataFrame(columns=["Ticker", "GSS", "Volatility", "Weight_pct"])

    # Take top_n
    selected = eligible.head(top_n)

    # Compute volatility for selected tickers
    vol = annualized_volatility(close[selected.index], window=vol_window)

    # Compute blended weights
    weights = gss_tilt_weights(
        selected,
        vol,
        momentum_factor=momentum_factor,
        vol_factor=vol_factor,
    )

    result = pd.DataFrame({
        "Ticker": selected.index,
        "GSS": selected.values,
        "Volatility": vol.values,
        "Weight_pct": (weights.values * 100).round(2),
    })

    return result.sort_values("Weight_pct", ascending=True).reset_index(drop=True)
