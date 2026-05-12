"""Portfolio weight suggestions based on GSS scores and volatility."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_volatility(close: pd.DataFrame, window: int = 63) -> pd.Series:
    """
    Compute trailing annualized volatility per asset using the last `window` trading days.
    
    Volatility is calculated as the standard deviation of daily log returns multiplied by sqrt(252). The function uses the final `window` rows of `close` to compute returns.
    
    Parameters:
        close (pd.DataFrame): Price series with dates as rows and asset tickers as columns.
        window (int): Number of most-recent trading days to use.
    
    Returns:
        pd.Series: Annualized volatilities indexed by the input DataFrame's columns.
    
    Raises:
        ValueError: If `close` contains fewer than `window` rows.
    """
    if len(close) < window:
        raise ValueError(f"Need at least {window} rows, got {len(close)}")
    tail = close.tail(window)
    log_ret = np.log(tail / tail.shift(1)).dropna()
    daily_vol = log_ret.std()
    return daily_vol * np.sqrt(252)


def inverse_volatility_weights(vol: pd.Series) -> pd.Series:
    """
    Compute inverse-volatility portfolio weights, giving larger allocations to lower-volatility assets.
    
    Parameters:
        vol (pd.Series): Per-asset volatilities indexed by asset ticker or identifier.
    
    Returns:
        pd.Series: Normalized weights that sum to 1.0, indexed like `vol`.
    
    Raises:
        ValueError: If any volatility value is less than or equal to zero.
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
    Blend GSS momentum and inverse-volatility into normalized portfolio weights with an iterative per-asset cap.
    
    Parameters:
        gss_scores (pd.Series): Latest GSS values (0–100) indexed by ticker.
        vol (pd.Series): Annualized volatility per ticker; values must be positive.
        momentum_factor (float): Fraction assigned to the normalized GSS component.
        vol_factor (float): Fraction assigned to the inverse-volatility component.
        max_single_weight (float): Maximum allowed weight per asset (0–1).
    
    Returns:
        pd.Series: Weights indexed by ticker that sum to 1.0. Each value is capped at `max_single_weight` and any excess is redistributed among uncapped assets.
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
    """
    Cap per-asset weights and redistribute any excess across remaining assets.
    
    Caps any weight above `cap`, then redistributes the total excess proportionally across assets that are below the cap. The process repeats until no weights exceed `cap` or no uncapped assets remain. The returned series is normalized to sum to 1.
    
    Parameters:
        weights (pd.Series): Per-asset weights indexed by asset/ticker.
        cap (float): Maximum allowed weight for any single asset (0 < cap <= 1).
    
    Returns:
        pd.Series: Adjusted weights (same index as `weights`) that respect the per-asset cap and sum to 1.
    """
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
    Build a suggested portfolio of top GSS assets and their capped, blended weights.
    
    Filters the latest GSS values to tickers with GSS >= min_gss, selects up to top_n highest-GSS tickers, computes trailing annualized volatility for those tickers using vol_window, blends GSS-based tilt with inverse-volatility weighting according to momentum_factor and vol_factor, applies a per-asset cap, and returns the results.
    
    Parameters:
        close (pd.DataFrame): Historical close prices indexed by date with tickers as columns.
        gss (pd.DataFrame): GSS score history indexed by date with tickers as columns.
        top_n (int): Maximum number of tickers to include (default 8).
        min_gss (float): Minimum latest GSS required for a ticker to be eligible (default 30.0).
        momentum_factor (float): Weight given to the normalized GSS component in the blend (default 0.6).
        vol_factor (float): Weight given to the inverse-volatility component in the blend (default 0.4).
        vol_window (int): Number of most recent rows from `close` used to compute annualized volatility (default 63).
    
    Returns:
        pd.DataFrame: Rows for selected tickers with columns:
            - "Ticker": ticker symbol,
            - "GSS": latest GSS value,
            - "Volatility": trailing annualized volatility,
            - "Weight_pct": final portfolio weight as percentage (rounded to 2 decimals).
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
