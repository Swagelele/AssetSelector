"""yfinance download — no Streamlit."""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from capital_rotation.config import TICKERS


def fetch_close_matrix(
    tickers: tuple[str, ...] | list[str] | None = None,
    *,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download daily adjusted close prices for all tickers, aligned on dates.

    Returns a DataFrame indexed by date (DatetimeIndex, ascending) with one column per ticker.
    Rows with any NaN are dropped (strict alignment for pairwise GSS).
    """
    symbols = list(tickers if tickers is not None else TICKERS)
    if not symbols:
        raise ValueError("tickers must be non-empty")

    df = yf.download(
        symbols,
        period=period,
        interval=interval,
        auto_adjust=True,
        threads=True,
        progress=False,
        group_by="column",
    )

    if df.empty:
        raise RuntimeError("No price data returned from yfinance")

    # Multi-index columns when multiple tickers: ('Close', 'SPY'); flat columns for a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        level0 = set(df.columns.get_level_values(0))
        if "Close" in level0:
            out = df["Close"].copy()
        elif "Adj Close" in level0:
            out = df["Adj Close"].copy()
        else:
            raise RuntimeError(f"Unexpected yfinance columns (expected Close): {sorted(level0)}")
    else:
        if "Close" in df.columns:
            out = df[["Close"]].copy()
        elif "Adj Close" in df.columns:
            out = df[["Adj Close"]].copy()
        else:
            raise RuntimeError("Single-ticker download missing Close / Adj Close")
        out.columns = [symbols[0]]

    out = out.sort_index()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    # Drop symbols that never loaded; preserve config order; require full row alignment for GSS
    out = out.dropna(axis=1, how="all")
    ordered = [s for s in symbols if s in out.columns]
    out = out.reindex(columns=ordered)
    if out.shape[1] < 2:
        raise RuntimeError("Fewer than 2 valid ticker columns after download; check symbols.")
    out = out.dropna(how="all")
    return out.astype(float)
