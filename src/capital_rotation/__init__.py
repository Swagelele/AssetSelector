"""Pairwise momentum (GSS) engine and data helpers — no Streamlit dependency."""

from capital_rotation.config import (
    CHART_TRADING_DAYS,
    DELTA_LAG_TRADING_DAYS,
    LOOKBACK_OPTIONS,
    TICKER_LABELS,
    TICKERS,
    ticker_label,
)
from capital_rotation.absolute_perf import (
    PERFORMANCE_HORIZON_ORDER,
    PERFORMANCE_HORIZON_TRADING_DAYS,
    breadth_stats,
    equal_weight_index_path,
    slice_window,
    total_return_fraction,
)
from capital_rotation.data import fetch_close_matrix
from capital_rotation.engine import (
    build_snapshot,
    compute_returns_and_gss,
    leaderboard_from_gss,
    pairwise_breakdown_latest,
    relative_strength_ratio,
)

__all__ = [
    "TICKERS",
    "TICKER_LABELS",
    "ticker_label",
    "LOOKBACK_OPTIONS",
    "DELTA_LAG_TRADING_DAYS",
    "CHART_TRADING_DAYS",
    "fetch_close_matrix",
    "build_snapshot",
    "compute_returns_and_gss",
    "leaderboard_from_gss",
    "pairwise_breakdown_latest",
    "relative_strength_ratio",
    "PERFORMANCE_HORIZON_ORDER",
    "PERFORMANCE_HORIZON_TRADING_DAYS",
    "slice_window",
    "total_return_fraction",
    "equal_weight_index_path",
    "breadth_stats",
]
