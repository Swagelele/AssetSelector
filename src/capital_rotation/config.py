"""Universe and strategy constants — editable without touching UI or engine internals."""

# --- Investment universe (yfinance symbols) ---
# Put one symbol per line. To EXCLUDE a market from the dashboard, put # at the start
# of that line (same as commenting out any Python line). Only uncommented "…" lines
# are included in TICKERS.
# TICKER_LABELS below holds optional display names for symbols (including ones you might
# uncomment later); it does not control inclusion — this tuple does.
TICKERS: tuple[str, ...] = (
    "SPY",
    "QQQ",
    # "IWM",
    "VEU",
    # "EEM",
    "GLD",
    "SLV",
    "USO",
    "CPER",
    # "BTC-USD",
    # "ETH-USD",
    # "SOL-USD",
    # "TLT",
    # "UUP",
    # "BIL",
    # "EURUSD=X",
    # "USDPLN=X",
)

# Display names for UI (include every symbol you might uncomment above)
TICKER_LABELS: dict[str, str] = {
    "SPY": "S&P 500 (large-cap US)",
    "QQQ": "Nasdaq 100",
    "IWM": "Russell 2000 (small cap)",
    "VEU": "All-world ex-US equities",
    "EEM": "Emerging markets equities",
    "GLD": "Gold",
    "SLV": "Silver",
    "USO": "WTI crude oil",
    "CPER": "Copper",
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
    "SOL-USD": "Solana",
    "TLT": "Long US Treasuries (20+ yr)",
    "UUP": "US dollar (broad)",
    "BIL": "T-Bills / cash proxy",
    "EURUSD=X": "Euro vs US dollar",
    "USDPLN=X": "US dollar vs Polish złoty",
}


def ticker_label(symbol: str) -> str:
    """Display label for a yfinance symbol; falls back to the symbol itself."""
    return TICKER_LABELS.get(symbol, symbol)


# Sidebar / noise-filter lookback (trading days) for X-day total return
LOOKBACK_OPTIONS: tuple[int, ...] = (21, 63, 126)

# Monthly delta: GSS today minus GSS this many trading days ago (fixed vs lookback X)
DELTA_LAG_TRADING_DAYS: int = 21

# Signal thresholds on delta (percentage points of GSS)
SIGNAL_STRENGTHEN_THRESHOLD: float = 5.0
SIGNAL_WEAKEN_THRESHOLD: float = -5.0

# Plot: last N trading days of GSS history for top tickers (~6 months)
CHART_TRADING_DAYS: int = 126

# yfinance history window (must cover absolute-horizon presets up to 5Y + GSS lookbacks)
DEFAULT_DOWNLOAD_PERIOD: str = "5y"

# Streamlit / cache: refresh downloaded prices at most this often (seconds)
CACHE_TTL_SECONDS: int = 86_400
