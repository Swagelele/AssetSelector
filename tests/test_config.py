"""Tests for capital_rotation.config — universe and strategy constants."""

from __future__ import annotations

from capital_rotation.config import (
    LOOKBACK_OPTIONS,
    TICKERS,
    ticker_label,
)


# ---------------------------------------------------------------------------
# TICKERS — expanded in this PR to include previously commented-out symbols
# ---------------------------------------------------------------------------

def test_tickers_is_tuple():
    assert isinstance(TICKERS, tuple)


def test_tickers_includes_core_symbols():
    for symbol in ("SPY", "QQQ", "GLD", "SLV", "USO", "CPER", "VEU"):
        assert symbol in TICKERS, f"{symbol!r} missing from TICKERS"


def test_tickers_includes_newly_added_symbols():
    """Symbols uncommented in this PR must all be present."""
    newly_added = ("IWM", "EEM", "BTC-USD", "ETH-USD", "SOL-USD", "TLT", "UUP", "BIL", "EURUSD=X", "USDPLN=X")
    for symbol in newly_added:
        assert symbol in TICKERS, f"{symbol!r} missing from TICKERS"


def test_tickers_count():
    """TICKERS should contain exactly 17 symbols after the PR expansion."""
    assert len(TICKERS) == 17


def test_tickers_no_duplicates():
    assert len(TICKERS) == len(set(TICKERS))


# ---------------------------------------------------------------------------
# LOOKBACK_OPTIONS — changed from (21, 63, 126) to (1, *range(5, 75, 5))
# ---------------------------------------------------------------------------

def test_lookback_options_is_tuple():
    assert isinstance(LOOKBACK_OPTIONS, tuple)


def test_lookback_options_starts_with_one():
    """New options start with 1 (daily) for maximum responsiveness."""
    assert LOOKBACK_OPTIONS[0] == 1


def test_lookback_options_contains_multiples_of_five():
    """After the initial 1, all values should be multiples of 5 from range(5, 75, 5)."""
    expected_range = list(range(5, 75, 5))
    for val in expected_range:
        assert val in LOOKBACK_OPTIONS, f"{val} missing from LOOKBACK_OPTIONS"


def test_lookback_options_does_not_include_old_defaults():
    """Old values 63 and 126 are no longer standalone defaults; 126 is absent."""
    assert 126 not in LOOKBACK_OPTIONS


def test_lookback_options_length():
    """(1, *range(5, 75, 5)) has 1 + 14 = 15 elements."""
    assert len(LOOKBACK_OPTIONS) == 15


def test_lookback_options_all_positive():
    assert all(v > 0 for v in LOOKBACK_OPTIONS)


def test_lookback_options_sorted_ascending():
    assert list(LOOKBACK_OPTIONS) == sorted(LOOKBACK_OPTIONS)


def test_lookback_options_max_value():
    """Maximum lookback in the new options is 70."""
    assert max(LOOKBACK_OPTIONS) == 70


# ---------------------------------------------------------------------------
# ticker_label — unchanged function, but label coverage for new tickers
# ---------------------------------------------------------------------------

def test_ticker_label_returns_symbol_for_unknown():
    assert ticker_label("UNKNOWN") == "UNKNOWN"


def test_ticker_label_new_tickers_have_labels():
    """Newly added tickers should resolve to human-readable display names."""
    newly_added = ("IWM", "EEM", "BTC-USD", "ETH-USD", "SOL-USD", "TLT", "UUP", "BIL", "EURUSD=X", "USDPLN=X")
    for symbol in newly_added:
        label = ticker_label(symbol)
        # Label must differ from the raw symbol (i.e. a proper display name exists)
        assert label != symbol, f"ticker_label({symbol!r}) returned the symbol itself; check TICKER_LABELS"