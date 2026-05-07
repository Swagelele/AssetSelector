"""Headless snapshot: JSON or plain table. Safe for cron / future Telegram (no Streamlit)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Dev layout: …/src/capital_rotation/run_snapshot.py — ensure `src` is on sys.path if needed
_SRC_PARENT = Path(__file__).resolve().parent.parent
if _SRC_PARENT.name == "src" and str(_SRC_PARENT) not in sys.path:
    sys.path.insert(0, str(_SRC_PARENT))

from capital_rotation.config import DEFAULT_DOWNLOAD_PERIOD, LOOKBACK_OPTIONS  # noqa: E402
from capital_rotation.data import fetch_close_matrix  # noqa: E402
from capital_rotation.engine import build_snapshot  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute GSS leaderboard from yfinance (no UI). "
        "Extend with your own notifier (e.g. Telegram) by importing build_snapshot."
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=63,
        help=f"Momentum window in trading days (default 63). Common: {list(LOOKBACK_OPTIONS)}",
    )
    parser.add_argument(
        "--period",
        default=DEFAULT_DOWNLOAD_PERIOD,
        help="yfinance period string (default from config).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "table"),
        default="json",
        help="json: records array; table: fixed-width text (no extra deps).",
    )
    args = parser.parse_args(argv)

    if args.lookback < 1:
        print("lookback must be >= 1", file=sys.stderr)
        return 2

    close = fetch_close_matrix(period=args.period)
    leaderboard, _chart = build_snapshot(close, args.lookback)

    if args.format == "json":
        print(json.dumps(leaderboard.to_dict(orient="records"), indent=2))
    else:
        print(leaderboard.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
