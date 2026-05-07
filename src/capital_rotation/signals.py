"""Signal labels from monthly GSS delta — no Streamlit."""

from __future__ import annotations

from capital_rotation.config import SIGNAL_STRENGTHEN_THRESHOLD, SIGNAL_WEAKEN_THRESHOLD


def classify_delta(delta: float) -> str:
    if delta > SIGNAL_STRENGTHEN_THRESHOLD:
        return "STRENGTHENING"
    if delta < SIGNAL_WEAKEN_THRESHOLD:
        return "WEAKENING"
    return "STABLE"
