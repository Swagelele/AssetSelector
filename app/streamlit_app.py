"""Streamlit dashboard — imports capital_rotation only through data/engine/config."""

from __future__ import annotations

import colorsys
import hashlib
import html
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Allow `streamlit run app/streamlit_app.py` without install if repo root is on PYTHONPATH
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from capital_rotation.absolute_perf import (  # noqa: E402
    PERFORMANCE_HORIZON_ORDER,
    PERFORMANCE_HORIZON_TRADING_DAYS,
    breadth_stats,
    equal_weight_index_path,
    slice_window,
    total_return_fraction,
)
from capital_rotation.config import (  # noqa: E402
    CACHE_TTL_SECONDS,
    CHART_TRADING_DAYS,
    DEFAULT_DOWNLOAD_PERIOD,
    LOOKBACK_OPTIONS,
    TICKERS,
    ticker_label,
)
from capital_rotation.data import fetch_close_matrix  # noqa: E402
from capital_rotation.engine import (  # noqa: E402
    compute_returns_and_gss,
    leaderboard_from_gss,
    pairwise_breakdown_latest,
    relative_strength_ratio,
)
from capital_rotation.portfolio import suggest_portfolio  # noqa: E402


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner="Loading market data…")
def _load_prices_cached(period: str, tickers_tuple: tuple[str, ...]):
    return fetch_close_matrix(tickers_tuple, period=period)


def _gss_to_rgb(gss: float) -> tuple[int, int, int]:
    """Map GSS in [0, 100] to RGB: red (weak) → green (strong) via HSV hue sweep."""
    t = max(0.0, min(100.0, float(gss))) / 100.0
    # HSV: hue 0 = red, 1/3 = green (matplotlib / colorsys convention)
    h = t * (1.0 / 3.0)
    s, v = 0.66, 0.93
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def _contrasting_text_color(rgb: tuple[int, int, int]) -> str:
    r, g, b = (x / 255.0 for x in rgb)
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#111827" if luminance > 0.58 else "#f9fafb"


def _strength_tiles_html(leaderboard: pd.DataFrame, *, label_for) -> str:
    cells = [
        '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(148px,1fr));gap:12px;">'
    ]
    for _, row in leaderboard.iterrows():
        gss = float(row["Current GSS"])
        rgb = _gss_to_rgb(gss)
        bg = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
        fg = _contrasting_text_color(rgb)
        raw_sym = str(row["Ticker"])
        ticker = html.escape(raw_sym)
        title = html.escape(label_for(raw_sym))
        sig = html.escape(str(row["Signal"]))
        rank = int(row["Rank"])
        delta = row["Monthly Change"]
        if pd.isna(delta):
            delta_s = "—"
        else:
            delta_s = f"{float(delta):+.2f}"
        delta_s = html.escape(delta_s)
        gss_s = html.escape(f"{gss:.1f}")
        cells.append(
            f'<div style="background:{bg};color:{fg};border-radius:12px;padding:14px 12px'
            f";box-shadow:0 2px 10px rgba(0,0,0,0.14);min-height:128px"
            f';border:1px solid rgba(0,0,0,0.06);font-family:system-ui,-apple-system,sans-serif">'
            f'<div style="font-size:0.72rem;opacity:0.88;font-weight:600">Rank {rank}</div>'
            f'<div style="font-weight:800;font-size:1.05rem;margin:6px 0 0;letter-spacing:-0.02em">'
            f"{ticker}</div>"
            f'<div style="font-size:0.76rem;font-weight:600;opacity:0.88;line-height:1.25;margin:4px 0 2px">'
            f"{title}</div>"
            f'<div style="font-size:1.45rem;font-weight:900;letter-spacing:-0.03em;line-height:1.1">'
            f"{gss_s}"
            f'<span style="font-size:0.55em;font-weight:700;opacity:0.85;margin-left:3px">GSS</span></div>'
            f'<div style="font-size:0.82rem;opacity:0.9;margin-top:6px">Δ 1m: {delta_s}</div>'
            f'<div style="font-size:0.7rem;margin-top:8px;font-weight:700;'
            f'text-transform:uppercase;letter-spacing:0.07em;opacity:0.92">{sig}</div>'
            f"</div>"
        )
    cells.append("</div>")
    return "".join(cells)


def _tickers_sorted_for_ui(columns: pd.Index, label_for) -> list[str]:
    cols = list(columns)
    return sorted(cols, key=lambda s: (label_for(s).lower(), s))


def _outcome_color(outcome: str) -> str:
    return {"WIN": "#16a34a", "LOSE": "#dc2626", "TIE": "#64748b"}.get(outcome, "#64748b")


def _universe_widget_suffix(tickers: tuple[str, ...]) -> str:
    """Stable id so Streamlit widgets reset when TICKERS changes (avoids stale session state)."""
    return hashlib.md5(",".join(tickers).encode()).hexdigest()[:12]


def main():
    """
    Render the Monthly Capital Rotation Streamlit dashboard and manage its interactive controls and visualizations.
    
    This function configures the page and sidebar, loads cached price data, computes returns and Global Strength Score (GSS), and presents multiple interactive sections including:
    - Absolute performance and an equal-weight basket view with optional constituent lines.
    - A leaderboard "tape" showing GSS tiles and monthly deltas.
    - Pairwise "Focus vs universe" peer comparisons with a spread bar chart.
    - GSS time-series plots over a recent window.
    - Relative-strength (A vs B) ratio plots over selectable windows.
    - Suggested portfolio weights based on a GSS/volatility blend with sliders for max positions and volatility window.
    
    Side effects:
    - Renders Streamlit UI components and Plotly charts.
    - May clear the cached price loader and trigger a rerun when the user presses the refresh button.
    - May call Streamlit control-flow helpers (e.g., st.stop) to halt rendering on error.
    """
    st.set_page_config(page_title="Monthly Capital Rotation", layout="wide")
    st.title("Monthly Capital Rotation Dashboard")
    st.caption(
        "Global Strength Score (GSS): pairwise X-day momentum wins vs all other assets. "
        "Monthly change uses a fixed 21-trading-day lag on GSS."
    )

    if st.sidebar.button("Refresh data now"):
        _load_prices_cached.clear()
        st.rerun()

    lookback = st.sidebar.select_slider(
        "Momentum lookback (trading days)",
        options=list(LOOKBACK_OPTIONS),
        value=20,
        help="Shorter = more responsive; longer = more conservative (noise filter).",
    )
    st.sidebar.caption(
        f"Prices refresh at most every {CACHE_TTL_SECONDS // 3600} hours (cached). "
        "Use the button above to force a new download."
    )
    st.sidebar.caption(
        "Universe: in `config.py`, comment out any `TICKERS` line with `#` to drop it from the app."
    )

    _wk = _universe_widget_suffix(TICKERS)

    prices = _load_prices_cached(DEFAULT_DOWNLOAD_PERIOD, TICKERS)
    missing = [t for t in TICKERS if t not in prices.columns]
    if missing:
        st.warning(f"No row data for these tickers after alignment: {', '.join(missing)}")

    sorted_ui_tickers = _tickers_sorted_for_ui(prices.columns, ticker_label)

    st.subheader("Absolute performance & equal-weight basket")
    st.caption(
        "Total returns on **adjusted** closes — **absolute** direction, not pairwise rank. "
        "The equal-weight line averages each selected series rebased to **100** at the window start; "
        "it is a simple aggregate over your pick, not a tradable index."
    )
    abs_horizon = st.selectbox(
        "Horizon",
        options=list(PERFORMANCE_HORIZON_ORDER),
        index=3,
        help="Approximate trading days in the window (capped by available history).",
        key=f"abs_horizon_{_wk}",
    )
    abs_pick = st.multiselect(
        "Assets to include",
        options=sorted_ui_tickers,
        default=list(sorted_ui_tickers),
        format_func=lambda s: f"{ticker_label(s)} · {s}",
        key=f"abs_pick_{_wk}",
    )
    show_abs_lines = st.checkbox(
        "Show constituent rebased lines (each to 100 at window start)",
        value=False,
        key=f"abs_show_lines_{_wk}",
    )
    if not abs_pick:
        abs_pick = list(sorted_ui_tickers)
    abs_prices = prices[[c for c in abs_pick if c in prices.columns]].dropna(how="any")
    if abs_prices.shape[1] < 1 or len(abs_prices) < 2:
        st.info("Need at least one asset and two aligned dates for absolute performance.")
    else:
        try:
            n_td = PERFORMANCE_HORIZON_TRADING_DAYS[abs_horizon]
            win = slice_window(abs_prices, n_td)
            per_tr = total_return_fraction(win)
            br = breadth_stats(per_tr)
            ew_path = equal_weight_index_path(win)
            ew_tot_pct = float(ew_path.iloc[-1] / ew_path.iloc[0] - 1.0) * 100.0
        except ValueError as abs_err:
            st.warning(str(abs_err))
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Equal-weight total return", f"{ew_tot_pct:+.2f}%")
            m2.metric("Breadth (positive / total)", f"{br['positive']} / {br['total']}")
            m3.metric("Share positive", f"{br['breadth_pct'] * 100:.1f}%")
            tbl = pd.DataFrame(
                {
                    "Ticker": per_tr.index,
                    "Name": [ticker_label(str(t)) for t in per_tr.index],
                    "Total return %": per_tr.values * 100.0,
                }
            )
            st.dataframe(
                tbl.sort_values("Total return %", ascending=False, ignore_index=True),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Total return %": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            fig_abs = go.Figure()
            fig_abs.add_trace(
                go.Scatter(
                    x=ew_path.index,
                    y=ew_path.values,
                    mode="lines",
                    name="Equal-weight basket",
                    line=dict(width=3, color="#0f766e"),
                )
            )
            if show_abs_lines:
                base = win.iloc[0]
                for col in win.columns:
                    series = win[col] / float(base[col]) * 100.0
                    fig_abs.add_trace(
                        go.Scatter(
                            x=series.index,
                            y=series.values,
                            mode="lines",
                            name=f"{ticker_label(col)} · {col}",
                            line=dict(width=1.1),
                            opacity=0.55,
                        )
                    )
            fig_abs.add_hline(
                y=100.0,
                line_dash="dash",
                line_color="rgba(0,0,0,0.35)",
                annotation_text="Start = 100",
            )
            fig_abs.update_layout(
                title=f"Equal-weight path ({abs_horizon} window)",
                yaxis_title="Rebased level (start = 100)",
                xaxis_title="Date",
                height=460,
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=40, r=40, t=48, b=40),
            )
            st.plotly_chart(fig_abs, use_container_width=True)

    try:
        returns, gss = compute_returns_and_gss(prices, lookback)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    leaderboard = leaderboard_from_gss(gss)
    default_top5 = leaderboard.head(5)["Ticker"].tolist()

    st.subheader("Tape — cross-market relative strength")
    st.caption(
        "Tiles ordered by rank. Color is a **red → green gradient** from Global Strength Score "
        "(0 = losing most pairwise momentum duels, 100 = winning them). "
        "Δ 1m is GSS vs 21 sessions ago."
    )
    st.markdown(_strength_tiles_html(leaderboard, label_for=ticker_label), unsafe_allow_html=True)

    st.subheader("Focus vs universe")
    st.caption(
        f"Latest date: **{returns.index[-1].date()}** — same **{lookback}-day** total return window as GSS. "
        "**Outcome** = whether the focus asset’s return beats the peer (strict). "
        "**Spread (pp)** = focus return minus peer return, in percentage points."
    )
    focus_asset = st.selectbox(
        "Focus asset",
        options=sorted_ui_tickers,
        format_func=lambda s: f"{ticker_label(s)} · {s}",
        key=f"pairwise_focus_{_wk}",
    )
    peer_table = pairwise_breakdown_latest(returns, focus_asset)
    peer_display = peer_table.copy()
    peer_display.insert(1, "Peer name", peer_display["Peer"].map(ticker_label))

    c_tbl, c_bar = st.columns((1.15, 1.0))
    with c_tbl:
        st.dataframe(
            peer_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Peer": st.column_config.TextColumn("Peer"),
                "Peer name": st.column_config.TextColumn("Peer name"),
                "Outcome": st.column_config.TextColumn("W / L"),
                "Focus_ret_pct": st.column_config.NumberColumn(
                    f"Focus {lookback}d %", format="%.2f"
                ),
                "Peer_ret_pct": st.column_config.NumberColumn(
                    f"Peer {lookback}d %", format="%.2f"
                ),
                "Spread_pp": st.column_config.NumberColumn("Spread (pp)", format="%.2f"),
            },
        )
    with c_bar:
        fig_bar = go.Figure(
            go.Bar(
                x=peer_table["Peer"],
                y=peer_table["Spread_pp"],
                marker_color=[_outcome_color(o) for o in peer_table["Outcome"]],
                text=peer_table["Outcome"],
                textposition="outside",
                hovertemplate=(
                    "%{x}<br>Spread: %{y:.2f} pp<br><extra></extra>"
                ),
            )
        )
        la = ticker_label(focus_asset)
        fig_bar.update_layout(
            title=f"Spread vs peers — {la} ({focus_asset})",
            xaxis_title="Peer",
            yaxis_title="Spread (percentage points)",
            height=440,
            showlegend=False,
            margin=dict(l=40, r=20, t=50, b=80),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("GSS over time — pick assets")
    st.caption(
        f"Global Strength Score paths over the last **{CHART_TRADING_DAYS}** trading sessions. "
        "Default selection: current top 5 by GSS."
    )
    gss_window = gss.tail(CHART_TRADING_DAYS)
    pick_default = [t for t in default_top5 if t in gss_window.columns]
    selected_gss = st.multiselect(
        "Assets to plot",
        options=sorted_ui_tickers,
        default=pick_default or sorted_ui_tickers[:5],
        format_func=lambda s: f"{ticker_label(s)} · {s}",
        key=f"gss_multiselect_{_wk}",
    )
    valid_syms = set(sorted_ui_tickers)
    selected_gss = [c for c in selected_gss if c in valid_syms]
    if not selected_gss:
        st.warning("Choose at least one asset.")
        selected_gss = pick_default[:1] if pick_default else [sorted_ui_tickers[0]]
    plot_gss = gss_window[[c for c in selected_gss if c in gss_window.columns]]
    fig = go.Figure()
    for col in plot_gss.columns:
        leg = f"{ticker_label(col)} · {col}"
        fig.add_trace(
            go.Scatter(
                x=plot_gss.index,
                y=plot_gss[col],
                mode="lines",
                name=leg,
            )
        )
    fig.update_layout(
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=40, b=40),
        yaxis_title="GSS",
        xaxis_title="Date",
        hovermode="x unified",
        title="Pairwise momentum rank score (higher = beating more peers that day)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Relative strength — asset A vs asset B")
    st.caption(
        "Line = **(A/A₀) ÷ (B/B₀)** after aligning dates. Start of the chosen window = 1. "
        "**Above 1** ⇒ A has outperformed B cumulatively over that window."
    )
    rs_window = st.radio(
        "Price window",
        ("Full cached history", "Last ~1 year (252 sessions)"),
        horizontal=True,
        key=f"rs_window_{_wk}",
    )
    px = prices if rs_window.startswith("Full") else prices.tail(252)
    ca, cb = st.columns(2)
    with ca:
        asset_a = st.selectbox(
            "Asset A (numerator)",
            options=sorted_ui_tickers,
            format_func=lambda s: f"{ticker_label(s)} · {s}",
            key=f"rs_a_{_wk}",
        )
    with cb:
        others_b = [t for t in sorted_ui_tickers if t != asset_a]
        default_b = others_b[0] if others_b else sorted_ui_tickers[0]
        asset_b = st.selectbox(
            "Asset B (denominator)",
            options=others_b if others_b else sorted_ui_tickers,
            index=0 if others_b else 0,
            format_func=lambda s: f"{ticker_label(s)} · {s}",
            key=f"rs_b_{_wk}",
        )
    if asset_a == asset_b:
        st.info("Choose two different tickers for A and B.")
    else:
        try:
            rs_series = relative_strength_ratio(px, asset_a, asset_b)
        except ValueError as err:
            st.error(str(err))
        else:
            fig_rs = go.Figure(
                go.Scatter(
                    x=rs_series.index,
                    y=rs_series.values,
                    mode="lines",
                    name="A/B",
                    line=dict(width=2),
                )
            )
            fig_rs.add_hline(
                y=1.0,
                line_dash="dash",
                line_color="rgba(0,0,0,0.45)",
                annotation_text="Parity (1.0)",
                annotation_position="right",
            )
            fig_rs.update_layout(
                title=(
                    f"{ticker_label(asset_a)} ({asset_a}) vs "
                    f"{ticker_label(asset_b)} ({asset_b})"
                ),
                yaxis_title="Relative strength (A/B)",
                xaxis_title="Date",
                height=440,
                margin=dict(l=40, r=40, t=56, b=40),
                hovermode="x unified",
            )
            st.plotly_chart(fig_rs, use_container_width=True)


    st.subheader("Suggested portfolio weights")
    st.caption(
        "Blended allocation using GSS momentum tilt (60%) and inverse-volatility (40%). "
        "Only assets with GSS ≥ 30 are eligible. Capped at 35% per position."
    )
    col_top, col_vol = st.columns(2)
    with col_top:
        pw_top_n = st.slider("Max positions", min_value=3, max_value=len(TICKERS), value=8, key=f"pw_top_{_wk}")
    with col_vol:
        pw_vol_window = st.slider("Volatility window (days)", min_value=21, max_value=126, value=63, key=f"pw_vol_{_wk}")

    try:
        portfolio_df = suggest_portfolio(
            prices, gss, top_n=pw_top_n, vol_window=pw_vol_window
        )
    except (ValueError, KeyError) as pw_err:
        st.warning(str(pw_err))
    else:
        if portfolio_df.empty:
            st.info("No assets meet the minimum GSS threshold (30).")
        else:
            portfolio_df.insert(1, "Name", portfolio_df["Ticker"].map(ticker_label))
            st.dataframe(
                portfolio_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "GSS": st.column_config.NumberColumn(format="%.1f"),
                    "Volatility": st.column_config.NumberColumn(format="%.2f"),
                    "Weight_pct": st.column_config.NumberColumn("Weight %", format="%.2f"),
                },
            )
            fig_pie = go.Figure(go.Pie(
                labels=portfolio_df["Ticker"],
                values=portfolio_df["Weight_pct"],
                textinfo="label+percent",
                hole=0.35,
            ))
            fig_pie.update_layout(
                title="Suggested allocation",
                height=400,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    ttl_td = timedelta(seconds=CACHE_TTL_SECONDS)
    st.caption(f"Daily bars (interval 1d). Cache TTL: {ttl_td}.")


if __name__ == "__main__":
    main()
