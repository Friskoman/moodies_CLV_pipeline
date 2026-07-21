"""Month period picker — chips + dropdowns (kanaaldetail)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.channel_monthly_stats import channel_period_snapshot
from shared.paths import CACHE_DIR

PILL_COUNT = 6


def _month_label_long(period: pd.Period) -> str:
    ts = period.to_timestamp()
    months_nl = [
        "januari", "februari", "maart", "april", "mei", "juni",
        "juli", "augustus", "september", "oktober", "november", "december",
    ]
    return f"{months_nl[ts.month - 1].capitalize()} {ts.year}"


def _month_label_short(period: pd.Period) -> str:
    ts = period.to_timestamp()
    months_short = [
        "Jan", "Feb", "Mrt", "Apr", "Mei", "Jun",
        "Jul", "Aug", "Sep", "Okt", "Nov", "Dec",
    ]
    return f"{months_short[ts.month - 1]} '{ts.year % 100:02d}"


def render_month_period_picker(
    channel: str,
    monthly: pd.DataFrame,
    cache_dir: Path = CACHE_DIR,
) -> dict | None:
    """Flight-style month picker: single month or van–tot range."""
    if monthly.empty:
        return None

    periods: list[pd.Period] = monthly["year_month"].tolist()
    labels_long = [_month_label_long(p) for p in periods]
    labels_short = [_month_label_short(p) for p in periods]
    long_to_period = dict(zip(labels_long, periods))
    short_to_long = dict(zip(labels_short, labels_long))
    recent_short = labels_short[-PILL_COUNT:]

    mode = st.segmented_control(
        "Weergave",
        options=["Enkele maand", "Periode"],
        default="Enkele maand",
        key=f"period_mode_{channel}",
    )

    if mode == "Enkele maand":
        st.caption("Snelkeuze")
        pill_short = st.pills(
            "single_pills",
            recent_short,
            selection_mode="single",
            default=recent_short[-1],
            key=f"pill_single_{channel}",
            label_visibility="collapsed",
        )
        default_long = short_to_long.get(pill_short, labels_long[-1]) if pill_short else labels_long[-1]
        idx = labels_long.index(default_long) if default_long in labels_long else len(labels_long) - 1
        chosen_long = st.selectbox(
            "Maand",
            labels_long,
            index=idx,
            key=f"month_single_{channel}",
        )
        if pill_short and pill_short in short_to_long:
            chosen_long = short_to_long[pill_short]
        period = long_to_period[chosen_long]
        return channel_period_snapshot(channel, period, period, cache_dir)

    st.caption("Van – tot (opeenvolgende maanden)")
    pill_row = st.columns(2)
    with pill_row[0]:
        st.markdown("**Van**")
        van_short = st.pills(
            "van_pills",
            recent_short,
            selection_mode="single",
            default=recent_short[0],
            key=f"pill_van_{channel}",
            label_visibility="collapsed",
        )
    with pill_row[1]:
        st.markdown("**Tot**")
        tot_short = st.pills(
            "tot_pills",
            recent_short,
            selection_mode="single",
            default=recent_short[-1],
            key=f"pill_tot_{channel}",
            label_visibility="collapsed",
        )

    van_default = short_to_long.get(van_short, labels_long[0]) if van_short else labels_long[0]
    tot_default = short_to_long.get(tot_short, labels_long[-1]) if tot_short else labels_long[-1]
    van_idx = labels_long.index(van_default) if van_default in labels_long else 0
    tot_idx = labels_long.index(tot_default) if tot_default in labels_long else len(labels_long) - 1

    pick_row = st.columns(2)
    with pick_row[0]:
        van_long = st.selectbox(
            "Van maand",
            labels_long,
            index=van_idx,
            key=f"month_van_{channel}",
            label_visibility="visible",
        )
    with pick_row[1]:
        tot_long = st.selectbox(
            "Tot maand",
            labels_long,
            index=tot_idx,
            key=f"month_tot_{channel}",
            label_visibility="visible",
        )

    if van_short and van_short in short_to_long:
        van_long = short_to_long[van_short]
    if tot_short and tot_short in short_to_long:
        tot_long = short_to_long[tot_short]

    start = long_to_period[van_long]
    end = long_to_period[tot_long]
    if start > end:
        st.caption("Van ligt na tot — range automatisch omgedraaid.")
    return channel_period_snapshot(channel, start, end, cache_dir)
