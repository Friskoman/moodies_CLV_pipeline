"""Drill-down page — trends and segments for one channel."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.aggregations import channel_summary, segment_counts, segment_value
from dashboard.channel_monthly_stats import (
    list_channels_by_revenue,
    monthly_channel_revenue,
)
from dashboard.channel_segment_stats import (
    channel_totals,
    has_order_channel_data,
    monthly_segment_trends,
    segment_summary,
)
from dashboard.period_picker import render_month_period_picker
from dashboard.charts import contribution_chart, forecast_chart
from dashboard.ui_theme import SEGMENT_DESCRIPTIONS, inject_css, ordered_segments
from dashboard.validation_loader import latest_validation_rows, load_validation
from shared.paths import CACHE_DIR


def _render_legacy_segments(
    df: pd.DataFrame,
    channel: str,
    ch_total: float,
    segs: pd.DataFrame,
    seg_vals: pd.DataFrame,
) -> None:
    clv_map = (
        seg_vals.set_index("segment")["total_clv"]
        if "total_clv" in seg_vals.columns else {}
    )
    for _, srow in segs.iterrows():
        seg = srow["segment"]
        n = int(srow["customers"])
        omzet = float(clv_map.get(seg, 0)) if hasattr(clv_map, "get") else 0.0
        pct = f"{omzet / ch_total * 100:.1f}%" if ch_total > 0 else "—"
        desc = SEGMENT_DESCRIPTIONS.get(seg, "")
        st.markdown(
            f'<div class="seg-card">'
            f'<div class="seg-name">{seg}</div>'
            f'<div class="seg-meta">{n:,} klanten · €{omzet:,.2f} ({pct})</div>'
            f'<div class="seg-meta">{desc}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def _month_label(period: pd.Period) -> str:
    ts = period.to_timestamp()
    months_nl = [
        "januari", "februari", "maart", "april", "mei", "juni",
        "juli", "augustus", "september", "oktober", "november", "december",
    ]
    return f"{months_nl[ts.month - 1].capitalize()} {ts.year}"


def _period_range_label(start: pd.Period | None, end: pd.Period | None) -> str:
    if start is None or end is None:
        return "—"
    if start == end:
        return _month_label(end)
    return f"{_month_label(start)} – {_month_label(end)}"


def _render_tw_validation_caption(channel: str) -> None:
    """Per-channel GA4 vs Triple Whale (validation window, not month picker)."""
    val = load_validation()
    if val is None or val.empty:
        st.caption("GA4 vs Triple Whale: geen validatierapport beschikbaar.")
        return
    ch_val = latest_validation_rows(val)
    ch_val = ch_val[ch_val["channel"] == channel]
    if ch_val.empty:
        st.caption(f"GA4 vs Triple Whale: geen validatiegegevens voor {channel}.")
        return
    row = ch_val.iloc[0]
    ga4_v = row.get("ga4_value")
    tw_v = row.get("tw_value")
    cov = row.get("coverage_pct")
    window = row.get("window_days", 30)
    if pd.notna(ga4_v) and pd.notna(tw_v) and pd.notna(cov):
        st.caption(
            f'GA4 vs Triple Whale (~{int(window)} dagen): '
            f'GA4 €{float(ga4_v):,.0f} · TW €{float(tw_v):,.0f} · '
            f'dekking {float(cov):.0f}%'
        )
        if row.get("missing_in_ga4"):
            st.caption("⚠ Kanaal ontbreekt in GA4 — TW ziet wel activiteit.")
    else:
        st.caption("GA4 vs Triple Whale: onvolledige validatiegegevens voor dit kanaal.")
    st.caption("Validatievenster is los van de maandkiezer hierboven.")


def render_channel_detail(df: pd.DataFrame, run_label: str) -> None:
    st.markdown(inject_css(), unsafe_allow_html=True)

    if st.button("← Terug naar overzicht"):
        st.session_state.page = "overview"
        st.rerun()

    use_full_channel = has_order_channel_data(CACHE_DIR)
    if use_full_channel:
        channels = list_channels_by_revenue(CACHE_DIR)
    else:
        channels = channel_summary(df)["channel"].tolist()

    if not channels:
        st.warning("Geen kanaaldata beschikbaar.")
        return

    if st.session_state.get("selected_channel") not in channels:
        st.session_state.selected_channel = channels[0]

    st.selectbox(
        "Kanaal",
        channels,
        index=channels.index(st.session_state.selected_channel),
        key="selected_channel",
    )
    channel = st.session_state.selected_channel

    trends_df: pd.DataFrame | None = None
    seg_summary: pd.DataFrame | None = None
    all_time_total = 0.0
    month_snap: dict | None = None
    monthly = pd.DataFrame()

    if use_full_channel:
        totals = channel_totals(channel, CACHE_DIR)
        seg_summary = segment_summary(channel, CACHE_DIR)
        trends_df = monthly_segment_trends(channel, CACHE_DIR)
        all_time_total = float(totals["total_revenue"])
        monthly = monthly_channel_revenue(channel, CACHE_DIR)
    else:
        st.warning(
            "Order-kanaaldata ontbreekt — segmenten tonen GA4-cohort (beperkte dekking). "
            "Draai `python -m dashboard.build_all` om volledige kanaalcijfers te laden."
        )
        ch_row = channel_summary(df)[channel_summary(df)["channel"] == channel].iloc[0]
        all_time_total = float(ch_row["total_clv"])

    st.markdown(f"### {channel}")
    st.caption(f"Laatste data-run: {run_label}")

    c1, c2 = st.columns([1, 2])
    with c1:
        if use_full_channel and not monthly.empty:
            month_snap = render_month_period_picker(channel, monthly, CACHE_DIR)

        if month_snap is not None:
            period_label = _period_range_label(
                month_snap.get("period_start"), month_snap.get("period_end")
            )
            n_months = int(month_snap.get("month_count", 1))
            if n_months <= 1:
                title = f"Omzet {period_label}"
            else:
                title = f"Omzet {period_label} ({n_months} maanden)"
            st.markdown(f"**{title}**")
            st.markdown(
                f'<p class="big-clv">€{month_snap["revenue"]:,.2f}</p>',
                unsafe_allow_html=True,
            )
            st.caption(
                f'{month_snap["order_count"]:,} orders · '
                f'gem. €{month_snap["avg_order_value"]:,.2f} per order'
            )
            if use_full_channel:
                _render_tw_validation_caption(channel)
        else:
            st.markdown("**Behaalde omzet dit kanaal**")
            st.markdown(
                f'<p class="big-clv">€{all_time_total:,.2f}</p>',
                unsafe_allow_html=True,
            )
            st.caption("All-time (geen maanddata beschikbaar)")

        if use_full_channel and month_snap is None:
            _render_tw_validation_caption(channel)

        with st.popover("ℹ️ Hoe berekend?"):
            if use_full_channel:
                st.markdown(
                    "**Omzet** = feitelijke orderomzet (GA4 per order).\n\n"
                    "**Enkele maand:** kies één maand via chips of dropdown.\n\n"
                    "**Periode:** kies van- en tot-maand (vlucht-style); "
                    "opeenvolgende maanden worden opgeteld.\n\n"
                    "**GA4 vs Triple Whale** = per kanaal: hoeveel omzet GA4 ziet t.o.v. TW "
                    "(validatievenster ~30 dagen, los van maandkiezer).\n\n"
                    "**Store-wide GA4-dekking** (Shopify vs GA4) staat op het **overzicht**.\n\n"
                    "**All-time segmenten** = globale K-5 waardesegmenten over alle orders "
                    "in dit kanaal.\n\n"
                    "Orders zonder GA4-match → kanaal **Niet getrackt** (niet Direct)."
                )
            else:
                st.markdown(
                    "Som van feitelijke orderomzet (GA4-cohort, beperkte dekking)."
                )

    with c2:
        st.markdown("**Klanten per segment (all-time)**")
        if use_full_channel and seg_summary is not None and not seg_summary.empty:
            for seg in ordered_segments(seg_summary["segment"].tolist()):
                srow = seg_summary[seg_summary["segment"] == seg].iloc[0]
                n = int(srow["customers"])
                omzet = float(srow["total_revenue"])
                pct = f"{float(srow['pct_of_channel']):.1f}%"
                avg_seg = float(srow["avg_revenue_per_customer"])
                desc = SEGMENT_DESCRIPTIONS.get(seg, "")
                st.markdown(
                    f'<div class="seg-card">'
                    f'<div class="seg-name">{seg}</div>'
                    f'<div class="seg-meta">'
                    f"{n:,} klanten · €{omzet:,.2f} ({pct}) · "
                    f"gem. €{avg_seg:,.2f}/klant"
                    f"</div>"
                    f'<div class="seg-meta">{desc}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        elif not use_full_channel:
            _render_legacy_segments(
                df, channel, all_time_total,
                segment_counts(df, channel),
                segment_value(df, channel),
            )

    st.markdown("##### Besteding per actieve klant per maand")

    if use_full_channel and trends_df is not None and not trends_df.empty:
        seg_list = ordered_segments(trends_df["segment"].unique().tolist())
    else:
        seg_list = ordered_segments(
            df.loc[df["channel"] == channel, "segment"].unique().tolist()
        )

    if seg_list:
        seg_choice = st.pills(
            "Segment",
            seg_list,
            selection_mode="single",
            key=f"forecast_segment_{channel}",
        )

        st.caption(
            "Geen selectie = alle segmenten (zonder schaduw). "
            "Kies één segment voor detail + min–max band. "
            "Vast = feitelijk · stippel = prognose."
        )
        st.plotly_chart(
            forecast_chart(
                df, channel,
                trends=trends_df if use_full_channel else None,
                focus_segment=seg_choice,
            ),
            use_container_width=True,
        )

    st.markdown("##### Behaalde omzet per segment (all-time)")
    st.plotly_chart(
        contribution_chart(
            df, channel,
            summary=seg_summary if use_full_channel else None,
            ch_total=all_time_total,
        ),
        use_container_width=True,
    )

    with st.expander("ℹ️ Data & tracking (GA4)"):
        st.markdown(
            "- **Bron:** GA4 purchase-events (BigQuery), gekoppeld aan Shopify via "
            "`transaction_id`.\n"
            "- **Store-wide dekking** (Shopify vs GA4) → zie **Overzicht**.\n"
            "- **Cookie-toestemming:** niet-getrackte orders → kanaal **Niet getrackt**.\n"
            "- **Direct / Onbekend** = alleen orders waar GA4 expliciet direct/(none) rapporteert."
        )

    with st.expander("ℹ️ Uitleg grafieken"):
        st.markdown(
            "- **Lijn**: maandelijkse besteding per actieve klant (GA4-kanaal, max. 3 maanden prognose).\n"
            "- **Staaf**: all-time omzet per segment (som = all-time kanaaltotaal).\n"
            "- Segmenten = waarde & loyaliteit (K=5, niet recentheid)."
        )

    with st.expander("Kanaalvalidatie (GA4 vs Triple Whale)"):
        val = load_validation()
        if val is None or val.empty:
            st.info("Geen validatierapport beschikbaar.")
        else:
            ch_val = latest_validation_rows(val)
            ch_val = ch_val[ch_val["channel"] == channel]
            if ch_val.empty:
                st.info(f"Geen validatiegegevens voor {channel}.")
            else:
                row = ch_val.iloc[0]
                cov = row.get("coverage_pct")
                cov_txt = f"{cov:.1f}%" if pd.notna(cov) else "—"
                mist = "ja — lage GA4-dekking" if row.get("missing_in_ga4") else "nee"
                st.markdown(
                    f"**GA4-dekking:** {cov_txt}  \n"
                    f"**Status:** {mist}"
                )
