"""Landing page — all channels, this-month snapshot."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.charts import overview_compare_chart
from dashboard.aggregations import (
    current_and_prior_month,
    forecast_customer_summary,
    monthly_channel_overview,
    overview_month_totals,
)
from dashboard.clv_summary_loader import load_clv_summary
from dashboard.format_utils import as_float, as_int, is_missing
from dashboard.channel_monthly_stats import (
    monthly_tracking_table,
    store_tracking_snapshot,
)
from dashboard.channel_segment_stats import has_order_channel_data
from dashboard.ui_theme import PINK, PURPLE, inject_css
from dashboard.validation_loader import load_validation, validation_warning_count
from shared.paths import CACHE_DIR


def _growth_html(delta, pct) -> str:
    _dash = '<div class="growth-box growth-flat"><div class="growth-abs">—</div></div>'
    try:
        if is_missing(delta):
            return _dash
        d = as_float(delta)
        if d != d:  # NaN
            return _dash
        sign = "+" if d > 0 else "-" if d < 0 else ""
        amount = f"{sign}€{abs(d):,.2f}" if d != 0 else "€0,00"
        cls = "growth-up" if d > 0 else "growth-down" if d < 0 else "growth-flat"
        pct_line = ""
        if not is_missing(pct):
            p = as_float(pct)
            if p == p:
                pct_line = f'<div class="growth-pct">{p:+.1f}%</div>'
        return (
            f'<div class="growth-box {cls}">'
            f'<div class="growth-abs">{amount}</div>'
            f"{pct_line}"
            f"</div>"
        )
    except (ValueError, TypeError, OverflowError):
        return _dash


def render_overview(df: pd.DataFrame, run_label: str) -> None:
    st.markdown(inject_css(), unsafe_allow_html=True)

    cur, _ = current_and_prior_month(df)
    month_label = pd.Timestamp(cur).strftime("%B %Y") if cur is not None else "onbekend"
    val = load_validation()
    warn_n = validation_warning_count(val)

    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,{PURPLE},{PINK});
             color:white;padding:1.2rem 1.5rem;border-radius:12px;margin-bottom:1rem;">
          <h1 class="dash-header" style="margin:0;font-size:1.5rem;">
            Overzicht — {month_label}
          </h1>
          <p class="dash-header" style="margin:0.3rem 0 0;opacity:0.9;font-size:0.85rem;">
            Alle acquisitiekanalen · feitelijke cijfers huidige maand
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    overview = monthly_channel_overview(df)
    totals = overview_month_totals(overview)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Kanalen", totals["n_channels"])
    with m2:
        st.metric("Actieve klanten", f"{totals['active_customers']:,}")
    with m3:
        st.metric("Gemiddelde CLV", f"€{totals['avg_clv']:,.2f}")
    with m4:
        st.metric("Omzet deze maand", f"€{totals['month_revenue']:,.0f}")

    if cur is not None and has_order_channel_data(CACHE_DIR):
        period = pd.Timestamp(cur).to_period("M")
        store = store_tracking_snapshot(period, period, CACHE_DIR)
        if store["orders_total"] > 0 and store["tracked_pct"] is not None:
            st.caption(
                f'Van alle Shopify-orders in {month_label}: '
                f'{store["tracked_pct"]:.0f}% getrackt · '
                f'{store["untracked_pct"]:.0f}% niet getrackt '
                f'({store["orders_tracked"]:,} van {store["orders_total"]:,})'
            )
            st.caption(
                f'Niet gekoppeld aan enig kanaal: '
                f'{store["orders_untracked"]:,} orders · '
                f'€{store["untracked_revenue"]:,.2f}'
            )

    if warn_n:
        st.warning(
            f"{warn_n} kanaal(len) met lage GA4-dekking t.o.v. Triple Whale. "
            "Bekijk validatie op de kanaaldetailpagina."
        )

    st.markdown("##### Kanalen deze maand")
    st.caption(
        "Klik **Trends bekijken** voor het trenddetail per kanaal. "
        "Gem. CLV = maandomzet ÷ actieve kopers deze maand."
    )

    for idx, row in overview.iterrows():
        c1, c2, c3, c4, c5 = st.columns([2.2, 1.2, 1.2, 1.2, 1.2])
        with c1:
            st.markdown(f"**{row['channel']}**")
            st.caption(f"{as_int(row['customers']):,} klanten in dit kanaal")
        with c2:
            st.metric("Actief deze maand", as_int(row["active_customers"]))
        with c3:
            st.metric("Gem. CLV", as_float(row["spend_per_customer"]), format="€%.2f")
        with c4:
            st.markdown("**Groei**")
            st.markdown(
                _growth_html(row["mom_clv_delta"], row["mom_clv_pct"]),
                unsafe_allow_html=True,
            )
        with c5:
            st.write("")
            if st.button("Trends bekijken →", key=f"open_ch_{idx}", use_container_width=True):
                st.session_state.selected_channel = row["channel"]
                st.session_state.page = "detail"
                st.rerun()

    st.plotly_chart(overview_compare_chart(overview), use_container_width=True)

    clv = load_clv_summary()
    if clv is not None:
        fc = forecast_customer_summary(df)
        st.markdown("##### CLV-prognose (BG/NBD model)")
        st.caption(
            f"Gebaseerd op {clv['n_total']:,} klanten · "
            "horizon 1 en 3 maanden · probabilistisch model"
        )

        def _cust_metric(label: str, block: dict) -> None:
            delta = block.get("delta")
            pct = block.get("delta_pct")
            if is_missing(delta):
                st.metric(label, "—")
                return
            sign = "+" if as_int(delta) > 0 else ""
            st.metric(
                label,
                f"{sign}{as_int(delta):,} klanten",
                delta=f"{as_float(pct):+.1f}%" if not is_missing(pct) else None,
            )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if clv.get("avg_clv_1m") is not None:
                st.metric("Verwachte gem. CLV (1 mnd)", f"€{clv['avg_clv_1m']:,.2f}")
        with c2:
            if clv.get("avg_clv_3m") is not None:
                st.metric("Verwachte gem. CLV (3 mnd)", f"€{clv['avg_clv_3m']:,.2f}")
        with c3:
            _cust_metric("Verwachte klantengroei (1 mnd)", fc.get("month_1", {}))
        with c4:
            _cust_metric("Verwachte klantengroei (3 mnd)", fc.get("month_3", {}))

        with st.expander("ℹ️ Hoe lees ik de CLV-prognose?"):
            growth_src = fc.get("source", "dashboard_table_flat")
            if growth_src == "mom_median":
                mom = fc.get("mom_delta")
                n_hist = fc.get("n_history_months", "?")
                growth_line = (
                    f"- **Klantengroei** = verwachte verandering in **actieve klanten** "
                    f"(zelfde definitie als 'Actief deze maand'). Gebaseerd op de mediane "
                    f"maandelijkse stijging/daling over de laatste {n_hist} maanden"
                    f"{f' (~{mom:+.0f} klanten/maand)' if mom is not None else ''}.\n"
                )
            else:
                growth_line = (
                    "- **Klantengroei** = verschil actieve klanten nu vs. vlakke prognose "
                    "in het dashboard (fallback).\n"
                )
            st.markdown(
                "- **Verwachte gem. CLV** = gemiddelde BG/NBD-voorspelling per klant "
                "(1 mnd direct uit model; 3 mnd = 30% van 12m-voorspelling).\n"
                f"{growth_line}"
                "- Geen 12-maandenprognose in dit overzicht — zie kanaaldetail voor trend."
            )

    with st.expander("ℹ️ GA4-dekking (Shopify vs GA4)"):
        st.markdown(
            "Hoeveel **Shopify-orders** hadden een **GA4 purchase-event** in die maand. "
            "Dit is store-wide — hetzelfde getal voor elk kanaal."
        )
        if cur is not None and has_order_channel_data(CACHE_DIR):
            store_tbl = monthly_tracking_table(CACHE_DIR, channel=None, n_months=6)
            if not store_tbl.empty:
                show = store_tbl.copy()
                show["Maand"] = show["year_month"].astype(str)
                show = show[["Maand", "order_count", "tracked_pct", "untracked_pct"]]
                show.columns = ["Maand", "Orders", "Getrackt %", "Niet getrackt %"]
                st.dataframe(show, hide_index=True, use_container_width=True)

    with st.expander("ℹ️ Hoe lees ik dit overzicht?"):
        st.markdown(
            "- **Deze maand** = laatste feitelijke maand in de data (geen prognose).\n"
            "- **Actief** = klanten die in die maand minstens één bestelling plaatsten.\n"
            "- **Gem. CLV** = maandomzet gedeeld door actieve klanten.\n"
            "- **Groei** = verschil gem. CLV t.o.v. vorige maand (€ absoluut + %).\n"
            "- **GA4-dekking** = van alle Shopify-orders: hoeveel had een GA4 purchase-event "
            "(store-wide, niet per kanaal).\n"
            "- **Triple Whale vs GA4** per kanaal staat op de kanaaldetailpagina.\n"
            "- Segmentverdeling en trend staan op de kanaaldetailpagina."
        )
