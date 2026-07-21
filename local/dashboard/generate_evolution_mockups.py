"""Generate dashboard evolution mockups — v3 uses real parquet data when available.

Run:
    ..\\.venv_moodies\\Scripts\\python.exe dashboard/generate_evolution_mockups.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = Path(__file__).resolve().parents[2] / "screenshots" / "dashboard_evolution"
PURPLE = "#5B2D7E"
PINK = "#E8669A"
LAVENDER = "#F5F2F8"
W, H = 14.4, 9.0
DPI = 120


@dataclass
class OverviewSnapshot:
    month_label: str
    n_channels: int
    active_customers: int
    avg_clv: float
    month_revenue: float
    tracked_pct: float | None
    untracked_pct: float | None
    orders_tracked: int | None
    orders_total: int | None
    untracked_orders: int | None
    untracked_revenue: float | None
    warn_n: int
    channels: list[dict]
    clv_1m: float | None
    clv_3m: float | None
    growth_1m: int | None
    growth_1m_pct: float | None
    growth_3m: int | None
    growth_3m_pct: float | None
    clv_n_total: int | None


def _load_real_snapshot() -> OverviewSnapshot | None:
    try:
        from dashboard.data_loader import load_dashboard, PARQUET_PATH
        from dashboard.aggregations import (
            current_and_prior_month,
            forecast_customer_summary,
            monthly_channel_overview,
            overview_month_totals,
        )
        from dashboard.clv_summary_loader import load_clv_summary
        from dashboard.channel_monthly_stats import store_tracking_snapshot
        from dashboard.channel_segment_stats import has_order_channel_data
        from dashboard.validation_loader import load_validation, validation_warning_count
        from shared.paths import CACHE_DIR

        if not PARQUET_PATH.exists():
            return None

        df = load_dashboard()
        cur, _ = current_and_prior_month(df)
        month_label = pd.Timestamp(cur).strftime("%B %Y") if cur is not None else "onbekend"
        overview = monthly_channel_overview(df)
        totals = overview_month_totals(overview)
        clv = load_clv_summary() or {}
        fc = forecast_customer_summary(df)
        warn_n = validation_warning_count(load_validation())

        store = {}
        if cur is not None and has_order_channel_data(CACHE_DIR):
            period = pd.Timestamp(cur).to_period("M")
            store = store_tracking_snapshot(period, period, CACHE_DIR)

        channels = []
        for _, row in overview.head(5).iterrows():
            channels.append({
                "name": str(row["channel"]),
                "cohort_customers": int(row.get("customers", 0) or 0),
                "active": int(row.get("active_customers", 0) or 0),
                "gem_clv": float(row.get("spend_per_customer", 0) or 0),
                "mom_delta": row.get("mom_clv_delta"),
                "mom_pct": row.get("mom_clv_pct"),
            })

        m1 = fc.get("month_1", {})
        m3 = fc.get("month_3", {})

        return OverviewSnapshot(
            month_label=month_label,
            n_channels=int(totals["n_channels"]),
            active_customers=int(totals["active_customers"]),
            avg_clv=float(totals["avg_clv"]),
            month_revenue=float(totals["month_revenue"]),
            tracked_pct=store.get("tracked_pct"),
            untracked_pct=store.get("untracked_pct"),
            orders_tracked=store.get("orders_tracked"),
            orders_total=store.get("orders_total"),
            untracked_orders=store.get("orders_untracked"),
            untracked_revenue=store.get("untracked_revenue"),
            warn_n=warn_n,
            channels=channels,
            clv_1m=clv.get("avg_clv_1m"),
            clv_3m=clv.get("avg_clv_3m"),
            growth_1m=m1.get("delta"),
            growth_1m_pct=m1.get("delta_pct"),
            growth_3m=m3.get("delta"),
            growth_3m_pct=m3.get("delta_pct"),
            clv_n_total=clv.get("n_total"),
        )
    except Exception as exc:
        print("Kon echte data niet laden:", exc)
        return None


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _browser_chrome(ax, url: str) -> None:
    """Intentionally empty — no OS/browser chrome in portfolio mockups."""
    return


def _metric_box(ax, x, y, w, h, label, value, border="#C9BFD6", val_color="#111"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
        transform=ax.transAxes, facecolor="#FFF", edgecolor=border, linewidth=0.8,
    ))
    ax.text(x + w / 2, y + h * 0.72, label, ha="center", va="center", fontsize=6.5, color="#666", transform=ax.transAxes)
    ax.text(x + w / 2, y + h * 0.32, value, ha="center", va="center", fontsize=10, fontweight="bold", color=val_color, transform=ax.transAxes)


def _eur(val: float, decimals: int = 2) -> str:
    s = f"{val:,.{decimals}f}"
    return "€" + s.replace(",", "X").replace(".", ",").replace("X", ".")


def _int_nl(val: int) -> str:
    return f"{val:,}".replace(",", ".")


def _growth_text(delta, pct) -> tuple[str, str, str]:
    if delta is None or (isinstance(delta, float) and np.isnan(delta)):
        return "—", "#666", "growth-flat"
    d = float(delta)
    sign = "+" if d > 0 else "-" if d < 0 else ""
    amount = f"{sign}{_eur(abs(d))}" if d != 0 else _eur(0)
    color = "#2E7D32" if d > 0 else "#C62828" if d < 0 else "#666"
    pct_s = ""
    if pct is not None and not (isinstance(pct, float) and np.isnan(pct)):
        pct_s = f"{float(pct):+.1f}%"
    return amount, color, pct_s


def mock_v1_early(snap: OverviewSnapshot) -> Path:
    """Zelfde pagina-structuur als huidige versie, maar kapot / onvolledig."""
    fig, ax = plt.subplots(figsize=(W, H))
    fig.patch.set_facecolor("#FAFAFA")  # default Streamlit wit, geen lavender
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _browser_chrome(ax, "")

    # Zichtbare sidebar (vroeg: altijd open)
    ax.add_patch(Rectangle((0, 0.02), 0.14, 0.96, transform=ax.transAxes, facecolor="#F0F2F6", edgecolor="#DDD"))
    ax.text(0.02, 0.88, "Navigatie", fontsize=7, fontweight="bold", color="#444", transform=ax.transAxes)
    ax.text(0.02, 0.82, "◉ Overzicht\n○ Kanaaldetail", fontsize=6.5, color="#555", transform=ax.transAxes, linespacing=1.5)
    ax.text(0.02, 0.72, "Run: onbekend", fontsize=6, color="#999", transform=ax.transAxes)

    left = 0.16
    width = 0.82

    # Geen gradient — plat grijs header-blok
    ax.add_patch(FancyBboxPatch(
        (left, 0.895), width, 0.075, boxstyle="round,pad=0.006",
        transform=ax.transAxes, facecolor="#E8E8E8", edgecolor="#CCC",
    ))
    ax.text(left + 0.02, 0.945, "Overzicht — April 2026", fontsize=13, fontweight="bold", color="#333", transform=ax.transAxes)
    ax.text(left + 0.02, 0.905, "Alle acquisitiekanalen · data uit parquet-cache", fontsize=7, color="#666", transform=ax.transAxes)

    _metric_box(ax, left + 0.01, 0.815, 0.19, 0.07, "Kanalen", "3", border="#CCC")
    _metric_box(ax, left + 0.21, 0.815, 0.19, 0.07, "Actieve klanten", "—", border="#CCC")
    _metric_box(ax, left + 0.41, 0.815, 0.19, 0.07, "Gemiddelde CLV", "N/B", border="#CCC")
    _metric_box(ax, left + 0.61, 0.815, 0.19, 0.07, "Omzet deze maand", "€0", border="#CCC")

    ax.text(left + 0.01, 0.785, "⚠ Order-kanaaldata ontbreekt — draai build_all", fontsize=6.5, color="#B7950B", transform=ax.transAxes)

    y_cap = 0.755
    ax.text(left + 0.01, y_cap, "Kanalen deze maand", fontsize=10, fontweight="bold", color="#333", transform=ax.transAxes)
    ax.text(left + 0.01, y_cap - 0.022, "Gem. CLV = maandomzet ÷ actieve kopers · (join mislukt voor 4 kanalen)", fontsize=6, color="#888", transform=ax.transAxes)

    # Zelfde kanaalnamen als productie, maar slechte / ontbrekende waarden
    broken = []
    for i, ch in enumerate(snap.channels[:3]):
        broken.append({
            "name": ch["name"],
            "cohort": "—" if i == 1 else _int_nl(max(1, ch["cohort_customers"] // 10)),
            "active": "0" if i == 0 else str(ch["active"]),
            "clv": "—" if i == 0 else _eur(ch["gem_clv"] * 0.4),
        })

    row_y = y_cap - 0.048
    for ch in broken:
        ax.add_patch(FancyBboxPatch((left + 0.01, row_y), width - 0.02, 0.044, boxstyle="round,pad=0.003", transform=ax.transAxes, facecolor="#FFF", edgecolor="#DDD"))
        ax.text(left + 0.03, row_y + 0.028, ch["name"], fontsize=7.5, fontweight="bold", transform=ax.transAxes)
        ax.text(left + 0.03, row_y + 0.008, f'{ch["cohort"]} klanten in dit kanaal', fontsize=5.5, color="#888", transform=ax.transAxes)
        ax.text(left + 0.38, row_y + 0.018, f'Actief: {ch["active"]}', fontsize=6, color="#444", transform=ax.transAxes)
        ax.text(left + 0.52, row_y + 0.018, f'Gem. CLV: {ch["clv"]}', fontsize=6, color="#444", transform=ax.transAxes)
        ax.text(left + 0.68, row_y + 0.018, "Groei: —", fontsize=6, color="#666", transform=ax.transAxes)
        ax.add_patch(FancyBboxPatch((left + 0.72, row_y + 0.006), 0.1, 0.026, boxstyle="round,pad=0.002", transform=ax.transAxes, facecolor="#EEE", edgecolor="#BBB"))
        ax.text(left + 0.77, row_y + 0.019, "Trends →", ha="center", fontsize=5.5, color="#999", transform=ax.transAxes)
        row_y -= 0.048

    # Kapotte chart i.p.v. horizontale CLV-bars
    ax.add_patch(FancyBboxPatch(
        (left + 0.01, 0.20), width - 0.02, 0.16, boxstyle="round,pad=0.004",
        transform=ax.transAxes, facecolor="#FDEDEC", edgecolor="#E6B0AA",
    ))
    ax.text(left + width / 2, 0.30, "Gemiddelde CLV per kanaal — deze maand", ha="center", fontsize=8, color="#666", transform=ax.transAxes)
    ax.text(left + width / 2, 0.26, "Plotly chart error: geen geldige spend_per_customer", ha="center", fontsize=7.5, color="#C0392B", transform=ax.transAxes)
    ax.text(left + width / 2, 0.22, "[ st.dataframe fallback ]", ha="center", fontsize=7, color="#999", style="italic", transform=ax.transAxes)

    ax.text(left + 0.01, 0.16, "CLV-prognose (BG/NBD model)", fontsize=9, fontweight="bold", color="#888", transform=ax.transAxes)
    ax.text(left + 0.01, 0.135, "clv_scores.parquet niet gevonden — run clv_probabilistic.py", fontsize=6.5, color="#C0392B", transform=ax.transAxes)
    for i, lbl in enumerate([
        "Verwachte gem. CLV (1 mnd)", "Verwachte gem. CLV (3 mnd)",
        "Verwachte klantengroei (1 mnd)", "Verwachte klantengroei (3 mnd)",
    ]):
        _metric_box(ax, left + 0.01 + i * 0.20, 0.06, 0.18, 0.065, lbl, "—", border="#DDD", val_color="#999")

    return _save(fig, "01_vroege_prototype.png")


def mock_v2_mid() -> Path:
    fig, ax = plt.subplots(figsize=(W, H))
    fig.patch.set_facecolor(LAVENDER)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _browser_chrome(ax, "")

    grad = np.linspace(0, 1, 256).reshape(1, -1)
    grad = np.vstack([grad, grad])
    ax.imshow(grad, extent=[0.04, 0.96, 0.82, 0.90], aspect="auto",
              cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("m", [PURPLE, PINK]), zorder=0)
    ax.text(0.06, 0.875, "Overzicht — Mei 2026", fontsize=14, fontweight="bold", color="white", transform=ax.transAxes)
    ax.text(0.06, 0.835, "Alle acquisitiekanalen · huidige klanten (GA4)", fontsize=8, color="#FFFFFFCC", transform=ax.transAxes)

    _metric_box(ax, 0.05, 0.71, 0.21, 0.085, "Kanalen", "3")
    _metric_box(ax, 0.28, 0.71, 0.21, 0.085, "Actieve klanten (deze maand)", "1.612")
    _metric_box(ax, 0.51, 0.71, 0.21, 0.085, "Gem. besteding/klant", "€41,20")
    _metric_box(ax, 0.74, 0.71, 0.21, 0.085, "GA4-dekking vs TW", "18%", val_color="#C0392B")

    ax.text(0.05, 0.66, "Kanalen deze maand", fontsize=11, fontweight="bold", color=PURPLE)
    for i, (ch, act, spend, mom) in enumerate([
        ("Unknown/Direct", "892", "€38,50", "-4.2%"),
        ("Import/Migration", "412", "€52,10", "+1.1%"),
        ("Draft Order", "308", "€31,00", "—"),
    ]):
        y = 0.60 - i * 0.065
        ax.add_patch(FancyBboxPatch((0.05, y), 0.9, 0.055, boxstyle="round,pad=0.004", transform=ax.transAxes, facecolor="#FFF", edgecolor="#DDD"))
        ax.text(0.07, y + 0.035, ch, fontsize=9, fontweight="bold", transform=ax.transAxes)
        ax.text(0.35, y + 0.028, f"Actief: {act}  ·  Besteding/klant: {spend}  ·  Vs v.m.: {mom}", fontsize=7, color="#555", transform=ax.transAxes)

    chart_ax = fig.add_axes([0.08, 0.14, 0.84, 0.22])
    chart_ax.set_facecolor("#FFF")
    chart_ax.bar(["Unknown", "Import", "Draft"], [38.5, 52.1, 31.0], color=[PURPLE, "#9B8BAD", "#CCC"], width=0.5)
    chart_ax.set_title("Besteding per klant — GA4 cohort alleen (n=1.612)", fontsize=9, color="#666")
    chart_ax.spines["top"].set_visible(False)
    chart_ax.spines["right"].set_visible(False)
    ax.text(0.05, 0.08, "CLV-prognose (BG/NBD): laden…", fontsize=8, color="#888", transform=ax.transAxes)
    return _save(fig, "02_eerste_streamlit.png")


def mock_v3_current(snap: OverviewSnapshot) -> Path:
    """Matches overview.py layout + real parquet numbers."""
    fig, ax = plt.subplots(figsize=(W, H))
    fig.patch.set_facecolor(LAVENDER)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _browser_chrome(ax, "")

    ax.add_patch(Rectangle((0, 0.02), 0.012, 0.96, transform=ax.transAxes, facecolor="#FFF", edgecolor="#C9BFD6"))

    grad = np.linspace(0, 1, 256).reshape(1, -1)
    grad = np.vstack([grad, grad])
    ax.imshow(grad, extent=[0.04, 0.96, 0.895, 0.975], aspect="auto",
              cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("m", [PURPLE, PINK]), zorder=0)
    ax.text(0.06, 0.945, f"Overzicht — {snap.month_label}", fontsize=14, fontweight="bold", color="white", transform=ax.transAxes)
    ax.text(0.06, 0.905, "Alle acquisitiekanalen · feitelijke cijfers huidige maand", fontsize=7.5, color="#FFFFFFDD", transform=ax.transAxes)

    _metric_box(ax, 0.05, 0.815, 0.21, 0.07, "Kanalen", str(snap.n_channels))
    _metric_box(ax, 0.28, 0.815, 0.21, 0.07, "Actieve klanten", _int_nl(snap.active_customers))
    _metric_box(ax, 0.51, 0.815, 0.21, 0.07, "Gemiddelde CLV", _eur(snap.avg_clv), val_color=PURPLE)
    _metric_box(ax, 0.74, 0.815, 0.21, 0.07, "Omzet deze maand", _eur(snap.month_revenue, 0), val_color=PURPLE)

    y_cap = 0.785
    if snap.tracked_pct is not None:
        ax.text(
            0.05, y_cap,
            f'Van alle Shopify-orders in {snap.month_label}: {snap.tracked_pct:.0f}% getrackt · '
            f'{snap.untracked_pct:.0f}% niet getrackt ({_int_nl(snap.orders_tracked or 0)} van {_int_nl(snap.orders_total or 0)})',
            fontsize=6.5, color="#666", transform=ax.transAxes,
        )
        y_cap -= 0.022
        if snap.untracked_orders is not None:
            ax.text(
                0.05, y_cap,
                f'Niet gekoppeld aan enig kanaal: {_int_nl(snap.untracked_orders or 0)} orders · '
                f'{_eur(snap.untracked_revenue or 0)}',
                fontsize=6.5, color="#666", transform=ax.transAxes,
            )
            y_cap -= 0.022

    if snap.warn_n:
        ax.add_patch(FancyBboxPatch((0.05, y_cap - 0.04), 0.9, 0.035, boxstyle="round,pad=0.004", transform=ax.transAxes, facecolor="#FFF4E5", edgecolor="#F0C674"))
        ax.text(0.07, y_cap - 0.022, f"⚠ {snap.warn_n} kanaal(len) met lage GA4-dekking t.o.v. Triple Whale.", fontsize=6.5, color="#856404", transform=ax.transAxes)
        y_cap -= 0.05

    ax.text(0.05, y_cap, "Kanalen deze maand", fontsize=10, fontweight="bold", color=PURPLE, transform=ax.transAxes)
    ax.text(0.05, y_cap - 0.022, "Klik Trends bekijken · Gem. CLV = maandomzet ÷ actieve kopers deze maand", fontsize=6, color="#888", transform=ax.transAxes)

    row_y = y_cap - 0.048
    for ch in snap.channels[:3]:
        ax.add_patch(FancyBboxPatch((0.05, row_y), 0.9, 0.044, boxstyle="round,pad=0.003", transform=ax.transAxes, facecolor="#FFF", edgecolor="#C9BFD6"))
        ax.text(0.07, row_y + 0.028, ch["name"], fontsize=7.5, fontweight="bold", transform=ax.transAxes)
        ax.text(0.07, row_y + 0.008, f'{_int_nl(ch["cohort_customers"])} klanten in dit kanaal', fontsize=5.5, color="#888", transform=ax.transAxes)
        ax.text(0.36, row_y + 0.018, f'Actief: {ch["active"]}', fontsize=6, color="#444", transform=ax.transAxes)
        ax.text(0.50, row_y + 0.018, f'Gem. CLV: {_eur(ch["gem_clv"])}', fontsize=6, color="#444", transform=ax.transAxes)
        amt, color, pct_s = _growth_text(ch["mom_delta"], ch["mom_pct"])
        ax.text(0.66, row_y + 0.024, "Groei", fontsize=5.5, color="#666", transform=ax.transAxes)
        ax.text(0.66, row_y + 0.008, amt, fontsize=6.5, fontweight="bold", color=color, transform=ax.transAxes)
        if pct_s:
            ax.text(0.76, row_y + 0.008, pct_s, fontsize=5.5, color=color, transform=ax.transAxes)
        ax.add_patch(FancyBboxPatch((0.84, row_y + 0.006), 0.1, 0.026, boxstyle="round,pad=0.002", transform=ax.transAxes, facecolor="#FFF", edgecolor=PURPLE))
        ax.text(0.89, row_y + 0.019, "Trends →", ha="center", fontsize=5.5, color=PURPLE, fontweight="bold", transform=ax.transAxes)
        row_y -= 0.048

    chart_ax = fig.add_axes([0.08, 0.22, 0.84, 0.14])
    chart_ax.set_facecolor("#FFF")
    names = [c["name"] for c in reversed(snap.channels[:5])]
    vals = [c["gem_clv"] for c in reversed(snap.channels[:5])]
    chart_ax.barh(names, vals, color=PURPLE, height=0.55)
    for i, v in enumerate(vals):
        chart_ax.text(v + 1, i, _eur(v), va="center", fontsize=6, color="#333")
    chart_ax.set_title("Gemiddelde CLV per kanaal — deze maand", fontsize=8, color="#333", pad=4)
    chart_ax.set_xlabel("Gemiddelde CLV (€)", fontsize=7)
    chart_ax.tick_params(labelsize=6.5)
    chart_ax.spines["top"].set_visible(False)
    chart_ax.spines["right"].set_visible(False)

    # CLV-prognose — 4 metrics
    ax.text(0.05, 0.19, "CLV-prognose (BG/NBD model)", fontsize=9, fontweight="bold", color=PURPLE, transform=ax.transAxes)
    if snap.clv_n_total:
        ax.text(0.05, 0.165, f"Gebaseerd op {_int_nl(snap.clv_n_total)} klanten · horizon 1 en 3 maanden", fontsize=6, color="#888", transform=ax.transAxes)

    blocks = [
        ("Verwachte gem. CLV (1 mnd)", _eur(snap.clv_1m) if snap.clv_1m is not None else "—"),
        ("Verwachte gem. CLV (3 mnd)", _eur(snap.clv_3m) if snap.clv_3m is not None else "—"),
        ("Verwachte klantengroei (1 mnd)", f"+{_int_nl(int(snap.growth_1m))} klanten" if snap.growth_1m else "—"),
        ("Verwachte klantengroei (3 mnd)", f"+{_int_nl(int(snap.growth_3m))} klanten" if snap.growth_3m else "—"),
    ]
    for i, (lbl, val) in enumerate(blocks):
        _metric_box(ax, 0.05 + i * 0.235, 0.09, 0.21, 0.065, lbl, val, val_color="#111")

    ax.text(0.05, 0.055, "▸ ℹ️ Hoe lees ik de CLV-prognose?   ▸ ℹ️ GA4-dekking   ▸ ℹ️ Hoe lees ik dit overzicht?", fontsize=6, color="#7B4FA3", transform=ax.transAxes)

    return _save(fig, "03_huidige_versie.png")


def mock_timeline_collage() -> Path:
    from matplotlib.image import imread

    paths = [OUT / f for f in ["01_vroege_prototype.png", "02_eerste_streamlit.png", "03_huidige_versie.png"]]
    imgs = [imread(p) for p in paths]
    labels = ["Vroege prototype", "Eerste Streamlit", "Huidige versie"]
    captions = [
        "Zelfde layout · kapotte joins · geen CLV-prognose",
        "GA4-cohort · Moodies-branding · beperkte TW-dekking",
        "Volledige data · order-tracking · 4 prognose-KPI's",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(21, 7.5))
    fig.patch.set_facecolor("#EEEEEE")
    fig.suptitle("Moodies CLV Dashboard — iteratie-overzicht", fontsize=16, fontweight="bold", y=0.98)

    for ax, img, lbl, cap in zip(axes, imgs, labels, captions):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(lbl, fontsize=12, fontweight="bold", pad=8)
        ax.text(0.5, -0.02, cap, transform=ax.transAxes, ha="center", fontsize=9, color="#555", style="italic")

    path = OUT / "00_timeline_collage.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def main() -> None:
    snap = _load_real_snapshot()
    if snap is None:
        print("Geen parquet — stop.")
        sys.exit(1)

    print(f"Data: {snap.n_channels} kanalen, {snap.active_customers} actief, {snap.month_label}")
    p1 = mock_v1_early(snap)
    p2 = mock_v2_mid()
    p3 = mock_v3_current(snap)

    p0 = mock_timeline_collage()
    print("Mockups:", OUT)
    for p in [p0, p1, p2, p3]:
        print(" ", p)


if __name__ == "__main__":
    main()
