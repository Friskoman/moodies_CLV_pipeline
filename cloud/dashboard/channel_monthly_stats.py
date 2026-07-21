"""Monthly channel revenue and GA4 tracking coverage for kanaaldetail."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from dashboard.order_channel_revenue import ensure_attribution_columns
from shared.paths import CACHE_DIR


def _load_orders(cache_dir: Path) -> pd.DataFrame:
    from shared import sources

    ensure_attribution_columns(cache_dir)
    if not sources.exists(cache_dir, "order_channel_revenue.parquet"):
        return pd.DataFrame()
    df = sources.read(cache_dir, "order_channel_revenue.parquet")
    df["order_created_at"] = pd.to_datetime(df["order_created_at"], utc=True)
    if "ga4_matched" not in df.columns:
        df["ga4_matched"] = df["source"].notna() | df["medium"].notna()
    return df


def list_channels_by_revenue(cache_dir: Path = CACHE_DIR) -> list[str]:
    """Channel names sorted by lifetime revenue (for kanaaldetail dropdown)."""
    df = _load_orders(cache_dir)
    if df.empty:
        return []
    ranked = (
        df.groupby("channel")["revenue"].sum().sort_values(ascending=False)
    )
    return ranked.index.tolist()


def monthly_channel_revenue(
    channel: str, cache_dir: Path = CACHE_DIR
) -> pd.DataFrame:
    """Per-month revenue and tracking coverage for one channel."""
    df = _load_orders(cache_dir)
    sub = df[df["channel"] == channel].copy()
    if sub.empty:
        return pd.DataFrame(
            columns=[
                "year_month", "revenue", "order_count", "customer_count",
                "tracked_pct", "untracked_pct",
            ]
        )
    sub["year_month"] = sub["order_created_at"].dt.tz_localize(None).dt.to_period("M")
    rows: list[dict] = []
    for ym, grp in sub.groupby("year_month", sort=True):
        n = len(grp)
        tracked = int(grp["ga4_matched"].sum()) if "ga4_matched" in grp.columns else n
        tracked_pct = round(100.0 * tracked / n, 1) if n else 0.0
        rows.append({
            "year_month": ym,
            "revenue": round(float(grp["revenue"].sum()), 2),
            "order_count": n,
            "customer_count": int(grp["customer_id"].nunique()),
            "tracked_pct": tracked_pct,
            "untracked_pct": round(100.0 - tracked_pct, 1),
        })
    return pd.DataFrame(rows)


def channel_period_snapshot(
    channel: str,
    period_start: pd.Period,
    period_end: pd.Period,
    cache_dir: Path = CACHE_DIR,
) -> dict:
    """Revenue for any consecutive month range (inclusive), van–tot like flight dates."""
    if period_start > period_end:
        period_start, period_end = period_end, period_start

    monthly = monthly_channel_revenue(channel, cache_dir)
    if monthly.empty:
        return _empty_snapshot(period_start, period_end)

    window = monthly[
        (monthly["year_month"] >= period_start) & (monthly["year_month"] <= period_end)
    ]
    if window.empty:
        return _empty_snapshot(period_start, period_end)

    rev = float(window["revenue"].sum())
    orders = int(window["order_count"].sum())

    df = _load_orders(cache_dir)
    sub = df[df["channel"] == channel].copy()
    sub["year_month"] = sub["order_created_at"].dt.tz_localize(None).dt.to_period("M")
    period_set = set(window["year_month"].tolist())
    win_orders = sub[sub["year_month"].isin(period_set)]
    tracked = int(win_orders["ga4_matched"].sum()) if not win_orders.empty else 0
    n_win = len(win_orders)
    tracked_pct = round(100.0 * tracked / n_win, 1) if n_win else None

    return {
        "revenue": round(rev, 2),
        "order_count": orders,
        "customer_count": int(win_orders["customer_id"].nunique()) if not win_orders.empty else 0,
        "avg_order_value": round(rev / orders, 2) if orders else 0.0,
        "tracked_pct": tracked_pct,
        "untracked_pct": round(100.0 - tracked_pct, 1) if tracked_pct is not None else None,
        "period_start": window["year_month"].iloc[0],
        "period_end": window["year_month"].iloc[-1],
        "month_count": len(window),
    }


def store_tracking_snapshot(
    period_start: pd.Period,
    period_end: pd.Period,
    cache_dir: Path = CACHE_DIR,
) -> dict:
    """Store-wide GA4 match rate for an inclusive month range (all channels)."""
    if period_start > period_end:
        period_start, period_end = period_end, period_start

    df = _load_orders(cache_dir)
    if df.empty:
        return {
            "orders_total": 0,
            "orders_tracked": 0,
            "orders_untracked": 0,
            "tracked_pct": None,
            "untracked_pct": None,
            "untracked_revenue": 0.0,
            "period_start": period_start,
            "period_end": period_end,
        }

    df["year_month"] = df["order_created_at"].dt.tz_localize(None).dt.to_period("M")
    win = df[(df["year_month"] >= period_start) & (df["year_month"] <= period_end)]
    n = len(win)
    if n == 0:
        return {
            "orders_total": 0,
            "orders_tracked": 0,
            "orders_untracked": 0,
            "tracked_pct": None,
            "untracked_pct": None,
            "untracked_revenue": 0.0,
            "period_start": period_start,
            "period_end": period_end,
        }

    tracked = int(win["ga4_matched"].sum())
    untracked = n - tracked
    untracked_rev = float(win.loc[~win["ga4_matched"], "revenue"].sum())
    tracked_pct = round(100.0 * tracked / n, 1)

    return {
        "orders_total": n,
        "orders_tracked": tracked,
        "orders_untracked": untracked,
        "tracked_pct": tracked_pct,
        "untracked_pct": round(100.0 - tracked_pct, 1),
        "untracked_revenue": round(untracked_rev, 2),
        "period_start": win["year_month"].min(),
        "period_end": win["year_month"].max(),
    }


def _empty_snapshot(start: pd.Period, end: pd.Period) -> dict:
    return {
        "revenue": 0.0,
        "order_count": 0,
        "customer_count": 0,
        "avg_order_value": 0.0,
        "tracked_pct": None,
        "untracked_pct": None,
        "period_start": start,
        "period_end": end,
        "month_count": 0,
    }


def channel_single_month_snapshot(
    channel: str,
    months_back: int,
    cache_dir: Path = CACHE_DIR,
) -> dict:
    """One calendar month: 0 = latest, 1 = previous month, etc."""
    monthly = monthly_channel_revenue(channel, cache_dir)
    if monthly.empty:
        return {
            "revenue": 0.0,
            "order_count": 0,
            "customer_count": 0,
            "avg_order_value": 0.0,
            "tracked_pct": None,
            "untracked_pct": None,
            "months_back": months_back,
            "period_start": None,
            "period_end": None,
            "month_count": 0,
        }

    months_back = max(0, min(months_back, len(monthly) - 1))
    row = monthly.iloc[-(months_back + 1)]
    ym = row["year_month"]
    return channel_period_snapshot(channel, ym, ym, cache_dir)


def channel_rolling_snapshot(
    channel: str,
    months_back: int,
    cache_dir: Path = CACHE_DIR,
) -> dict:
    """Cumulative snapshot: current month + ``months_back`` earlier months."""
    monthly = monthly_channel_revenue(channel, cache_dir)
    if monthly.empty:
        return {
            "revenue": 0.0,
            "order_count": 0,
            "customer_count": 0,
            "avg_order_value": 0.0,
            "tracked_pct": None,
            "untracked_pct": None,
            "months_back": months_back,
            "period_start": None,
            "period_end": None,
            "month_count": 0,
        }

    months_back = max(0, min(months_back, len(monthly) - 1))
    start = monthly.iloc[-(months_back + 1)]["year_month"]
    end = monthly.iloc[-1]["year_month"]
    snap = channel_period_snapshot(channel, start, end, cache_dir)
    snap["months_back"] = months_back
    return snap


def channel_month_snapshot(
    channel: str,
    year_month: pd.Period,
    cache_dir: Path = CACHE_DIR,
) -> dict:
    """Revenue snapshot for one channel in one calendar month."""
    monthly = monthly_channel_revenue(channel, cache_dir)
    if monthly.empty:
        return {
            "revenue": 0.0,
            "order_count": 0,
            "customer_count": 0,
            "avg_order_value": 0.0,
            "tracked_pct": None,
            "untracked_pct": None,
            "year_month": year_month,
        }
    row = monthly[monthly["year_month"] == year_month]
    if row.empty:
        return {
            "revenue": 0.0,
            "order_count": 0,
            "customer_count": 0,
            "avg_order_value": 0.0,
            "tracked_pct": None,
            "untracked_pct": None,
            "year_month": year_month,
        }
    r = row.iloc[0]
    orders = int(r["order_count"])
    rev = float(r["revenue"])
    return {
        "revenue": rev,
        "order_count": orders,
        "customer_count": int(r["customer_count"]),
        "avg_order_value": round(rev / orders, 2) if orders else 0.0,
        "tracked_pct": float(r["tracked_pct"]),
        "untracked_pct": float(r["untracked_pct"]),
        "year_month": year_month,
    }


def monthly_tracking_table(
    cache_dir: Path = CACHE_DIR,
    channel: str | None = None,
    n_months: int = 6,
) -> pd.DataFrame:
    """Recent months with store-wide or per-channel GA4 tracking coverage."""
    df = _load_orders(cache_dir)
    if df.empty:
        return pd.DataFrame(columns=["year_month", "order_count", "tracked_pct", "untracked_pct"])
    if channel is not None:
        df = df[df["channel"] == channel]
    df["year_month"] = df["order_created_at"].dt.tz_localize(None).dt.to_period("M")
    months = sorted(df["year_month"].unique())[-n_months:]
    rows: list[dict] = []
    for ym in months:
        grp = df[df["year_month"] == ym]
        n = len(grp)
        tracked = int(grp["ga4_matched"].sum())
        tracked_pct = round(100.0 * tracked / n, 1) if n else 0.0
        rows.append({
            "year_month": ym,
            "order_count": n,
            "tracked_pct": tracked_pct,
            "untracked_pct": round(100.0 - tracked_pct, 1),
        })
    return pd.DataFrame(rows)
