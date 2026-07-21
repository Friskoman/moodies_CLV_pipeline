"""Full-channel segment statistics for the kanaaldetail page.

Joins order-level GA4 channel attribution with global K=5 value segments so
segment cards and charts sum to the channel header total.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dashboard.dashboard_table import forecast_clv_by_month
from dashboard.order_channel_revenue import ensure_attribution_columns
from dashboard.ui_theme import ordered_segments
from shared.paths import CACHE_DIR

UNCLASSIFIED = "Niet geclassificeerd"
N_HISTORY = 3
N_FORECAST = 3
Z_90 = 1.645

_segments_cache: dict[str, pd.DataFrame] = {}


def has_order_channel_data(cache_dir: Path = CACHE_DIR) -> bool:
    from shared import sources

    if not sources.exists(cache_dir, "order_channel_revenue.parquet"):
        return False
    ensure_attribution_columns(cache_dir)
    return True


def _value_segments(cache_dir: Path) -> pd.DataFrame:
    key = str(cache_dir.resolve())
    if key not in _segments_cache:
        from dashboard.segment_assignment import build_value_segments

        _segments_cache[key] = build_value_segments(cache_dir)
    return _segments_cache[key]


def clear_segment_cache() -> None:
    """Test helper — reset in-memory segment cache."""
    _segments_cache.clear()


def _load_channel_orders(cache_dir: Path, channel: str) -> pd.DataFrame:
    from shared import sources

    orders = sources.read(cache_dir, "order_channel_revenue.parquet")
    orders = orders[orders["channel"] == channel].copy()
    orders["customer_id"] = orders["customer_id"].astype(str)
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)
    return orders


def _joined_orders(cache_dir: Path, channel: str) -> pd.DataFrame:
    orders = _load_channel_orders(cache_dir, channel)
    if orders.empty:
        return orders
    seg = _value_segments(cache_dir)
    seg["customer_id"] = seg["customer_id"].astype(str)
    return orders.merge(seg[["customer_id", "segment"]], on="customer_id", how="left")


def channel_totals(channel: str, cache_dir: Path = CACHE_DIR) -> dict:
    orders = _load_channel_orders(cache_dir, channel)
    total = float(orders["revenue"].sum()) if not orders.empty else 0.0
    n_cust = int(orders["customer_id"].nunique()) if not orders.empty else 0
    avg = round(total / n_cust, 2) if n_cust else 0.0
    return {
        "total_revenue": total,
        "customer_count": n_cust,
        "avg_revenue_per_customer": avg,
    }


def segment_summary(channel: str, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    joined = _joined_orders(cache_dir, channel)
    if joined.empty:
        return pd.DataFrame(
            columns=[
                "segment",
                "customers",
                "total_revenue",
                "pct_of_channel",
                "avg_revenue_per_customer",
            ]
        )

    joined["segment"] = joined["segment"].fillna(UNCLASSIFIED)
    ch_total = float(joined["revenue"].sum())
    agg = (
        joined.groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "nunique"),
            total_revenue=("revenue", "sum"),
        )
    )
    agg["total_revenue"] = agg["total_revenue"].round(2)
    agg["pct_of_channel"] = (
        (agg["total_revenue"] / ch_total * 100).round(1) if ch_total > 0 else 0.0
    )
    agg["avg_revenue_per_customer"] = (
        (agg["total_revenue"] / agg["customers"].where(agg["customers"] > 0))
        .fillna(0)
        .round(2)
    )
    order = ordered_segments(agg["segment"].tolist())
    if UNCLASSIFIED in agg["segment"].values and UNCLASSIFIED not in order:
        order.append(UNCLASSIFIED)
    return agg.set_index("segment").reindex(order).reset_index().dropna(subset=["segment"])


def _month_end(ts: pd.Timestamp) -> pd.Timestamp:
    return (ts + pd.offsets.MonthEnd(0)).normalize()


def _month_start(me: pd.Timestamp) -> pd.Timestamp:
    return (me + pd.offsets.MonthBegin(-1)).normalize()


def monthly_segment_trends(
    channel: str,
    cache_dir: Path = CACHE_DIR,
    n_history: int = N_HISTORY,
    n_forecast: int = N_FORECAST,
) -> pd.DataFrame:
    """Dash-compatible trend rows for one channel (full order population)."""
    joined = _joined_orders(cache_dir, channel)
    if joined.empty:
        return pd.DataFrame()

    joined["segment"] = joined["segment"].fillna(UNCLASSIFIED)
    now = _month_end(joined["order_created_at"].max())
    history_ends = [
        _month_end(now - pd.DateOffset(months=i))
        for i in range(n_history - 1, -1, -1)
    ]
    forecast_ends = [
        _month_end(now + pd.DateOffset(months=i))
        for i in range(1, n_forecast + 1)
    ]

    rows: list[dict] = []
    for segment, cell in joined.groupby("segment", sort=False):
        monthly_vals: list[float] = []
        monthly_active: list[int] = []

        for h_i, me in enumerate(history_ends):
            ms = _month_start(me)
            win = cell[
                (cell["order_created_at"] >= ms)
                & (cell["order_created_at"] <= me)
            ]
            n_active = int(win["customer_id"].nunique())
            rev_month = float(win["revenue"].sum())
            spend = round(rev_month / n_active, 2) if n_active else 0.0
            monthly_vals.append(spend)
            monthly_active.append(n_active)
            rows.append({
                "channel": channel,
                "segment": segment,
                "month_date": me,
                "horizon_index": h_i - (n_history - 1),
                "is_forecast": False,
                "avg_clv": spend,
                "avg_clv_actual": spend,
                "avg_clv_forecast": None,
                "avg_clv_low": None,
                "avg_clv_high": None,
                "n_month": n_active,
            })

        active_vals = [v for v, a in zip(monthly_vals, monthly_active) if a > 0]
        base = round(float(np.mean(active_vals)), 2) if active_vals else 0.0
        if len(active_vals) > 1:
            sd = float(np.std(active_vals, ddof=1))
        else:
            sd = 0.15 * base if base else 0.0
        last_val = monthly_vals[-1] if monthly_vals else base
        avg_active = (
            int(round(np.mean([a for a in monthly_active if a > 0])))
            if active_vals else 0
        )
        forecast_vals = forecast_clv_by_month(
            last_val, monthly_vals, monthly_active, n_forecast
        )

        rows.append({
            "channel": channel,
            "segment": segment,
            "month_date": history_ends[-1],
            "horizon_index": 0,
            "is_forecast": True,
            "avg_clv": last_val,
            "avg_clv_actual": None,
            "avg_clv_forecast": last_val,
            "avg_clv_low": last_val,
            "avg_clv_high": last_val,
            "n_month": monthly_active[-1] if monthly_active else 0,
        })
        for f_i, me in enumerate(forecast_ends, start=1):
            forecast_val = forecast_vals[f_i - 1]
            half = Z_90 * sd * np.sqrt(f_i)
            rows.append({
                "channel": channel,
                "segment": segment,
                "month_date": me,
                "horizon_index": f_i,
                "is_forecast": True,
                "avg_clv": forecast_val,
                "avg_clv_actual": None,
                "avg_clv_forecast": forecast_val,
                "avg_clv_low": round(max(0.0, forecast_val - half), 2),
                "avg_clv_high": round(forecast_val + half, 2),
                "n_month": avg_active,
            })

    out = pd.DataFrame(rows)
    out["month_date"] = pd.to_datetime(out["month_date"])
    return out.sort_values(["segment", "horizon_index", "is_forecast"]).reset_index(drop=True)
