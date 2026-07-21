"""Build supplemental dash_* parquet tables for Looker Studio."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dashboard.aggregations import forecast_customer_summary, monthly_channel_overview
from dashboard.channel_monthly_stats import list_channels_by_revenue
from dashboard.channel_segment_stats import (
    has_order_channel_data,
    monthly_segment_trends,
    segment_summary,
)
from dashboard.clv_summary_loader import load_clv_summary
from dashboard.order_channel_revenue import order_channel_summary
from dashboard.ui_theme import SEGMENT_DESCRIPTIONS
from shared.paths import CACHE_DIR

NL_MONTHS = [
    "januari", "februari", "maart", "april", "mei", "juni",
    "juli", "augustus", "september", "oktober", "november", "december",
]


def _month_label(ts: pd.Timestamp) -> str:
    return f"{NL_MONTHS[ts.month - 1]} {ts.year}"


def _month_date(period: pd.Period) -> pd.Timestamp:
    return period.to_timestamp().normalize()


def _load_order_channel(cache_dir: Path) -> pd.DataFrame:
    from shared import sources
    from dashboard.order_channel_revenue import ensure_attribution_columns

    if not sources.exists(cache_dir, "order_channel_revenue.parquet"):
        return pd.DataFrame()
    ensure_attribution_columns(cache_dir)
    df = sources.read(cache_dir, "order_channel_revenue.parquet")
    df["order_created_at"] = pd.to_datetime(df["order_created_at"], utc=True)
    if "ga4_matched" not in df.columns:
        df["ga4_matched"] = df["source"].notna() | df["medium"].notna()
    return df


def build_order_channel_monthly(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    df = _load_order_channel(cache_dir)
    if df.empty:
        return pd.DataFrame(columns=[
            "channel", "month_date", "month_label", "revenue", "order_count",
            "customer_count", "avg_order_value",
        ])

    df["year_month"] = df["order_created_at"].dt.tz_localize(None).dt.to_period("M")
    rows: list[dict] = []
    for (channel, ym), grp in df.groupby(["channel", "year_month"], sort=True):
        orders = len(grp)
        rev = float(grp["revenue"].sum())
        md = _month_date(ym)
        rows.append({
            "channel": channel,
            "month_date": md.date(),
            "month_label": _month_label(md),
            "revenue": round(rev, 2),
            "order_count": orders,
            "customer_count": int(grp["customer_id"].nunique()),
            "avg_order_value": round(rev / orders, 2) if orders else 0.0,
        })
    return pd.DataFrame(rows)


def build_ga4_tracking_monthly(
    cache_dir: Path = CACHE_DIR, n_months: int = 12
) -> pd.DataFrame:
    df = _load_order_channel(cache_dir)
    if df.empty:
        return pd.DataFrame(columns=[
            "month_date", "month_label", "order_count", "orders_tracked",
            "orders_untracked", "tracked_pct", "untracked_pct", "untracked_revenue",
            "is_latest",
        ])

    df["year_month"] = df["order_created_at"].dt.tz_localize(None).dt.to_period("M")
    months = sorted(df["year_month"].unique())[-n_months:]
    rows: list[dict] = []
    for ym in months:
        grp = df[df["year_month"] == ym]
        n = len(grp)
        tracked = int(grp["ga4_matched"].sum())
        untracked = n - tracked
        untracked_rev = float(grp.loc[~grp["ga4_matched"], "revenue"].sum())
        tracked_pct = round(100.0 * tracked / n, 1) if n else 0.0
        md = _month_date(ym)
        rows.append({
            "month_date": md.date(),
            "month_label": _month_label(md),
            "order_count": n,
            "orders_tracked": tracked,
            "orders_untracked": untracked,
            "tracked_pct": tracked_pct,
            "untracked_pct": round(100.0 - tracked_pct, 1),
            "untracked_revenue": round(untracked_rev, 2),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        latest = out["month_date"].max()
        out["is_latest"] = out["month_date"] == latest
    return out


def build_channel_segment_monthly(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Monthly segment trends from full order history (same source as Kanaaldetail table)."""
    cols = [
        "channel", "segment", "month_date", "month_label", "horizon_index", "is_forecast",
        "avg_clv", "avg_clv_actual", "avg_clv_forecast", "avg_clv_low", "avg_clv_high",
        "n_month", "segment_customer_count", "segment_total_clv",
        "channel_customer_count", "channel_total_clv",
    ]
    if not has_order_channel_data(cache_dir):
        return pd.DataFrame(columns=cols)

    ch_sum = order_channel_summary(cache_dir)
    ch_idx = ch_sum.set_index("channel") if not ch_sum.empty else None

    frames: list[pd.DataFrame] = []
    for channel in list_channels_by_revenue(cache_dir):
        trends = monthly_segment_trends(channel, cache_dir)
        if trends.empty:
            continue
        seg = segment_summary(channel, cache_dir).set_index("segment")
        frame = trends.copy()
        md = pd.to_datetime(frame["month_date"], utc=True)
        frame["month_date"] = md.dt.tz_localize(None).dt.normalize().dt.date
        frame["month_label"] = md.map(_month_label)
        frame["segment_customer_count"] = frame["segment"].map(seg["customers"])
        frame["segment_total_clv"] = frame["segment"].map(seg["total_revenue"])
        frame["channel_customer_count"] = int(seg["customers"].sum())
        if ch_idx is not None and channel in ch_idx.index:
            frame["channel_total_clv"] = float(ch_idx.loc[channel, "lifetime_revenue"])
        else:
            frame["channel_total_clv"] = float(seg["total_revenue"].sum())
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)[cols]


def build_channel_segment_alltime(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    if not has_order_channel_data(cache_dir):
        return pd.DataFrame(columns=[
            "channel", "segment", "segment_uitleg", "segment_label", "customers", "total_revenue",
            "pct_of_channel", "avg_revenue_per_customer",
        ])

    rows: list[dict] = []
    for channel in list_channels_by_revenue(cache_dir):
        seg = segment_summary(channel, cache_dir)
        for _, r in seg.iterrows():
            seg_name = r["segment"]
            uitleg = SEGMENT_DESCRIPTIONS.get(seg_name, "Geen segment beschikbaar")
            rows.append({
                "channel": channel,
                "segment": seg_name,
                "segment_uitleg": uitleg,
                "segment_label": f"{seg_name} — {uitleg}",
                "customers": int(r["customers"]),
                "total_revenue": float(r["total_revenue"]),
                "pct_of_channel": float(r["pct_of_channel"]),
                "avg_revenue_per_customer": float(r["avg_revenue_per_customer"]),
            })
    return pd.DataFrame(rows)


def build_overview_channels(dash_df: pd.DataFrame) -> pd.DataFrame:
    overview = monthly_channel_overview(dash_df)
    if overview.empty:
        return pd.DataFrame(columns=[
            "channel", "month_date", "month_label", "active_customers",
            "spend_per_customer", "month_revenue", "mom_clv_delta", "mom_clv_pct",
            "total_clv", "customers",
        ])

    hist = dash_df[~dash_df["is_forecast"]]
    month_date = hist["month_date"].max() if not hist.empty else None
    overview = overview.copy()
    overview["month_date"] = (
        pd.Timestamp(month_date).date() if pd.notna(month_date) else None
    )
    overview["month_label"] = overview["month_label"].iloc[0]
    return overview[[
        "channel", "month_date", "month_label", "active_customers",
        "spend_per_customer", "month_revenue", "mom_clv_delta", "mom_clv_pct",
        "total_clv", "customers",
    ]]


def build_clv_summary(
    cache_dir: Path = CACHE_DIR,
    dash_df: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    clv = load_clv_summary(cache_dir)
    if clv is None:
        return None

    row: dict = dict(clv)
    if dash_df is not None and not dash_df.empty:
        fc = forecast_customer_summary(dash_df, cache_dir=cache_dir)
        row["growth_1m_delta"] = fc.get("month_1", {}).get("delta")
        row["growth_1m_pct"] = fc.get("month_1", {}).get("delta_pct")
        row["growth_3m_delta"] = fc.get("month_3", {}).get("delta")
        row["growth_3m_pct"] = fc.get("month_3", {}).get("delta_pct")
        row["growth_source"] = fc.get("source", "dashboard_table_flat")
    return pd.DataFrame([row])


def build_all_dash_tables(
    dash_df: pd.DataFrame,
    cache_dir: Path = CACHE_DIR,
    run_at: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    """Build and persist all supplemental dash tables. Returns name -> DataFrame."""
    ts = run_at or datetime.now(timezone.utc)
    tables: dict[str, pd.DataFrame] = {
        "dash_order_channel_monthly": build_order_channel_monthly(cache_dir),
        "dash_ga4_tracking_monthly": build_ga4_tracking_monthly(cache_dir),
        "dash_channel_segment_alltime": build_channel_segment_alltime(cache_dir),
        "dash_overview_channels": build_overview_channels(dash_df),
    }
    clv = build_clv_summary(cache_dir, dash_df)
    if clv is not None:
        tables["dash_clv_summary"] = clv

    from shared import sources

    for name, frame in tables.items():
        frame = frame.copy()
        frame["run_at"] = ts
        try:
            sources.write(cache_dir, f"{name}.parquet", frame)
        except Exception as _exc:
            print(f"  WARNING: cache write skipped for {name} — {_exc}")
        tables[name] = frame
    return tables
