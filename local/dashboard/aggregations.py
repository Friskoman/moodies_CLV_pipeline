"""Dashboard aggregations — minimal I/O for growth KPIs only."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from dashboard.format_utils import as_float, as_int
from dashboard.active_customer_forecast import forecast_active_customer_growth
from shared.paths import CACHE_DIR


def current_and_prior_month(df: pd.DataFrame) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Latest factual month and the one before it."""
    hist = df[~df["is_forecast"]]
    if hist.empty:
        return None, None
    months = sorted(hist["month_date"].unique())
    cur = months[-1]
    prev = months[-2] if len(months) >= 2 else None
    return cur, prev


def _channel_month_stats(df: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """Per-channel active customers and spend-per-customer for one factual month."""
    sub = df[(~df["is_forecast"]) & (df["month_date"] == month)].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["avg_clv_actual"] = pd.to_numeric(sub["avg_clv_actual"], errors="coerce").fillna(0)
    sub["n_month"] = pd.to_numeric(sub["n_month"], errors="coerce").fillna(0)
    sub["month_revenue"] = sub["avg_clv_actual"] * sub["n_month"]
    agg = (
        sub.groupby("channel", as_index=False)
        .agg(
            active_customers=("n_month", "sum"),
            month_revenue=("month_revenue", "sum"),
        )
    )
    active = pd.to_numeric(agg["active_customers"], errors="coerce").fillna(0)
    revenue = pd.to_numeric(agg["month_revenue"], errors="coerce").fillna(0)
    agg["spend_per_customer"] = (
        revenue.div(active.where(active > 0)).fillna(0).round(2)
    )
    return agg


def channel_summary(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby("channel", as_index=False)
        .agg(
            customers=("channel_customer_count", "first"),
            total_clv=("channel_total_clv", "first"),
        )
        .sort_values("total_clv", ascending=False)
    )
    # Pass through new order-level and TW columns if present
    for col, alias in [
        ("channel_current_month_revenue", "current_month_revenue"),
        ("channel_tw_revenue", "tw_revenue"),
        ("channel_tw_window_label", "tw_window_label"),
        ("channel_tw_coverage_pct", "tw_coverage_pct"),
    ]:
        if col in df.columns:
            src = df.groupby("channel")[col].first()
            agg = agg.merge(
                src.rename(alias).reset_index(), on="channel", how="left"
            )
    return agg


def monthly_channel_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Landing-page metrics: this month vs prior month + lifetime CLV."""
    cur, prev = current_and_prior_month(df)
    if cur is None:
        return pd.DataFrame()

    cur_stats = _channel_month_stats(df, cur).set_index("channel")
    prev_stats = (
        _channel_month_stats(df, prev).set_index("channel")
        if prev is not None else pd.DataFrame()
    )
    lifetime = channel_summary(df).set_index("channel")

    rows: list[dict] = []
    for channel in lifetime.index:
        if channel in cur_stats.index:
            raw_spend = cur_stats.loc[channel, "spend_per_customer"]
            raw_active = cur_stats.loc[channel, "active_customers"]
            spend = as_float(raw_spend)
            active = as_int(raw_active)
        else:
            spend = 0.0
            active = 0
        month_rev = (
            float(cur_stats.loc[channel, "month_revenue"])
            if channel in cur_stats.index else 0.0
        )
        prev_spend = (
            float(prev_stats.loc[channel, "spend_per_customer"])
            if not prev_stats.empty and channel in prev_stats.index
            else None
        )
        if prev_spend is not None and not pd.isna(prev_spend) and prev_spend > 0 and not pd.isna(spend):
            mom_clv_delta = round(float(spend) - float(prev_spend), 2)
            mom_clv_pct = round(mom_clv_delta / float(prev_spend) * 100, 1)
        else:
            mom_clv_delta = None
            mom_clv_pct = None

        def _get(col: str) -> object:
            return lifetime.loc[channel, col] if col in lifetime.columns else None

        rows.append({
            "channel": channel,
            "month_label": pd.Timestamp(cur).strftime("%B %Y"),
            "active_customers": active,
            "spend_per_customer": spend,
            "month_revenue": month_rev,
            "mom_clv_delta": mom_clv_delta,
            "mom_clv_pct": mom_clv_pct,
            "total_clv": float(lifetime.loc[channel, "total_clv"]),
            "customers": as_int(lifetime.loc[channel, "customers"]),
            "current_month_revenue": _get("current_month_revenue"),
            "tw_revenue": _get("tw_revenue"),
            "tw_window_label": _get("tw_window_label"),
            "tw_coverage_pct": _get("tw_coverage_pct"),
        })

    out = pd.DataFrame(rows).sort_values("total_clv", ascending=False).reset_index(drop=True)
    out["active_customers"] = (
        pd.to_numeric(out["active_customers"], errors="coerce").fillna(0).astype(int)
    )
    out["customers"] = (
        pd.to_numeric(out["customers"], errors="coerce").fillna(0).astype(int)
    )
    for col in ("spend_per_customer", "month_revenue", "mom_clv_delta", "mom_clv_pct"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def overview_month_totals(overview: pd.DataFrame) -> dict:
    """Store-wide KPIs for the current factual month only."""
    if overview.empty:
        return {
            "n_channels": 0,
            "active_customers": 0,
            "avg_clv": 0.0,
            "month_revenue": 0.0,
        }
    active = as_int(pd.to_numeric(overview["active_customers"], errors="coerce").sum())
    revenue = as_float(pd.to_numeric(overview["month_revenue"], errors="coerce").sum())
    avg_clv = round(revenue / active, 2) if active > 0 else 0.0
    return {
        "n_channels": len(overview),
        "active_customers": active,
        "avg_clv": avg_clv,
        "month_revenue": revenue,
    }


def _forecast_customers_at_horizon(df: pd.DataFrame, horizon: int, cur_n: int) -> dict:
    """Active-customer delta: current factual month vs forecast at ``horizon``."""
    cur, _ = current_and_prior_month(df)
    if cur is None:
        return {"delta": 0, "delta_pct": None, "forecast_n": 0}
    fc_sub = df[df["is_forecast"] & (df["horizon_index"] == horizon)]
    fc_n = as_int(pd.to_numeric(fc_sub["n_month"], errors="coerce").sum()) if not fc_sub.empty else cur_n
    delta = fc_n - cur_n
    delta_pct = round(delta / cur_n * 100, 1) if cur_n > 0 else None
    return {"delta": delta, "delta_pct": delta_pct, "forecast_n": fc_n}


def forecast_customer_summary(
    df: pd.DataFrame, cache_dir: Path = CACHE_DIR
) -> dict:
    """Expected change in active customers at 1- and 3-month horizons."""
    cur, _ = current_and_prior_month(df)
    if cur is None:
        empty = {"delta": 0, "delta_pct": None, "forecast_n": 0}
        return {"current_active": 0, "month_1": empty, "month_3": empty}

    cur_sub = df[(~df["is_forecast"]) & (df["month_date"] == cur)]
    cur_n = as_int(pd.to_numeric(cur_sub["n_month"], errors="coerce").sum()) if not cur_sub.empty else 0

    growth = forecast_active_customer_growth(cur_n, cache_dir=cache_dir)
    if growth is not None:
        return growth

    return {
        "current_active": cur_n,
        "month_1": _forecast_customers_at_horizon(df, 1, cur_n),
        "month_3": _forecast_customers_at_horizon(df, 3, cur_n),
        "source": "dashboard_table_flat",
    }


def segment_counts(df: pd.DataFrame, channel: str) -> pd.DataFrame:
    sub = df[df["channel"] == channel].drop_duplicates("segment")
    return (
        sub[["segment", "segment_customer_count"]]
        .rename(columns={"segment_customer_count": "customers"})
        .sort_values("customers", ascending=False)
    )


def segment_value(df: pd.DataFrame, channel: str) -> pd.DataFrame:
    """Per-segment customers + total CLV contribution for one channel."""
    sub = df[df["channel"] == channel].drop_duplicates("segment")
    cols = ["segment", "segment_customer_count"]
    if "segment_total_clv" in sub.columns:
        cols.append("segment_total_clv")
    out = sub[cols].rename(
        columns={
            "segment_customer_count": "customers",
            "segment_total_clv": "total_clv",
        }
    )
    if "total_clv" in out.columns:
        out = out.sort_values("total_clv", ascending=False)
    return out.reset_index(drop=True)
