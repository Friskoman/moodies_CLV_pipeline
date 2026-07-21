"""dashboard_table.py — assemble dash_channel_segment_monthly.

The single precomputed table that powers the channel x segment CLV dashboard
(Looker Studio or a Colab script). One row per (channel, segment, month).

Cohort
------
"Current customers" = customers GA4 can attribute a channel to within its ~84-day
retention window (customer_channel_ga4.parquet). Each is labelled with its K=5 RFM
segment (cluster_assignments_k5.parquet).

Time series (metric = monthly spend per ACTIVE customer)
--------------------------------------------------------
Each month is an independent SNAPSHOT (not cumulative):
* History (3 calendar months up to NOW): factual — for that month,
  ``avg_clv = month revenue / customers active that month`` and
  ``n_month = customers active that month``. ``is_forecast = False``.
* Forecast (3 months after NOW): linear extrapolation of the last month-on-month
  change in monthly spend per active customer (from the last two active history
  months), with a widening 90% band from historical dispersion.

The lifetime totals (``segment_total_clv`` / ``channel_total_clv``) are
**realised revenue to date only** (no forward CLV) and feed the big number + bar chart.

NOW is anchored to the latest order date in the cache (in production on Cloud Run
it would be the pipeline run date).

Output columns
--------------
channel, segment, month_date, month_label, horizon_index, is_forecast,
avg_clv, avg_clv_actual, avg_clv_forecast, avg_clv_low, avg_clv_high,
n_month, segment_customer_count, channel_customer_count, channel_total_clv

Public API:
    build_dashboard_table(cache_dir=CACHE_DIR) -> pd.DataFrame
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import CACHE_DIR
from dashboard.order_channel_revenue import order_channel_summary

N_HISTORY = 3            # month-ends of factual history (incl. current month)
N_FORECAST = 3           # month-ends of forecast
Z_90 = 1.645             # one-sided 90% normal quantile for the band


def _mom_spend_delta(
    monthly_vals: list[float], monthly_active: list[int]
) -> float:
    """Month-on-month change in spend from the last two active history months."""
    active = [v for v, a in zip(monthly_vals, monthly_active) if a > 0]
    if len(active) < 2:
        return 0.0
    return active[-1] - active[-2]


def forecast_clv_by_month(
    last_val: float,
    monthly_vals: list[float],
    monthly_active: list[int],
    n_forecast: int,
) -> list[float]:
    """Projected spend per active customer for forecast months 1..n (linear MoM trend)."""
    delta = _mom_spend_delta(monthly_vals, monthly_active)
    return [
        round(max(0.0, last_val + delta * f_i), 2)
        for f_i in range(1, n_forecast + 1)
    ]


def _strip(s: pd.Series) -> pd.Series:
    return s.astype(str).str.split("/").str[-1]


def _month_end(ts: pd.Timestamp) -> pd.Timestamp:
    """Month-end timestamp (UTC) for a given timestamp."""
    return (ts + pd.offsets.MonthEnd(0)).normalize()


def _load_inputs(cache_dir: Path):
    from shared import sources
    from dashboard.segment_assignment import build_value_segments

    chan = sources.read(cache_dir, "customer_channel_ga4.parquet")
    chan["customer_id"] = chan["customer_id"].astype(str)

    # Value/loyalty K=5 segments for the CURRENT-customer cohort. Recency-based RFM
    # would collapse all current customers into 'Champions' (they all just bought),
    # so we segment them by value instead. See segment_assignment.build_value_segments.
    seg = build_value_segments(cache_dir, restrict_ids=set(chan["customer_id"]))
    seg["customer_id"] = seg["customer_id"].astype(str)

    orders = sources.read(cache_dir, "orders.parquet")
    orders["customer_id"] = _strip(orders["customer_id"])
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)
    orders = orders[orders["order_cancelled_at"].isna()].copy()
    orders["revenue"] = (
        orders["total_price"] - orders["total_refunded"].fillna(0)
    ).clip(lower=0)

    return chan, seg, orders


def build_dashboard_table(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    chan, seg, orders = _load_inputs(cache_dir)

    # Cohort = attributed current customers, labelled with their K=5 segment
    cohort = chan.merge(seg[["customer_id", "segment"]], on="customer_id", how="left")
    cohort["segment"] = cohort["segment"].fillna("Eenmalig / laag")

    # Anchor NOW to the latest order in cache (run date in production)
    now = _month_end(orders["order_created_at"].max())

    history_ends = [
        _month_end(now - pd.DateOffset(months=i)) for i in range(N_HISTORY - 1, -1, -1)
    ]
    forecast_ends = [
        _month_end(now + pd.DateOffset(months=i)) for i in range(1, N_FORECAST + 1)
    ]

    # Realised lifetime revenue per customer up to NOW — used ONLY for the
    # lifetime totals (big CLV number + segment contribution bar). The monthly
    # LINE uses a per-month snapshot metric (spend per active customer) below.
    cohort_ids = set(cohort["customer_id"])
    ord_cohort = orders[orders["customer_id"].isin(cohort_ids)][
        ["customer_id", "order_created_at", "revenue"]
    ]
    realised_now = (
        ord_cohort[ord_cohort["order_created_at"] <= now]
        .groupby("customer_id")["revenue"].sum()
    )

    def _month_start(me: pd.Timestamp) -> pd.Timestamp:
        return (me + pd.offsets.MonthBegin(-1)).normalize()

    rows: list[dict] = []
    # Channel-level aggregates (repeated on every row for easy scorecards)
    chan_total_clv = {}
    chan_cust_count = {}
    for channel, g in cohort.groupby("channel"):
        rev_now = realised_now.reindex(g["customer_id"]).fillna(0.0)
        chan_total_clv[channel] = float(rev_now.values.sum())
        chan_cust_count[channel] = int(g["customer_id"].nunique())

    for (channel, segment), g in cohort.groupby(["channel", "segment"]):
        ids = set(g["customer_id"])
        n_total = len(ids)
        cell_orders = ord_cohort[ord_cohort["customer_id"].isin(ids)]

        # Realised revenue to date per segment — bar chart.
        rev_now_seg = realised_now.reindex(g["customer_id"]).fillna(0.0)
        seg_total_clv = float(rev_now_seg.values.sum())

        # ── Per-month history: avg spend per ACTIVE customer that month ──────
        # Each month is its own snapshot: N = customers who ordered that month,
        # value = that month's revenue / N. NOT cumulative.
        monthly_vals: list[float] = []
        monthly_active: list[int] = []
        for h_i, me in enumerate(history_ends):
            ms = _month_start(me)
            win = cell_orders[
                (cell_orders["order_created_at"] >= ms)
                & (cell_orders["order_created_at"] <= me)
            ]
            n_active = int(win["customer_id"].nunique())
            rev_month = float(win["revenue"].sum())
            spend = round(rev_month / n_active, 2) if n_active else 0.0
            monthly_vals.append(spend)
            monthly_active.append(n_active)
            rows.append({
                "channel": channel, "segment": segment,
                "month_date": me.date(), "month_label": me.strftime("%Y-%m"),
                "horizon_index": h_i - (N_HISTORY - 1), "is_forecast": False,
                "avg_clv": spend,
                "avg_clv_actual": spend, "avg_clv_forecast": None,
                "avg_clv_low": None, "avg_clv_high": None,
                "n_month": n_active,
                "segment_customer_count": n_total,
                "segment_total_clv": seg_total_clv,
            })

        # Forecast = linear trend from last MoM change; band widens with horizon.
        active_vals = [v for v, a in zip(monthly_vals, monthly_active) if a > 0]
        base = round(float(np.mean(active_vals)), 2) if active_vals else 0.0
        if len(active_vals) > 1:
            sd = float(np.std(active_vals, ddof=1))
        else:
            sd = 0.15 * base  # single data point → assume ±15% monthly variation
        last_val = monthly_vals[-1] if monthly_vals else base
        avg_active = (
            int(round(np.mean([a for a in monthly_active if a > 0])))
            if active_vals else 0
        )
        forecast_vals = forecast_clv_by_month(
            last_val, monthly_vals, monthly_active, N_FORECAST
        )

        # Anchor at NOW (last actual) so the dashed forecast connects to history
        rows.append({
            "channel": channel, "segment": segment,
            "month_date": history_ends[-1].date(),
            "month_label": history_ends[-1].strftime("%Y-%m"),
            "horizon_index": 0, "is_forecast": True,
            "avg_clv": last_val,
            "avg_clv_actual": None, "avg_clv_forecast": last_val,
            "avg_clv_low": last_val, "avg_clv_high": last_val,
            "n_month": monthly_active[-1] if monthly_active else 0,
            "segment_customer_count": n_total,
            "segment_total_clv": seg_total_clv,
        })
        for f_i, me in enumerate(forecast_ends, start=1):
            forecast_val = forecast_vals[f_i - 1]
            half = Z_90 * sd * np.sqrt(f_i)
            rows.append({
                "channel": channel, "segment": segment,
                "month_date": me.date(), "month_label": me.strftime("%Y-%m"),
                "horizon_index": f_i, "is_forecast": True,
                "avg_clv": forecast_val,
                "avg_clv_actual": None, "avg_clv_forecast": forecast_val,
                "avg_clv_low": round(max(0.0, forecast_val - half), 2),
                "avg_clv_high": round(forecast_val + half, 2),
                "n_month": avg_active,
                "segment_customer_count": n_total,
                "segment_total_clv": seg_total_clv,
            })

    df = pd.DataFrame(rows)
    df["channel_customer_count"] = df["channel"].map(chan_cust_count)

    # Order-level channel revenue (replaces first-touch cohort lifetime revenue)
    ch_sum = order_channel_summary(cache_dir)
    if not ch_sum.empty:
        ch_idx = ch_sum.set_index("channel")
        df["channel_total_clv"] = (
            df["channel"].map(ch_idx["lifetime_revenue"]).fillna(
                df["channel"].map(chan_total_clv)  # fallback to cohort method
            )
        )
        df["channel_current_month_revenue"] = (
            df["channel"].map(ch_idx["current_month_revenue"]).fillna(0.0)
        )
        df["channel_tw_revenue"] = df["channel"].map(
            ch_idx.get("tw_revenue", pd.Series(dtype=float))
        )
        df["channel_tw_window_label"] = df["channel"].map(
            ch_idx.get("tw_window_label", pd.Series(dtype=object))
        )
        df["channel_tw_coverage_pct"] = df["channel"].map(
            ch_idx.get("tw_coverage_pct", pd.Series(dtype=float))
        )
    else:
        df["channel_total_clv"] = df["channel"].map(chan_total_clv)
        df["channel_current_month_revenue"] = 0.0
        df["channel_tw_revenue"] = float("nan")
        df["channel_tw_window_label"] = None
        df["channel_tw_coverage_pct"] = float("nan")
    df["month_date"] = pd.to_datetime(df["month_date"])
    df = df.sort_values(["channel", "segment", "horizon_index", "is_forecast"]).reset_index(drop=True)
    return df


def main() -> None:
    import sys
    from pathlib import Path

    if __package__ is None or __package__ == "":
        _root = Path(__file__).resolve().parents[1]
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))

    df = build_dashboard_table()
    out_path = CACHE_DIR / "dash_channel_segment_monthly.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved {out_path.name}: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"\nChannels: {df['channel'].nunique()} | Segments: {df['segment'].nunique()}")
    print("\nChannel totals (current customers):")
    summ = (
        df.groupby("channel")
        .agg(customers=("channel_customer_count", "first"),
             total_clv=("channel_total_clv", "first"))
        .sort_values("total_clv", ascending=False)
    )
    print(summ.to_string())
    print("\nSample — one channel x segment line:")
    samp = df[(df["channel"] == summ.index[0])]
    seg0 = samp["segment"].iloc[0]
    cols = ["month_label", "horizon_index", "is_forecast", "avg_clv",
            "avg_clv_low", "avg_clv_high", "segment_customer_count"]
    print(f"  {summ.index[0]} / {seg0}:")
    print(samp[samp["segment"] == seg0][cols].to_string(index=False))


if __name__ == "__main__":
    main()
