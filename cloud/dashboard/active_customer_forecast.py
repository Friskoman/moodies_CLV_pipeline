"""Forecast active-customer growth from historical month-over-month changes.

Uses the same GA4-attributed cohort as ``dashboard_table.py``: customers who
placed at least one order in each calendar month. Projects forward with the
median MoM delta over the lookback window (robust to one-off spikes).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dashboard.format_utils import as_int
from shared.paths import CACHE_DIR

LOOKBACK_MONTHS = 12


def _strip_customer_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.split("/").str[-1]


def _month_end(ts: pd.Timestamp) -> pd.Timestamp:
    return (ts + pd.offsets.MonthEnd(0)).normalize()


def _month_start(me: pd.Timestamp) -> pd.Timestamp:
    return (me + pd.offsets.MonthBegin(-1)).normalize()


def monthly_active_series(
    cache_dir: Path = CACHE_DIR,
    lookback_months: int = LOOKBACK_MONTHS,
) -> pd.Series:
    """Store-wide active customers per month-end for the GA4-attributed cohort."""
    chan_path = cache_dir / "customer_channel_ga4.parquet"
    orders_path = cache_dir / "orders.parquet"
    if not chan_path.exists() or not orders_path.exists():
        return pd.Series(dtype=int)

    chan = pd.read_parquet(chan_path)
    chan["customer_id"] = chan["customer_id"].astype(str)
    cohort_ids = set(chan["customer_id"])

    orders = pd.read_parquet(orders_path)
    orders["customer_id"] = _strip_customer_id(orders["customer_id"])
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)
    orders = orders[orders["order_cancelled_at"].isna()]
    ord_cohort = orders[orders["customer_id"].isin(cohort_ids)].copy()
    if ord_cohort.empty:
        return pd.Series(dtype=int)

    now = _month_end(ord_cohort["order_created_at"].max())
    month_ends = [
        _month_end(now - pd.DateOffset(months=i))
        for i in range(lookback_months - 1, -1, -1)
    ]

    counts: list[int] = []
    for me in month_ends:
        ms = _month_start(me)
        win = ord_cohort[
            (ord_cohort["order_created_at"] >= ms)
            & (ord_cohort["order_created_at"] <= me)
        ]
        counts.append(int(win["customer_id"].nunique()))

    return pd.Series(counts, index=month_ends, dtype=int)


def _horizon_block(cur_n: int, mom_delta: float, horizon: int) -> dict:
    forecast_n = max(0, as_int(round(cur_n + mom_delta * horizon)))
    delta = forecast_n - cur_n
    delta_pct = round(delta / cur_n * 100, 1) if cur_n > 0 else None
    return {"delta": delta, "delta_pct": delta_pct, "forecast_n": forecast_n}


def forecast_active_customer_growth(
    cur_active: int,
    cache_dir: Path = CACHE_DIR,
    lookback_months: int = LOOKBACK_MONTHS,
) -> dict | None:
    """Return 1m / 3m active-customer forecasts, or None if history is absent."""
    series = monthly_active_series(cache_dir, lookback_months=lookback_months)
    if series.empty:
        return None

    cur_n = as_int(series.iloc[-1]) if cur_active <= 0 else cur_active
    deltas = series.diff().dropna()
    if len(deltas) >= 2:
        mom_delta = float(np.median(deltas.to_numpy(dtype=float)))
    elif len(deltas) == 1:
        mom_delta = float(deltas.iloc[0])
    else:
        mom_delta = 0.0

    return {
        "current_active": cur_n,
        "month_1": _horizon_block(cur_n, mom_delta, 1),
        "month_3": _horizon_block(cur_n, mom_delta, 3),
        "source": "mom_median",
        "mom_delta": round(mom_delta, 1),
        "n_history_months": len(series),
    }
