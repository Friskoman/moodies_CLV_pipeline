"""tw_validator.py — Triple Whale LTV benchmark enrichment (F-06 / NF-02).

Adds tw_ltv_benchmark, tw_vs_model_delta_pct, and tw_fetch_status columns to
a channel forecast DataFrame. All exceptions are caught internally — this module
never raises.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from shared.tw_summary_client import extract_ltv, fetch_tw_summary


def _safe_fetch_ltv(
    api_key: str | None,
    shop_domain: str | None,
    period_days: int,
) -> tuple[float | None, str]:
    """Fetch store-level LTV from Triple Whale. Never raises."""
    resp = fetch_tw_summary(
        api_key=api_key or os.environ.get("TW_API_KEY"),
        shop_domain=shop_domain or os.environ.get("TW_SHOP_DOMAIN"),
        period_days=period_days,
        timeout=10,
        max_retries=2,
    )
    if resp.status != "ok":
        if resp.status == "unavailable":
            return (None, "unavailable")
        if resp.status.startswith("rate_limited"):
            return (None, resp.status)
        if resp.status.startswith("error"):
            return (None, resp.status)
        return (None, resp.status)

    ltv = extract_ltv(resp.metrics)
    if ltv is None:
        return (None, f"ltv_key_not_found: keys={list(resp.metrics.keys())}")
    return (float(ltv), "ok")


def enrich_with_tw_benchmark(
    df_forecast: pd.DataFrame,
    *,
    api_key: str | None = None,
    shop_domain: str | None = None,
    period_days: int = 90,
) -> pd.DataFrame:
    """Append TW benchmark columns. Never raises."""
    result = df_forecast.copy()
    ltv, status = _safe_fetch_ltv(api_key, shop_domain, period_days)

    result["tw_ltv_benchmark"] = ltv
    result["tw_fetch_status"] = status

    if ltv is not None and "clv_3m" in result.columns:
        model_avg = result.groupby("channel_name")["clv_3m"].transform("mean")
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = ((model_avg - ltv) / ltv) * 100.0
        result["tw_vs_model_delta_pct"] = delta
    else:
        result["tw_vs_model_delta_pct"] = np.nan

    return result
