"""channel_completeness.py — validate GA4 channel completeness vs Triple Whale.

Triple Whale is treated as the reference ("source of truth") for marketing
channels. We pull a per-channel breakdown from both GA4 (BigQuery export) and
Triple Whale, normalize BOTH into the one canonical typed frame defined in
``shared.channel_schema``, then measure how complete/correct the GA4-derived
channels are and which channels we are blind to.

Both source frames are made "equal with type": identical columns, identical
dtypes, identical canonical channel key set (see channel_schema). The comparison
is therefore a clean 1:1 outer join on the canonical channel.

Reproducible & safe
-------------------
``DATA_SOURCE`` controls where the per-channel breakdowns come from:
  * "parquet"  — read cached ga4_channel_breakdown.parquet / tw_channel_breakdown.parquet
  * "api"      — pull live (GA4 via BigQuery, TW via summary-page/get-data)
  * "auto"     — api when credentials exist, else parquet, else empty (graceful)
Secrets stay in ``data/API_keys/`` (TW key file) or env vars (TW_API_KEY); they
are never hardcoded. Every external call degrades gracefully — a missing key or
BigQuery error yields an empty (all-zero) typed frame rather than a crash.

Public API
----------
aggregate_ga4_channels(raw_df) -> pd.DataFrame          (typed canonical frame)
aggregate_tw_channels(records) -> pd.DataFrame          (typed canonical frame)
channel_completeness(ga4, tw, metric) -> pd.DataFrame   (value/gap/%-gap per channel)
missing_channels(ga4, tw, metric) -> dict               (present-in-X-absent-in-Y)
build_report(...) -> ChannelCompletenessReport          (orchestrates + saves)
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from shared.channel_schema import (
    CHANNEL_VALUES,
    METRIC_COLUMNS,
    Channel,
    assert_frames_aligned,
    map_ga4,
    map_tw_channel,
    to_canonical_frame,
    validate_channel_frame,
)

from shared.paths import (
    CACHE_DIR,
    DEFAULT_GCP_CREDENTIALS,
    GA4_DATASET,
    GCP_PROJECT,
    bq_client,
)
from shared.tw_summary_client import (
    DEFAULT_SHOP_DOMAIN,
    fetch_tw_summary,
    parse_tw_metrics_list,
    resolve_tw_api_key,
)

_DEFAULT_CRED = DEFAULT_GCP_CREDENTIALS
_DEFAULT_SHOP_DOMAIN = DEFAULT_SHOP_DOMAIN

#: Window matches the GA4 pipeline default (GA4_NUM_DAYS).
GA4_NUM_DAYS = int(os.environ.get("GA4_NUM_DAYS", "30"))
DATA_SOURCE = os.environ.get("CHANNEL_VALIDATION_SOURCE", "auto")  # parquet|api|auto

#: TW summary endpoint (api-key accessible) and its documented channel filters.
TW_ENDPOINT = "https://api.triplewhale.com/api/v2/summary-page/get-data"
TW_CHANNELS = [
    "google", "meta", "tiktok", "snapchat", "pinterest",
    "email", "sms", "organic", "direct", "referral",
]

GA4_BREAKDOWN_PARQUET = CACHE_DIR / "ga4_channel_breakdown.parquet"
TW_BREAKDOWN_PARQUET = CACHE_DIR / "tw_channel_breakdown.parquet"
REPORT_PARQUET = CACHE_DIR / "channel_completeness_report.parquet"

# Research validation warning thresholds (console only — no live pipeline hooks).
COVERAGE_WARN_PCT = 70.0
MISSING_REVENUE_WARN_EUR = 500.0
DEFAULT_VALIDATION_METRIC = "revenue"


# ── GA4 side ───────────────────────────────────────────────────────────────


def fetch_ga4_channel_breakdown(client=None, num_days: int = GA4_NUM_DAYS) -> pd.DataFrame:
    """Raw GA4 per (source, medium): sessions, orders, revenue over the window.

    Returns columns [source, medium, sessions, orders, revenue]. Returns an empty
    frame (same columns) on any credential/BigQuery error — never raises.
    """
    cols = ["source", "medium", "sessions", "orders", "revenue"]
    try:
        client = client or bq_client(_DEFAULT_CRED)
        sql = f"""
        WITH ev AS (
          SELECT
            traffic_source.source AS source,
            traffic_source.medium AS medium,
            CONCAT(user_pseudo_id, CAST(
              (SELECT value.int_value FROM UNNEST(event_params)
               WHERE key = 'ga_session_id') AS STRING)) AS session_key,
            event_name,
            ecommerce.purchase_revenue AS purchase_revenue
          FROM `{GCP_PROJECT}.{GA4_DATASET}.events_*`
          WHERE _TABLE_SUFFIX BETWEEN
            FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_days} DAY))
            AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
        )
        SELECT
          source,
          medium,
          COUNT(DISTINCT session_key)                              AS sessions,
          COUNTIF(event_name = 'purchase')                         AS orders,
          SUM(IF(event_name = 'purchase', purchase_revenue, 0))    AS revenue
        FROM ev
        GROUP BY source, medium
        """
        df = client.query(sql).to_dataframe()
        return df.reindex(columns=cols)
    except Exception as exc:  # noqa: BLE001 — graceful skip on any GA4/credential error
        print(f"WARNING: GA4 channel breakdown unavailable — {exc}")
        return pd.DataFrame(columns=cols)


def aggregate_ga4_channels(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Map raw GA4 (source, medium) rows to the canonical typed per-channel frame."""
    if raw_df is None or raw_df.empty:
        return to_canonical_frame([])
    df = raw_df.copy()
    df["channel"] = [map_ga4(s, m) for s, m in zip(df.get("source"), df.get("medium"))]
    return to_canonical_frame(df[["channel", *[c for c in METRIC_COLUMNS if c in df.columns]]])


# ── Triple Whale side ────────────────────────────────────────────────────────


# Per TW channel filter id → (orders_metric, revenue_metric, sessions_metric).
# Confirmed against live summary-page/get-data for moodies-undies.myshopify.com.
# ``None`` orders → derive from revenue / CPA or revenue / AOV where noted.
_TW_METRIC_KEYS: dict[str, tuple[str | None, str | None, str | None]] = {
    "google": (None, "googleConversionValue", "totalGoogleAdsClicks"),
    "meta": ("facebookPurchases", "facebookConversionValue", "facebookClicks"),
    "tiktok": (None, None, None),
    "snapchat": (None, None, None),
    "pinterest": ("pinterestPurchases", "pinterestConversionValue", "pinterestClicks"),
    "email": (None, "klaviyoPlacedOrderSales", None),
    "sms": (None, None, None),
    "organic": (None, None, None),
    "direct": (None, None, None),
    "referral": (None, None, None),
}


def _tw_orders_from_metrics(tw_channel: str, metrics: dict[str, float]) -> float | None:
    orders_key, _, _ = _TW_METRIC_KEYS.get(tw_channel, (None, None, None))
    if orders_key and orders_key in metrics:
        return metrics[orders_key]
    # Email: no direct order count in summary — estimate from Klaviyo revenue / AOV.
    if tw_channel == "email" and metrics.get("klaviyoPlacedOrderSales") and metrics.get("shopifyAov"):
        return metrics["klaviyoPlacedOrderSales"] / metrics["shopifyAov"]
    return None


def breakdown_from_tw_metrics(metrics: dict[str, float]) -> pd.DataFrame:
    """Build raw [tw_channel, orders, revenue, sessions] from one summary metrics dict."""
    rows: list[dict] = []
    for ch in TW_CHANNELS:
        _, rev_key, sess_key = _TW_METRIC_KEYS.get(ch, (None, None, None))
        revenue = metrics.get(rev_key) if rev_key else None
        orders = _tw_orders_from_metrics(ch, metrics)
        sessions = metrics.get(sess_key) if sess_key else None
        if any(v not in (None, 0, 0.0) for v in (orders, revenue, sessions)):
            rows.append({
                "tw_channel": ch,
                "orders": orders,
                "revenue": revenue,
                "sessions": sessions or 0.0,
            })
    cols = ["tw_channel", "orders", "revenue", "sessions"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def fetch_tw_summary_metrics(
    api_key: str,
    shop_domain: str,
    period_days: int = GA4_NUM_DAYS,
    max_retries: int = 5,
) -> dict[str, float]:
    """One POST to summary-page/get-data → flat metricId → value dict."""
    resp = fetch_tw_summary(
        api_key=api_key,
        shop_domain=shop_domain,
        period_days=period_days,
        max_retries=max_retries,
    )
    if resp.status != "ok":
        raise RuntimeError(f"TW fetch failed: {resp.status}")
    return resp.metrics


def fetch_tw_channel_breakdown(
    api_key: str | None = None,
    shop_domain: str | None = None,
    period_days: int = GA4_NUM_DAYS,
    fetch_summary_fn=None,
) -> pd.DataFrame:
    """Raw Triple Whale per-channel breakdown from ONE summary-page call.

    ``fetch_summary_fn() -> dict[str, float]`` is injectable for tests. Returns
    an empty frame when the TW key is absent or the call fails — never raises.
    """
    if fetch_summary_fn is None:
        key = resolve_tw_api_key(api_key)
        if not key:
            print("WARNING: Triple Whale key absent — TW breakdown unavailable")
            return pd.DataFrame(columns=["tw_channel", "orders", "revenue", "sessions"])
        domain = shop_domain or _DEFAULT_SHOP_DOMAIN
        fetch_summary_fn = lambda: fetch_tw_summary_metrics(key, domain, period_days)  # noqa: E731

    try:
        metrics = fetch_summary_fn() or {}
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: TW summary fetch failed — {exc}")
        return pd.DataFrame(columns=["tw_channel", "orders", "revenue", "sessions"])
    return breakdown_from_tw_metrics(metrics)


def aggregate_tw_channels(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Map raw TW channel rows to the canonical typed per-channel frame."""
    if raw_df is None or raw_df.empty:
        return to_canonical_frame([])
    df = raw_df.copy()
    df["channel"] = [map_tw_channel(c) for c in df.get("tw_channel")]
    keep = ["channel"] + [c for c in METRIC_COLUMNS if c in df.columns]
    return to_canonical_frame(df[keep])


# ── Completeness + missing-channel reporting ─────────────────────────────────


def channel_completeness(ga4: pd.DataFrame, tw: pd.DataFrame, metric: str = "orders") -> pd.DataFrame:
    """Per-channel GA4-vs-TW comparison for ``metric``.

    Columns: channel, ga4, tw, abs_gap (ga4 - tw), pct_gap (% of TW), coverage_pct
    (ga4 / tw). Only channels where at least one source is non-zero are returned,
    sorted by TW value descending (the reference).
    """
    if metric not in METRIC_COLUMNS:
        raise ValueError(f"metric must be one of {METRIC_COLUMNS} (got {metric!r})")
    assert_frames_aligned(ga4, tw)

    g = ga4[metric].astype(float)
    t = tw[metric].astype(float)
    abs_gap = g - t
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_gap = np.where(t != 0, abs_gap / t * 100.0, np.nan)
        coverage = np.where(t != 0, g / t * 100.0, np.nan)

    rep = pd.DataFrame(
        {
            "channel": list(ga4.index.astype(str)),
            "ga4": g.to_numpy(),
            "tw": t.to_numpy(),
            "abs_gap": abs_gap.to_numpy(),
            "pct_gap": pct_gap,
            "coverage_pct": coverage,
        }
    )
    rep = rep[(rep["ga4"] != 0) | (rep["tw"] != 0)].copy()
    return rep.sort_values("tw", ascending=False).reset_index(drop=True)


def missing_channels(ga4: pd.DataFrame, tw: pd.DataFrame, metric: str = "orders") -> dict:
    """Channels present in one source but absent (zero) in the other.

    Returns {"missing_in_ga4": [...], "missing_in_tw": [...]} — machine-readable.
    "Present" = metric strictly greater than zero.
    """
    if metric not in METRIC_COLUMNS:
        raise ValueError(f"metric must be one of {METRIC_COLUMNS} (got {metric!r})")
    assert_frames_aligned(ga4, tw)
    g = ga4[metric].astype(float)
    t = tw[metric].astype(float)
    missing_in_ga4 = [str(c) for c in ga4.index[(t > 0) & (g <= 0)]]
    missing_in_tw = [str(c) for c in ga4.index[(g > 0) & (t <= 0)]]
    return {"missing_in_ga4": missing_in_ga4, "missing_in_tw": missing_in_tw}


def overall_coverage(ga4: pd.DataFrame, tw: pd.DataFrame, metric: str = "orders") -> float:
    """GA4 total / TW total for ``metric`` as a percentage (NaN if TW total is 0)."""
    assert_frames_aligned(ga4, tw)
    t_total = float(tw[metric].sum())
    if t_total == 0:
        return float("nan")
    return float(ga4[metric].sum()) / t_total * 100.0


@dataclass
class ChannelCompletenessReport:
    metric: str
    comparison: pd.DataFrame
    missing: dict
    coverage_pct: float
    ga4: pd.DataFrame
    tw: pd.DataFrame

    def summary_text(self) -> str:
        display = self.comparison
        if not display.empty and "ga4_value" in display.columns:
            display = display.rename(columns={"ga4_value": "ga4", "tw_value": "tw"})
        lines = [
            "Channel completeness — GA4 vs Triple Whale (reference)",
            f"  metric: {self.metric}   overall GA4 coverage: "
            + (f"{self.coverage_pct:.1f}%" if pd.notna(self.coverage_pct) else "n/a"),
            "",
            display.to_string(index=False) if not display.empty
            else "  (no channel activity in either source)",
            "",
            f"  channels in TW but MISSING in GA4: {self.missing['missing_in_ga4'] or 'none'}",
            f"  channels in GA4 but MISSING in TW: {self.missing['missing_in_tw'] or 'none'}",
        ]
        return "\n".join(lines)


# ── Report enrichment (spec schema) ──────────────────────────────────────────


def enrich_comparison(
    comparison: pd.DataFrame,
    metric: str,
    window_days: int,
    run_at: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Rename comparison cols to spec schema + missing flags + metadata."""
    empty_cols = [
        "channel", "metric", "ga4_value", "tw_value", "abs_gap", "pct_gap",
        "coverage_pct", "missing_in_ga4", "missing_in_tw", "window_days", "run_at",
    ]
    if comparison.empty:
        return pd.DataFrame(columns=empty_cols)
    ts = run_at or pd.Timestamp.now(tz="UTC")
    out = comparison.rename(columns={"ga4": "ga4_value", "tw": "tw_value"}).copy()
    out["metric"] = metric
    out["missing_in_ga4"] = (out["tw_value"] > 0) & (out["ga4_value"] <= 0)
    out["missing_in_tw"] = (out["ga4_value"] > 0) & (out["tw_value"] <= 0)
    out["window_days"] = int(window_days)
    out["run_at"] = ts
    return out[empty_cols]


def evaluate_warnings(
    enriched: pd.DataFrame,
    coverage_pct: float,
    *,
    coverage_threshold: float = COVERAGE_WARN_PCT,
    missing_revenue_threshold: float = MISSING_REVENUE_WARN_EUR,
) -> list[str]:
    """Return console WARNING messages (empty if all OK)."""
    msgs: list[str] = []
    if enriched.empty:
        return msgs
    if pd.notna(coverage_pct) and coverage_pct < coverage_threshold:
        msgs.append(
            f"WARNING: GA4 revenue coverage {coverage_pct:.1f}% is below "
            f"{coverage_threshold:.0f}% vs Triple Whale"
        )
    high_missing = enriched[
        enriched["missing_in_ga4"] & (enriched["tw_value"] > missing_revenue_threshold)
    ]
    for _, row in high_missing.iterrows():
        msgs.append(
            f"WARNING: channel '{row['channel']}' has €{row['tw_value']:,.2f} in TW "
            f"but €0 in GA4"
        )
    return msgs


# ── Orchestration ────────────────────────────────────────────────────────────


def _load_ga4_frame(source: str, num_days: int) -> pd.DataFrame:
    if source in ("parquet",) or (source == "auto" and GA4_BREAKDOWN_PARQUET.exists()
                                   and not _DEFAULT_CRED.exists()):
        if GA4_BREAKDOWN_PARQUET.exists():
            return aggregate_ga4_channels(pd.read_parquet(GA4_BREAKDOWN_PARQUET))
        return to_canonical_frame([])
    raw = fetch_ga4_channel_breakdown(num_days=num_days)
    if not raw.empty:
        raw.to_parquet(GA4_BREAKDOWN_PARQUET, index=False)
    return aggregate_ga4_channels(raw)


def _load_tw_frame(source: str, period_days: int) -> pd.DataFrame:
    if source in ("parquet",) or (source == "auto" and TW_BREAKDOWN_PARQUET.exists()
                                   and resolve_tw_api_key(None) is None):
        if TW_BREAKDOWN_PARQUET.exists():
            return aggregate_tw_channels(pd.read_parquet(TW_BREAKDOWN_PARQUET))
        return to_canonical_frame([])
    raw = fetch_tw_channel_breakdown(period_days=period_days)
    if not raw.empty:
        raw.to_parquet(TW_BREAKDOWN_PARQUET, index=False)
    return aggregate_tw_channels(raw)


def build_report(
    metric: str = DEFAULT_VALIDATION_METRIC,
    data_source: str = DATA_SOURCE,
    num_days: int = GA4_NUM_DAYS,
    save: bool = True,
) -> ChannelCompletenessReport:
    """End-to-end: load both sides, validate type-equality, compute the report."""
    ga4 = _load_ga4_frame(data_source, num_days)
    tw = _load_tw_frame(data_source, num_days)

    # Enforce — not assume — that both sides are the same typed shape.
    validate_channel_frame(ga4, name="ga4")
    validate_channel_frame(tw, name="tw")
    assert_frames_aligned(ga4, tw)

    comparison = channel_completeness(ga4, tw, metric)
    missing = missing_channels(ga4, tw, metric)
    coverage = overall_coverage(ga4, tw, metric)
    enriched = enrich_comparison(comparison, metric=metric, window_days=num_days)

    report = ChannelCompletenessReport(
        metric=metric, comparison=enriched, missing=missing,
        coverage_pct=coverage, ga4=ga4, tw=tw,
    )
    if save and not enriched.empty:
        enriched.to_parquet(REPORT_PARQUET, index=False)
    return report


def main() -> None:
    import sys

    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    metric = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_VALIDATION_METRIC
    report = build_report(metric=metric)
    print(report.summary_text())
    if not report.comparison.empty:
        print(f"\nSaved {REPORT_PARQUET.name}")


if __name__ == "__main__":
    main()
