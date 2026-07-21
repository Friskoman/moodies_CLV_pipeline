"""order_channel_revenue.py — order-level channel attribution.

Each active Shopify order is attributed to the channel recorded on its GA4
purchase event (traffic_source.source/medium). Orders with no GA4 match
are labelled ``Niet getrackt`` (cookie/consent gaps — not Direct).

Public API:
    build_order_channel_revenue(client=None, cache_dir=CACHE_DIR, save=True)
        -> pd.DataFrame | None
    order_channel_summary(cache_dir=CACHE_DIR) -> pd.DataFrame

Internal (testable without BQ):
    _join_and_map_channel(ga4_df, cache_dir) -> pd.DataFrame
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from shared.channel_identity import map_ga4_display
from shared.paths import CACHE_DIR, DEFAULT_GCP_CREDENTIALS, GA4_DATASET, GCP_PROJECT, bq_client

UNTRACKED_CHANNEL = "Niet getrackt"


def _join_and_map_channel(ga4_df: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    """Join GA4 purchase events to Shopify orders and map channel per order.

    ga4_df columns: txn_id (str), source (str | None), medium (str | None)
    Returns one row per active Shopify order.
    """
    from shared import sources

    orders = sources.read(cache_dir, "orders.parquet")
    orders = orders[orders["order_cancelled_at"].isna()].copy()
    orders["order_id"] = orders["order_id"].astype(str).str.split("/").str[-1]
    orders["order_name_norm"] = orders["order_name"].astype(str).str.lstrip("#")
    orders["customer_id"] = orders["customer_id"].astype(str).str.split("/").str[-1]
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)
    orders["revenue"] = (
        orders["total_price"] - orders["total_refunded"].fillna(0)
    ).clip(lower=0)

    # Lookup: stripped txn_id -> (source, medium); first occurrence wins
    ga4_lookup: dict[str, tuple[str | None, str | None]] = {}
    for row in ga4_df.itertuples(index=False):
        key = str(row.txn_id).lstrip("#")
        if key not in ga4_lookup:
            ga4_lookup[key] = (row.source, row.medium)

    # Try order_id first, then order_name_norm
    sources: list[str | None] = []
    mediums: list[str | None] = []
    matched: list[bool] = []
    for r in orders.itertuples(index=False):
        hit = ga4_lookup.get(r.order_id) or ga4_lookup.get(r.order_name_norm)
        sources.append(hit[0] if hit else None)
        mediums.append(hit[1] if hit else None)
        matched.append(hit is not None)

    orders["source"] = sources
    orders["medium"] = mediums
    orders["ga4_matched"] = matched
    orders["channel"] = [
        map_ga4_display(s, m, locale="nl") if is_matched else UNTRACKED_CHANNEL
        for s, m, is_matched in zip(orders["source"], orders["medium"], orders["ga4_matched"])
    ]

    return orders[
        [
            "order_id", "customer_id", "channel", "order_created_at", "revenue",
            "source", "medium", "ga4_matched",
        ]
    ].reset_index(drop=True)


def ensure_attribution_columns(cache_dir: Path = CACHE_DIR) -> None:
    """Relabel legacy parquets that used Direct as the no-match fallback."""
    from shared import sources

    # BQ mode: the in-memory frame is freshly built and already carries
    # ga4_matched — nothing to relabel, and there is no parquet to rewrite.
    if sources.use_bq():
        return
    ocr_path = cache_dir / "order_channel_revenue.parquet"
    if not ocr_path.exists():
        return
    df = pd.read_parquet(ocr_path)
    if "ga4_matched" in df.columns:
        return
    hit = df["source"].notna() | df["medium"].notna()
    df["ga4_matched"] = hit
    df.loc[~hit, "channel"] = UNTRACKED_CHANNEL
    df.to_parquet(ocr_path, index=False)


def build_order_channel_revenue(
    client=None,
    cache_dir: Path = CACHE_DIR,
    save: bool = True,
) -> pd.DataFrame | None:
    """Query GA4 for all purchase events and join to Shopify orders.

    Saves order_channel_revenue.parquet to cache_dir when save=True.
    Returns None if BigQuery is unavailable (dashboard falls back to cached parquet).
    """
    try:
        client = client or bq_client(DEFAULT_GCP_CREDENTIALS)
        sql = f"""
        WITH ranked AS (
          SELECT
            ecommerce.transaction_id AS txn_id,
            traffic_source.source AS source,
            traffic_source.medium AS medium,
            ROW_NUMBER() OVER (
              PARTITION BY ecommerce.transaction_id
              ORDER BY event_timestamp DESC
            ) AS rn
          FROM `{GCP_PROJECT}.{GA4_DATASET}.events_*`
          WHERE event_name = 'purchase'
            AND ecommerce.transaction_id IS NOT NULL
        )
        SELECT txn_id, source, medium FROM ranked WHERE rn = 1
        """
        ga4_df = client.query(sql).to_dataframe()
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: GA4 order channel query failed — {exc}")
        return None

    if ga4_df is None or ga4_df.empty:
        return None

    df = _join_and_map_channel(ga4_df, cache_dir)
    if save:
        from shared import sources

        sources.write(cache_dir, "order_channel_revenue.parquet", df)
        print(f"Saved order_channel_revenue: {len(df):,} orders attributed")
        print(df["channel"].value_counts().head(10).to_string())
    return df


def order_channel_summary(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Per-channel revenue summary: order-level GA4 + Triple Whale benchmark.

    Reads:
      - order_channel_revenue.parquet  (one row per Shopify order)
      - channel_completeness_report.parquet  (TW vs GA4 validation report)

    Returns one row per channel with columns:
      channel, current_month_revenue, lifetime_revenue,
      tw_revenue, tw_window_label, tw_coverage_pct
    """
    from shared import sources

    if not sources.exists(cache_dir, "order_channel_revenue.parquet"):
        return pd.DataFrame(columns=[
            "channel", "current_month_revenue", "lifetime_revenue",
            "tw_revenue", "tw_window_label", "tw_coverage_pct",
        ])

    orders = sources.read(cache_dir, "order_channel_revenue.parquet")
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)

    # Current month = calendar month of the most recent order in the parquet
    now_period = orders["order_created_at"].dt.to_period("M").max()
    in_current = orders["order_created_at"].dt.to_period("M") == now_period

    lifetime = orders.groupby("channel")["revenue"].sum().rename("lifetime_revenue")
    current = (
        orders[in_current].groupby("channel")["revenue"].sum()
        .rename("current_month_revenue")
    )
    summary = lifetime.to_frame().join(current, how="left").fillna(0.0).reset_index()

    # TW benchmark from channel_completeness_report
    if sources.exists(cache_dir, "channel_completeness_report.parquet"):
        tw_raw = sources.read(cache_dir, "channel_completeness_report.parquet")
        tw_rev = tw_raw[tw_raw["metric"] == "revenue"]
        if not tw_rev.empty:
            tw = (
                tw_rev.sort_values("run_at", ascending=False)
                .groupby("channel", as_index=False)
                .first()
            )
            tw["tw_window_label"] = pd.to_datetime(tw["run_at"]).dt.strftime("%b %Y")
            tw = tw.rename(columns={"tw_value": "tw_revenue", "coverage_pct": "tw_coverage_pct"})[
                ["channel", "tw_revenue", "tw_window_label", "tw_coverage_pct"]
            ]
            summary = summary.merge(tw, on="channel", how="left")
            return summary

    # No TW data available
    summary["tw_revenue"] = float("nan")
    summary["tw_window_label"] = None
    summary["tw_coverage_pct"] = float("nan")
    return summary
