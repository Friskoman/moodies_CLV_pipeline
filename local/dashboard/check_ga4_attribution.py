"""Why GA4 over-counts Google Ads: purchase-level vs first-touch cohort."""
from __future__ import annotations

import pandas as pd

from shared.channel_identity import map_ga4_display
from shared.paths import CACHE_DIR, DEFAULT_GCP_CREDENTIALS, GCP_PROJECT, GA4_DATASET, bq_client


def main() -> None:
    client = bq_client(DEFAULT_GCP_CREDENTIALS)
    sql = f"""
    WITH purchases AS (
      SELECT
        ecommerce.transaction_id AS txn_id,
        traffic_source.source AS source,
        traffic_source.medium AS medium,
        collected_traffic_source.manual_source AS manual_source,
        collected_traffic_source.manual_medium AS manual_medium,
        ecommerce.purchase_revenue AS revenue
      FROM `{GCP_PROJECT}.{GA4_DATASET}.events_*`
      WHERE _TABLE_SUFFIX BETWEEN '20260501' AND '20260531'
        AND event_name = 'purchase'
        AND ecommerce.transaction_id IS NOT NULL
    )
    SELECT * FROM purchases
    """
    ga4 = client.query(sql).to_dataframe()
    ga4["channel_session"] = [
        map_ga4_display(s, m) for s, m in zip(ga4["source"], ga4["medium"])
    ]
    ga4["channel_manual"] = [
        map_ga4_display(s, m) for s, m in zip(ga4["manual_source"], ga4["manual_medium"])
    ]

    print("=== GA4 May 2026 — channel on PURCHASE event (session source/medium) ===")
    sess = (
        ga4.groupby("channel_session")
        .agg(orders=("txn_id", "count"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )
    print(sess.head(12).to_string())

    print("\n=== GA4 May 2026 — channel on PURCHASE (manual/collected attribution) ===")
    man = (
        ga4.groupby("channel_manual")
        .agg(orders=("orders", "count") if "orders" in ga4.columns else ("txn_id", "count"),
             revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )
    man = (
        ga4.groupby("channel_manual")
        .agg(orders=("txn_id", "count"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )
    print(man.head(12).to_string())

    chan = pd.read_parquet(CACHE_DIR / "customer_channel_ga4.parquet")
    print("\n=== Dashboard cohort — FIRST touch in 90d window (per customer) ===")
    print(chan["channel"].value_counts().head(10).to_string())

    val = pd.read_parquet(CACHE_DIR / "channel_completeness_report.parquet")
    v = (
        val[val["metric"] == "revenue"]
        .sort_values("run_at", ascending=False)
        .groupby("channel")
        .first()
    )
    print("\n=== TW vs GA4 validation (revenue window) ===")
    for ch in ["Google Ads", "Meta Ads", "Email", "Organic Search"]:
        if ch in v.index:
            row = v.loc[ch]
            print(
                f"  {ch}: GA4 EUR {row['ga4_value']:,.0f}  |  "
                f"TW EUR {row['tw_value']:,.0f}  |  "
                f"coverage {row.get('coverage_pct', float('nan')):.0f}%"
            )


if __name__ == "__main__":
    main()
