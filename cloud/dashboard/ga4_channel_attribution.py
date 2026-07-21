"""ga4_channel_attribution.py — real marketing channel per *current* customer.

Bridge (GA4 user_pseudo_id -> Shopify customer_id):
  (a) ecommerce.transaction_id -> orders.parquet order_id / order_name
  (b) GA4 user_id (email when logged in) -> customers.parquet email

Public API:
    build_customer_channels(client=None, cache_dir=CACHE_DIR,
                            lookback_days=90) -> pd.DataFrame | None
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from shared.channel_identity import map_ga4_display
from shared.paths import CACHE_DIR, DEFAULT_GCP_CREDENTIALS, GA4_DATASET, GCP_PROJECT, bq_client

_DEFAULT_CRED = DEFAULT_GCP_CREDENTIALS


def map_channel(source: str | None, medium: str | None) -> str:
    """Map GA4 (source, medium) → Dutch dashboard display label."""
    return map_ga4_display(source, medium, locale="nl")


def _make_bq_client(credentials_path: Path | None):
    return bq_client(credentials_path)


def _build_bridges(cache_dir: Path):
    from shared import sources

    orders = sources.read(cache_dir, "orders.parquet")
    customers = sources.read(cache_dir, "customers.parquet")
    orders["customer_id"] = orders["customer_id"].astype(str).str.split("/").str[-1]
    orders["order_id"] = orders["order_id"].astype(str).str.split("/").str[-1]
    customers["customer_id"] = customers["customer_id"].astype(str).str.split("/").str[-1]

    oid2c = orders.drop_duplicates("order_id").set_index("order_id")["customer_id"]
    onm2c = orders.drop_duplicates("order_name").set_index("order_name")["customer_id"]
    email2c = (
        customers.dropna(subset=["email"])
        .assign(_ek=lambda d: d["email"].str.lower().str.strip())
        .drop_duplicates("_ek")
        .set_index("_ek")["customer_id"]
    )
    return oid2c, onm2c, email2c


def build_customer_channels(
    client=None,
    cache_dir: Path = CACHE_DIR,
    lookback_days: int = 90,
) -> pd.DataFrame | None:
    """One row per current customer with Dutch display channel label."""
    try:
        client = client or bq_client(_DEFAULT_CRED)
        sql = f"""
        WITH ev AS (
          SELECT
            user_pseudo_id,
            user_id AS email,
            traffic_source.source AS source,
            traffic_source.medium AS medium,
            ecommerce.transaction_id AS txn_id,
            event_timestamp
          FROM `{GCP_PROJECT}.{GA4_DATASET}.events_*`
          WHERE _TABLE_SUFFIX BETWEEN
            FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {lookback_days} DAY))
            AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
        ),
        first_touch AS (
          SELECT user_pseudo_id,
                 ARRAY_AGG(STRUCT(source, medium) ORDER BY event_timestamp LIMIT 1)[OFFSET(0)] AS ft,
                 ARRAY_AGG(DISTINCT txn_id IGNORE NULLS) AS txn_ids,
                 ANY_VALUE(email) AS email
          FROM ev
          GROUP BY user_pseudo_id
        )
        SELECT user_pseudo_id, ft.source AS ga4_source, ft.medium AS ga4_medium,
               txn_ids, email
        FROM first_touch
        """
        df = client.query(sql).to_dataframe()
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: GA4 channel attribution unavailable — {exc}")
        return None

    if df is None or df.empty:
        return None

    oid2c, onm2c, email2c = _build_bridges(cache_dir)

    def _bridge(row) -> str | None:
        txns = row["txn_ids"]
        txns = list(txns) if txns is not None else []
        for t in txns:
            ts = str(t).lstrip("#")
            if ts in oid2c.index:
                return oid2c[ts]
            if ts in onm2c.index:
                return onm2c[ts]
        if row["email"]:
            ek = str(row["email"]).lower().strip()
            if ek in email2c.index:
                return email2c[ek]
        return None

    df["customer_id"] = df.apply(_bridge, axis=1)
    df = df.dropna(subset=["customer_id"]).copy()
    df["channel"] = [map_channel(s, m) for s, m in zip(df["ga4_source"], df["ga4_medium"])]

    return (
        df.sort_values("customer_id")
        .drop_duplicates("customer_id")[["customer_id", "channel", "ga4_source", "ga4_medium"]]
        .reset_index(drop=True)
    )


def main() -> None:
    out = build_customer_channels()
    if out is None:
        print("Channel attribution produced no output.")
        return
    out_path = CACHE_DIR / "customer_channel_ga4.parquet"
    out.to_parquet(out_path, index=False)
    print(f"Saved {out_path.name}: {len(out):,} current customers attributed")
    print(out["channel"].value_counts().to_string())


if __name__ == "__main__":
    main()
