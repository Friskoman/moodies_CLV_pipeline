"""Shopify orders vs GA4 purchase transaction_ids for a calendar month."""
from __future__ import annotations

import sys

import pandas as pd

from shared.paths import (
    CACHE_DIR,
    DEFAULT_GCP_CREDENTIALS,
    GA4_DATASET,
    GCP_PROJECT,
    bq_client,
)


def _month_window(year: int, month: int) -> tuple[pd.Timestamp, pd.Timestamp, str, str]:
    start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    end = start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    suffix_start = start.strftime("%Y%m%d")
    suffix_end = end.strftime("%Y%m%d")
    return start, end, suffix_start, suffix_end


def _load_shopify_month(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    orders = pd.read_parquet(CACHE_DIR / "orders.parquet")
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)
    orders["customer_id"] = orders["customer_id"].astype(str).str.split("/").str[-1]
    orders["order_id"] = orders["order_id"].astype(str).str.split("/").str[-1]
    orders["order_name"] = orders["order_name"].astype(str)
    active = orders[orders["order_cancelled_at"].isna()].copy()
    month_orders = active[
        (active["order_created_at"] >= start) & (active["order_created_at"] <= end)
    ].copy()
    month_orders["revenue"] = (
        month_orders["total_price"] - month_orders["total_refunded"].fillna(0)
    ).clip(lower=0)
    return month_orders


def _load_ga4_month_txns(suffix_start: str, suffix_end: str) -> set[str]:
    client = bq_client(DEFAULT_GCP_CREDENTIALS)
    sql = f"""
    SELECT DISTINCT ecommerce.transaction_id AS txn_id
    FROM `{GCP_PROJECT}.{GA4_DATASET}.events_*`
    WHERE _TABLE_SUFFIX BETWEEN '{suffix_start}' AND '{suffix_end}'
      AND event_name = 'purchase'
      AND ecommerce.transaction_id IS NOT NULL
    """
    df = client.query(sql).to_dataframe()
    keys: set[str] = set()
    for raw in df["txn_id"].astype(str):
        t = raw.strip()
        keys.add(t)
        keys.add(t.lstrip("#"))
    return keys


def _shopify_keys(row: pd.Series) -> set[str]:
    return {
        str(row["order_id"]),
        str(row["order_name"]),
        str(row["order_name"]).lstrip("#"),
    }


def run_check(year: int, month: int) -> None:
    start, end, suffix_start, suffix_end = _month_window(year, month)
    label = start.strftime("%B %Y")

    shop = _load_shopify_month(start, end)
    ga4_keys = _load_ga4_month_txns(suffix_start, suffix_end)

    shop["in_ga4"] = shop.apply(
        lambda r: bool(_shopify_keys(r) & ga4_keys), axis=1
    )

    n_total = len(shop)
    n_match = int(shop["in_ga4"].sum())
    rev_total = float(shop["revenue"].sum())
    rev_match = float(shop.loc[shop["in_ga4"], "revenue"].sum())

    print(f"=== Shopify vs GA4 — {label} ===")
    print(f"Shopify active orders: {n_total:,}")
    print(f"Shopify revenue:       EUR {rev_total:,.2f}")
    print(f"GA4 purchase txns:     {len(ga4_keys):,} distinct transaction_id values")
    print()
    print("Match: Shopify order_id or order_name in GA4 purchase transaction_id")
    print(f"  Orders:  {n_match:,} / {n_total:,} = {n_match / n_total * 100:.1f}%")
    print(f"  Revenue: EUR {rev_match:,.2f} / EUR {rev_total:,.2f} = {rev_match / rev_total * 100:.1f}%")
    print(f"  Missing: {n_total - n_match:,} orders not found in GA4 purchases")

    # Reverse check: GA4 txns that match a May Shopify order
    shop_all_keys: set[str] = set()
    for _, r in shop.iterrows():
        shop_all_keys |= _shopify_keys(r)
    ga4_in_shop = sum(1 for k in ga4_keys if k in shop_all_keys)
    print()
    print(f"GA4 txns matching a {label} Shopify order: {ga4_in_shop:,} / {len(ga4_keys):,}")


def main() -> None:
    if len(sys.argv) >= 3:
        year, month = int(sys.argv[1]), int(sys.argv[2])
    else:
        year, month = 2026, 5
    run_check(year, month)


if __name__ == "__main__":
    main()
