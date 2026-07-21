"""Canonical RFM feature builder — shared by pipeline and research notebooks."""
from __future__ import annotations

import pandas as pd

from shared.channel_identity import map_shopify_source_name


def _strip_gid(series: pd.Series) -> pd.Series:
    return series.astype(str).str.split("/").str[-1]


def build_rfm_features(
    df_orders: pd.DataFrame,
    df_customers: pd.DataFrame,
    df_line_items: pd.DataFrame | None = None,
    *,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """One row per customer from active (non-cancelled) Shopify orders.

    Uses ``order_cancelled_at.isna()`` as the active-order filter (canonical).
    When ``df_line_items`` is provided, adds ``first_product_type`` and
    ``days_to_second_purchase``; otherwise those columns are NaN.
    """
    orders = df_orders.copy()
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True, errors="coerce")
    orders["order_cancelled_at"] = pd.to_datetime(orders["order_cancelled_at"], utc=True, errors="coerce")
    orders["customer_id"] = _strip_gid(orders["customer_id"])
    # Strip GID from order_id too, so the line-items join (which strips its own
    # order_id) matches — otherwise first_product_type comes back all-NaN.
    if "order_id" in orders.columns:
        orders["order_id"] = _strip_gid(orders["order_id"])

    active = orders[orders["order_cancelled_at"].isna()].copy()
    now = as_of or pd.Timestamp.now(tz="UTC")

    def _agg(group: pd.DataFrame) -> pd.Series:
        group = group.sort_values("order_created_at")
        total_price = group["total_price"].fillna(0).sum()
        total_refunded = group["total_refunded"].fillna(0).sum()
        total_discounts = group["total_discounts"].fillna(0).sum()
        frequency = len(group)
        monetary = max(0.0, float(total_price - total_refunded))
        return pd.Series({
            "recency_days": (now - group["order_created_at"].max()).days,
            "frequency": frequency,
            "monetary": round(monetary, 2),
            "avg_order_value": round(monetary / frequency, 2) if frequency else 0.0,
            "discount_rate": round(total_discounts / total_price, 4) if total_price else 0.0,
            "has_returned": (group.get("return_status", pd.Series("NO_RETURN", index=group.index)) != "NO_RETURN").any(),
            "first_order_date": group["order_created_at"].min(),
            "last_order_date": group["order_created_at"].max(),
            "acquisition_channel": map_shopify_source_name(group["source_name"].iloc[0]),
        })

    rfm = active.groupby("customer_id").apply(_agg, include_groups=False).reset_index()

    # Days to second purchase
    orders_sorted = active.sort_values(["customer_id", "order_created_at"]).copy()
    orders_sorted["order_rank"] = orders_sorted.groupby("customer_id").cumcount()
    first_dates = orders_sorted[orders_sorted["order_rank"] == 0].set_index("customer_id")["order_created_at"]
    second_dates = orders_sorted[orders_sorted["order_rank"] == 1].set_index("customer_id")["order_created_at"]
    days_to_second = (second_dates - first_dates).dt.days.rename("days_to_second_purchase")
    rfm = rfm.join(days_to_second, on="customer_id")

    if df_line_items is not None and not df_line_items.empty:
        li = df_line_items.copy()
        li["order_id"] = _strip_gid(li["order_id"])
        li_with_date = li.merge(
            active[["order_id", "customer_id", "order_created_at"]],
            on="order_id",
            how="inner",
        )
        first_pt = (
            li_with_date.sort_values("order_created_at")
            .groupby("customer_id")["product_type"]
            .first()
            .rename("first_product_type")
        )
        rfm = rfm.join(first_pt, on="customer_id")
    else:
        rfm["first_product_type"] = pd.NA

    customers = df_customers.copy()
    customers["customer_id"] = _strip_gid(customers["customer_id"])
    for col in ("email_marketing_state", "country_code", "email"):
        if col not in customers.columns:
            customers[col] = pd.NA
    customer_fields = customers[
        ["customer_id", "email_marketing_state", "country_code", "email"]
    ].copy()
    rfm = rfm.merge(customer_fields, on="customer_id", how="left")
    rfm["customer_age_days"] = (now - rfm["first_order_date"]).dt.days

    cols = [
        "customer_id", "recency_days", "frequency", "monetary",
        "avg_order_value", "discount_rate", "has_returned",
        "days_to_second_purchase", "first_product_type", "acquisition_channel",
        "customer_age_days", "email_marketing_state", "country_code",
        "email", "first_order_date",
    ]
    return rfm[cols]
