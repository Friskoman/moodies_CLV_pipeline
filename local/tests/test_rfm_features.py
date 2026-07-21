"""Tests for canonical RFM builder."""
import pandas as pd

from shared.rfm_features import build_rfm_features


def _orders():
    return pd.DataFrame([
        {
            "customer_id": "gid://shopify/Customer/1",
            "order_created_at": pd.Timestamp("2024-01-01", tz="UTC"),
            "source_name": "web",
            "order_cancelled_at": pd.NaT,
            "total_price": 50.0,
            "total_discounts": 0.0,
            "total_refunded": 0.0,
            "return_status": "NO_RETURN",
        },
        {
            "customer_id": "gid://shopify/Customer/1",
            "order_created_at": pd.Timestamp("2024-02-01", tz="UTC"),
            "source_name": "web",
            "order_cancelled_at": pd.Timestamp("2024-02-15", tz="UTC"),
            "total_price": 50.0,
            "total_discounts": 0.0,
            "total_refunded": 0.0,
            "return_status": "NO_RETURN",
        },
    ])


def _customers():
    return pd.DataFrame([
        {"customer_id": "gid://shopify/Customer/1", "email": "a@test.com",
         "email_marketing_state": "SUBSCRIBED", "country_code": "NL"},
    ])


def test_cancelled_orders_excluded():
    rfm = build_rfm_features(_orders(), _customers())
    assert rfm.loc[rfm["customer_id"] == "1", "frequency"].iloc[0] == 1


def test_acquisition_channel_mapping():
    rfm = build_rfm_features(_orders(), _customers())
    assert rfm.loc[rfm["customer_id"] == "1", "acquisition_channel"].iloc[0] == "Unknown/Direct"
