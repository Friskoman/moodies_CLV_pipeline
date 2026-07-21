"""Smoke tests for illustrative full-coverage GA4 synthetic demo."""
import pandas as pd

from research.synthetic_ga4_complete import (
    build_synthetic_enriched,
    classify_vanderveld,
)


def test_build_synthetic_has_full_ga4_coverage():
    base = pd.DataFrame({
        "customer_id": ["1", "2"],
        "recency_days": [10, 100],
        "frequency": [1, 3],
        "monetary": [50.0, 200.0],
        "klav_opens": [0.0, 5.0],
    })
    out = build_synthetic_enriched(base, seed=0)
    assert out["ga4_conversion_rate"].notna().all()
    assert out["vanderveld_type_synthetic"].ne("Unknown").all()


def test_classify_buyer():
    row = pd.DataFrame([{
        "ga4_conversion_rate": 0.5,
        "ga4_checkout_rate": 0.2,
        "add_to_cart_rate": 0.1,
        "view_item_rate": 0.3,
        "view_item_list_rate": 0.0,
        "avg_funnel_depth": 3.0,
    }])
    assert classify_vanderveld(row).iloc[0] == "Buyer"
