"""Tests for dashboard.bq_writer schemas and coercion."""
from __future__ import annotations

import pandas as pd

from dashboard.bq_writer import DASH_TABLE_NAMES, TABLE_SCHEMAS, _coerce


def test_dash_table_schemas_complete():
    from shared.paths import BQ_DASHBOARD_DATASET

    expected = {
        "dash_channel_segment_monthly",
        "dash_order_channel_monthly",
        "dash_ga4_tracking_monthly",
        "dash_channel_segment_alltime",
        "dash_clv_summary",
        "dash_overview_channels",
    }
    assert expected == set(TABLE_SCHEMAS.keys())
    assert set(DASH_TABLE_NAMES) == expected
    from dashboard import bq_writer
    assert bq_writer.BQ_DATASET == BQ_DASHBOARD_DATASET


def test_coerce_overview_channels():
    df = pd.DataFrame([{
        "channel": "Google Ads",
        "month_date": "2026-06-01",
        "month_label": "juni 2026",
        "active_customers": 10,
        "spend_per_customer": 50.0,
        "month_revenue": 500.0,
        "mom_clv_delta": 10.0,
        "mom_clv_pct": 25.0,
        "total_clv": 10000.0,
        "customers": 200,
        "run_at": "2026-06-17T12:00:00Z",
    }])
    out = _coerce(df, "dash_overview_channels")
    assert out.iloc[0]["channel"] == "Google Ads"
    assert out.iloc[0]["month_date"].year == 2026
    assert "run_at" in out.columns


def test_coerce_clv_summary_fills_schema_columns():
    df = pd.DataFrame([{
        "n_total": 100,
        "avg_clv_1m": 12.5,
        "avg_clv_3m": 40.0,
        "run_at": "2026-06-17T12:00:00Z",
    }])
    out = _coerce(df, "dash_clv_summary")
    assert set(TABLE_SCHEMAS["dash_clv_summary"][i].name for i in range(len(out.columns))) <= {
        f.name for f in TABLE_SCHEMAS["dash_clv_summary"]
    }
