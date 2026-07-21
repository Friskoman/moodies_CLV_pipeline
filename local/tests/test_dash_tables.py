"""Tests for dashboard.dash_tables."""
from __future__ import annotations

import pandas as pd
import pytest

from dashboard.dash_tables import (
    build_channel_segment_alltime,
    build_channel_segment_monthly,
    build_clv_summary,
    build_ga4_tracking_monthly,
    build_order_channel_monthly,
    build_overview_channels,
)


@pytest.fixture
def ocr_cache(tmp_path):
    pd.DataFrame([
        {
            "order_id": "1", "customer_id": "c1", "channel": "Google Ads",
            "order_created_at": pd.Timestamp("2026-06-15", tz="UTC"),
            "revenue": 100.0, "source": "google", "medium": "cpc", "ga4_matched": True,
        },
        {
            "order_id": "2", "customer_id": "c2", "channel": "Niet getrackt",
            "order_created_at": pd.Timestamp("2026-06-20", tz="UTC"),
            "revenue": 50.0, "source": None, "medium": None, "ga4_matched": False,
        },
        {
            "order_id": "3", "customer_id": "c1", "channel": "Google Ads",
            "order_created_at": pd.Timestamp("2026-05-10", tz="UTC"),
            "revenue": 80.0, "source": "google", "medium": "cpc", "ga4_matched": True,
        },
    ]).to_parquet(tmp_path / "order_channel_revenue.parquet", index=False)
    return tmp_path


@pytest.fixture
def dash_df():
    return pd.DataFrame([
        {
            "channel": "Google Ads", "segment": "VIP-klanten",
            "month_date": pd.Timestamp("2026-06-01"), "month_label": "juni 2026",
            "horizon_index": -2, "is_forecast": False,
            "avg_clv_actual": 50.0, "avg_clv_forecast": None,
            "avg_clv_low": None, "avg_clv_high": None,
            "n_month": 10, "segment_customer_count": 100,
            "segment_total_clv": 5000.0, "channel_customer_count": 200,
            "channel_total_clv": 10000.0,
        },
        {
            "channel": "Google Ads", "segment": "VIP-klanten",
            "month_date": pd.Timestamp("2026-05-01"), "month_label": "mei 2026",
            "horizon_index": -1, "is_forecast": False,
            "avg_clv_actual": 40.0, "avg_clv_forecast": None,
            "avg_clv_low": None, "avg_clv_high": None,
            "n_month": 8, "segment_customer_count": 100,
            "segment_total_clv": 5000.0, "channel_customer_count": 200,
            "channel_total_clv": 10000.0,
        },
    ])


def test_build_order_channel_monthly(ocr_cache):
    out = build_order_channel_monthly(ocr_cache)
    assert len(out) == 3  # Google Ads May/Jun + Niet getrackt Jun
    jun = out[out["month_date"] == pd.Timestamp("2026-06-01").date()].iloc[0]
    assert jun["channel"] == "Google Ads"
    assert jun["revenue"] == pytest.approx(100.0)
    assert jun["order_count"] == 1


def test_build_ga4_tracking_monthly(ocr_cache):
    out = build_ga4_tracking_monthly(ocr_cache, n_months=6)
    assert len(out) == 2
    jun = out[out["month_date"] == pd.Timestamp("2026-06-01").date()].iloc[0]
    assert jun["order_count"] == 2
    assert jun["orders_tracked"] == 1
    assert jun["tracked_pct"] == pytest.approx(50.0)
    assert jun["untracked_revenue"] == pytest.approx(50.0)
    assert bool(jun["is_latest"])
    may = out[out["month_date"] == pd.Timestamp("2026-05-01").date()].iloc[0]
    assert not bool(may["is_latest"])


def test_build_overview_channels(dash_df):
    out = build_overview_channels(dash_df)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["channel"] == "Google Ads"
    assert row["active_customers"] == 10
    assert row["spend_per_customer"] == pytest.approx(50.0)
    assert row["mom_clv_pct"] == pytest.approx(25.0)


def test_build_clv_summary_missing(tmp_path, dash_df):
    assert build_clv_summary(tmp_path, dash_df=dash_df) is None


def test_build_clv_summary_with_scores(tmp_path, dash_df):
    pd.DataFrame({
        "customer_id": ["1", "2"],
        "clv_1m": [10.0, 20.0],
        "clv_12m": [100.0, 200.0],
        "p_alive": [0.9, 0.8],
    }).to_parquet(tmp_path / "clv_scores.parquet", index=False)
    out = build_clv_summary(tmp_path, dash_df=dash_df)
    assert out is not None
    assert out.iloc[0]["n_total"] == 2
    assert out.iloc[0]["avg_clv_1m"] == pytest.approx(15.0)
    assert out.iloc[0]["avg_clv_3m"] == pytest.approx(45.0)


def test_build_channel_segment_alltime_empty(tmp_path):
    out = build_channel_segment_alltime(tmp_path)
    assert out.empty


def test_build_channel_segment_monthly_empty(tmp_path):
    out = build_channel_segment_monthly(tmp_path)
    assert out.empty


def test_build_channel_segment_monthly(monkeypatch, ocr_cache):
    fake_trends = pd.DataFrame([
        {
            "channel": "Google Ads",
            "segment": "VIP-klanten",
            "month_date": pd.Timestamp("2026-06-30", tz="UTC"),
            "horizon_index": 0,
            "is_forecast": False,
            "avg_clv": 50.0,
            "avg_clv_actual": 50.0,
            "avg_clv_forecast": None,
            "avg_clv_low": None,
            "avg_clv_high": None,
            "n_month": 10,
        },
    ])
    fake_seg = pd.DataFrame([{
        "segment": "VIP-klanten",
        "customers": 2,
        "total_revenue": 180.0,
        "pct_of_channel": 100.0,
        "avg_revenue_per_customer": 90.0,
    }])

    monkeypatch.setattr(
        "dashboard.dash_tables.list_channels_by_revenue",
        lambda _cache: ["Google Ads"],
    )
    monkeypatch.setattr(
        "dashboard.dash_tables.monthly_segment_trends",
        lambda _ch, _cache: fake_trends,
    )
    monkeypatch.setattr(
        "dashboard.dash_tables.segment_summary",
        lambda _ch, _cache: fake_seg,
    )
    monkeypatch.setattr(
        "dashboard.dash_tables.has_order_channel_data",
        lambda _cache: True,
    )
    monkeypatch.setattr(
        "dashboard.dash_tables.order_channel_summary",
        lambda _cache: pd.DataFrame([{
            "channel": "Google Ads",
            "lifetime_revenue": 500.0,
        }]),
    )

    out = build_channel_segment_monthly(ocr_cache)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["segment_total_clv"] == pytest.approx(180.0)
    assert row["channel_total_clv"] == pytest.approx(500.0)
    assert row["month_label"] == "juni 2026"


def test_build_channel_segment_alltime(monkeypatch, ocr_cache):
    fake_seg = pd.DataFrame([{
        "segment": "VIP-klanten",
        "customers": 2,
        "total_revenue": 180.0,
        "pct_of_channel": 100.0,
        "avg_revenue_per_customer": 90.0,
    }])

    monkeypatch.setattr(
        "dashboard.dash_tables.list_channels_by_revenue",
        lambda _cache: ["Google Ads"],
    )
    monkeypatch.setattr(
        "dashboard.dash_tables.segment_summary",
        lambda _ch, _cache: fake_seg,
    )
    monkeypatch.setattr(
        "dashboard.dash_tables.has_order_channel_data",
        lambda _cache: True,
    )

    out = build_channel_segment_alltime(ocr_cache)
    assert len(out) == 1
    assert out.iloc[0]["segment"] == "VIP-klanten"
    assert out.iloc[0]["segment_uitleg"] == "Topbesteders, kopen het vaakst/meest"
    assert "VIP-klanten" in out.iloc[0]["segment_label"]
    assert out.iloc[0]["total_revenue"] == pytest.approx(180.0)
