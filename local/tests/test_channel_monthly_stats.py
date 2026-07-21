"""Tests for dashboard.channel_monthly_stats."""
from __future__ import annotations

import pandas as pd
import pytest

from dashboard.order_channel_revenue import UNTRACKED_CHANNEL


@pytest.fixture
def monthly_cache(tmp_path):
    pd.DataFrame({
        "order_id": ["1", "2", "3", "4"],
        "customer_id": ["c1", "c1", "c2", "c3"],
        "channel": ["Google Ads", "Google Ads", "Google Ads", UNTRACKED_CHANNEL],
        "order_created_at": pd.to_datetime(
            ["2026-05-01", "2026-05-15", "2026-06-01", "2026-06-10"], utc=True
        ),
        "revenue": [100.0, 50.0, 80.0, 20.0],
        "source": ["google", "google", "google", None],
        "medium": ["cpc", "cpc", "cpc", None],
        "ga4_matched": [True, True, True, False],
    }).to_parquet(tmp_path / "order_channel_revenue.parquet", index=False)
    return tmp_path


def test_monthly_channel_revenue(monthly_cache):
    from dashboard.channel_monthly_stats import monthly_channel_revenue

    out = monthly_channel_revenue("Google Ads", monthly_cache)
    assert len(out) == 2
    may = out[out["year_month"].astype(str) == "2026-05"].iloc[0]
    assert may["revenue"] == pytest.approx(150.0)
    assert may["tracked_pct"] == pytest.approx(100.0)


def test_channel_period_snapshot_custom_range(monthly_cache):
    from dashboard.channel_monthly_stats import channel_period_snapshot

    snap = channel_period_snapshot(
        "Google Ads",
        pd.Period("2026-05", freq="M"),
        pd.Period("2026-06", freq="M"),
        monthly_cache,
    )
    assert snap["revenue"] == pytest.approx(230.0)
    assert snap["month_count"] == 2


def test_channel_single_month_snapshot_previous(monthly_cache):
    from dashboard.channel_monthly_stats import channel_single_month_snapshot

    snap = channel_single_month_snapshot("Google Ads", 1, monthly_cache)
    assert snap["revenue"] == pytest.approx(150.0)
    assert snap["month_count"] == 1
    assert snap["period_start"] == snap["period_end"]


def test_channel_rolling_snapshot_current_month_only(monthly_cache):
    from dashboard.channel_monthly_stats import channel_rolling_snapshot

    snap = channel_rolling_snapshot("Google Ads", 0, monthly_cache)
    assert snap["revenue"] == pytest.approx(80.0)
    assert snap["month_count"] == 1
    assert snap["months_back"] == 0


def test_channel_rolling_snapshot_cumulative(monthly_cache):
    from dashboard.channel_monthly_stats import channel_rolling_snapshot

    snap = channel_rolling_snapshot("Google Ads", 1, monthly_cache)
    assert snap["revenue"] == pytest.approx(230.0)  # 150 + 80
    assert snap["month_count"] == 2
    assert snap["months_back"] == 1


def test_monthly_tracking_table(monthly_cache):
    from dashboard.channel_monthly_stats import monthly_tracking_table

    tbl = monthly_tracking_table(monthly_cache, n_months=6)
    assert len(tbl) == 2
    assert "untracked_pct" in tbl.columns


def test_store_tracking_snapshot_single_month(monthly_cache):
    from dashboard.channel_monthly_stats import store_tracking_snapshot

    snap = store_tracking_snapshot(
        pd.Period("2026-06", freq="M"),
        pd.Period("2026-06", freq="M"),
        monthly_cache,
    )
    assert snap["orders_total"] == 2
    assert snap["orders_tracked"] == 1
    assert snap["orders_untracked"] == 1
    assert snap["tracked_pct"] == pytest.approx(50.0)
    assert snap["untracked_revenue"] == pytest.approx(20.0)


def test_store_tracking_snapshot_range(monthly_cache):
    from dashboard.channel_monthly_stats import store_tracking_snapshot

    snap = store_tracking_snapshot(
        pd.Period("2026-05", freq="M"),
        pd.Period("2026-06", freq="M"),
        monthly_cache,
    )
    assert snap["orders_total"] == 4
    assert snap["orders_tracked"] == 3
    assert snap["tracked_pct"] == pytest.approx(75.0)
