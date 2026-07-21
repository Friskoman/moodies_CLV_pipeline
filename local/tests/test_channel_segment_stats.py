"""Tests for full-channel segment statistics."""
from __future__ import annotations

import pandas as pd
import pytest

from dashboard.channel_segment_stats import (
    UNCLASSIFIED,
    channel_totals,
    clear_segment_cache,
    monthly_segment_trends,
    segment_summary,
)


@pytest.fixture
def channel_stats_cache(tmp_path):
    clear_segment_cache()
    ts = pd.to_datetime(
        ["2026-04-15", "2026-05-10", "2026-05-20", "2026-06-01"],
        utc=True,
    )
    orders = pd.DataFrame(
        {
            "order_id": ["1", "2", "3", "4"],
            "customer_id": ["c1", "c1", "c2", "c3"],
            "channel": ["Google Ads", "Google Ads", "Google Ads", "Google Ads"],
            "order_created_at": ts,
            "revenue": [100.0, 50.0, 200.0, 75.0],
            "source": [None, None, None, None],
            "medium": [None, None, None, None],
        }
    )
    orders.to_parquet(tmp_path / "order_channel_revenue.parquet")
    segments = pd.DataFrame(
        {
            "customer_id": ["c1", "c2"],
            "cluster_id": [0, 1],
            "segment": ["VIP-klanten", "Instappers"],
        }
    )

    import dashboard.channel_segment_stats as css

    css._segments_cache[str(tmp_path.resolve())] = segments
    yield tmp_path
    clear_segment_cache()


def test_segment_revenue_sums_to_channel_total(channel_stats_cache):
    totals = channel_totals("Google Ads", cache_dir=channel_stats_cache)
    summary = segment_summary("Google Ads", cache_dir=channel_stats_cache)
    assert totals["total_revenue"] == pytest.approx(425.0)
    assert totals["customer_count"] == 3
    assert abs(summary["total_revenue"].sum() - totals["total_revenue"]) < 0.01
    assert summary["pct_of_channel"].sum() == pytest.approx(100.0, abs=0.1)


def test_unclassified_bucket(channel_stats_cache):
    summary = segment_summary("Google Ads", cache_dir=channel_stats_cache)
    uncl = summary[summary["segment"] == UNCLASSIFIED]
    assert len(uncl) == 1
    assert uncl.iloc[0]["total_revenue"] == pytest.approx(75.0)


def test_monthly_trends_has_history_rows(channel_stats_cache):
    trends = monthly_segment_trends("Google Ads", cache_dir=channel_stats_cache)
    hist = trends[~trends["is_forecast"]]
    assert not hist.empty
    for col in ("segment", "month_date", "n_month", "avg_clv", "is_forecast"):
        assert col in trends.columns
    assert hist["avg_clv_actual"].notna().any()
