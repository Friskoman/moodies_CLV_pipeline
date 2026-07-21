"""Tests for GA4-vs-Triple-Whale channel completeness validation."""
import numpy as np
import pandas as pd
import pytest

from shared.channel_completeness import (
    aggregate_ga4_channels,
    aggregate_tw_channels,
    channel_completeness,
    fetch_tw_channel_breakdown,
    missing_channels,
    overall_coverage,
)
from shared.channel_schema import (
    Channel,
    ChannelMetrics,
    METRIC_COLUMNS,
    assert_frames_aligned,
    to_canonical_frame,
    validate_channel_frame,
)


def _ga4_raw():
    return pd.DataFrame(
        {
            "source": ["google", "facebook", "google", "newsletter"],
            "medium": ["cpc", "cpc", "organic", "email"],
            "sessions": [100, 40, 60, 10],
            "orders": [80, 50, 10, 0],
            "revenue": [800.0, 500.0, 100.0, 0.0],
        }
    )


def _tw_raw():
    # Triple Whale reference: google, meta, email have activity; no organic.
    return pd.DataFrame(
        {
            "tw_channel": ["google", "meta", "email"],
            "orders": [100, 50, 20],
            "revenue": [1000.0, 500.0, 200.0],
        }
    )


def test_aggregate_ga4_channels_typed_and_mapped():
    df = aggregate_ga4_channels(_ga4_raw())
    validate_channel_frame(df)
    # google cpc → Google Ads orders=80; google organic → Organic Search orders=10
    assert df.loc[Channel.GOOGLE_ADS.value, "orders"] == 80.0
    assert df.loc[Channel.META_ADS.value, "orders"] == 50.0
    assert df.loc[Channel.ORGANIC_SEARCH.value, "orders"] == 10.0
    assert df.loc[Channel.EMAIL.value, "sessions"] == 10.0


def test_aggregate_tw_channels_typed_no_sessions():
    df = aggregate_tw_channels(_tw_raw())
    validate_channel_frame(df)
    assert df.loc[Channel.GOOGLE_ADS.value, "orders"] == 100.0
    # TW carries no sessions → stays 0.0 but column exists (type-equality)
    assert df.loc[Channel.GOOGLE_ADS.value, "sessions"] == 0.0
    assert "sessions" in df.columns


def test_aggregate_empty_inputs_are_still_typed():
    ga4 = aggregate_ga4_channels(pd.DataFrame())
    tw = aggregate_tw_channels(pd.DataFrame())
    validate_channel_frame(ga4)
    validate_channel_frame(tw)
    assert_frames_aligned(ga4, tw)


def test_frames_from_both_sources_are_type_equal():
    ga4 = aggregate_ga4_channels(_ga4_raw())
    tw = aggregate_tw_channels(_tw_raw())
    # Identical columns, dtypes, channel keys — the core "make all data equal".
    assert_frames_aligned(ga4, tw)
    assert list(ga4.columns) == list(tw.columns) == METRIC_COLUMNS
    assert list(ga4.index) == list(tw.index)


def test_channel_completeness_metrics():
    ga4 = aggregate_ga4_channels(_ga4_raw())
    tw = aggregate_tw_channels(_tw_raw())
    rep = channel_completeness(ga4, tw, metric="orders")

    # Sorted by TW desc: google(100), meta(50), email(20), organic(0)
    assert list(rep["channel"])[:3] == [
        Channel.GOOGLE_ADS.value, Channel.META_ADS.value, Channel.EMAIL.value
    ]
    g = rep.set_index("channel")
    assert g.loc[Channel.GOOGLE_ADS.value, "abs_gap"] == -20.0
    assert g.loc[Channel.GOOGLE_ADS.value, "pct_gap"] == pytest.approx(-20.0)
    assert g.loc[Channel.GOOGLE_ADS.value, "coverage_pct"] == pytest.approx(80.0)
    assert g.loc[Channel.META_ADS.value, "abs_gap"] == 0.0
    # email: GA4 has 0, TW has 20 → coverage 0
    assert g.loc[Channel.EMAIL.value, "coverage_pct"] == pytest.approx(0.0)
    # organic: present in GA4 only → TW 0 → pct_gap / coverage NaN
    assert np.isnan(g.loc[Channel.ORGANIC_SEARCH.value, "pct_gap"])


def test_missing_channels_detection():
    ga4 = aggregate_ga4_channels(_ga4_raw())
    tw = aggregate_tw_channels(_tw_raw())
    miss = missing_channels(ga4, tw, metric="orders")
    assert miss["missing_in_ga4"] == [Channel.EMAIL.value]      # TW has email, GA4 doesn't
    assert miss["missing_in_tw"] == [Channel.ORGANIC_SEARCH.value]  # GA4 organic, TW none


def test_overall_coverage():
    ga4 = aggregate_ga4_channels(_ga4_raw())
    tw = aggregate_tw_channels(_tw_raw())
    # GA4 orders total = 80+50+10 = 140 ; TW total = 100+50+20 = 170
    assert overall_coverage(ga4, tw, "orders") == pytest.approx(140 / 170 * 100.0)


def test_overall_coverage_nan_when_tw_empty():
    ga4 = aggregate_ga4_channels(_ga4_raw())
    tw = to_canonical_frame([])  # all zeros
    assert np.isnan(overall_coverage(ga4, tw, "orders"))


def test_completeness_rejects_unknown_metric():
    ga4 = to_canonical_frame([ChannelMetrics(Channel.GOOGLE_ADS, orders=1)])
    tw = to_canonical_frame([ChannelMetrics(Channel.GOOGLE_ADS, orders=1)])
    with pytest.raises(ValueError, match="metric must be"):
        channel_completeness(ga4, tw, metric="clicks")


def test_resolve_tw_key_from_tripplewhale_json(tmp_path, monkeypatch):
    from shared.tw_summary_client import resolve_tw_api_key as _resolve_tw_key

    key_file = tmp_path / "tripplewhale.json"
    key_file.write_text('{"API_KEY": "test-key-from-file"}')
    monkeypatch.setattr("shared.tw_summary_client._TW_KEY_CANDIDATES", (key_file,))
    monkeypatch.delenv("TW_API_KEY", raising=False)
    assert _resolve_tw_key(None) == "test-key-from-file"


def test_fetch_tw_channel_breakdown_with_injected_summary():
    """fetch_summary_fn is injectable — parses TW summary metricIds."""
    fake = {
        "facebookPurchases": 50,
        "facebookConversionValue": 500.0,
        "googleConversionValue": 1000.0,
        "totalGoogleAdsClicks": 200.0,
    }
    raw = fetch_tw_channel_breakdown(fetch_summary_fn=lambda: fake)
    by = raw.set_index("tw_channel")
    assert by.loc["meta", "orders"] == 50
    assert by.loc["meta", "revenue"] == 500.0
    assert by.loc["google", "revenue"] == 1000.0
    assert by.loc["google", "sessions"] == 200.0
    assert pd.isna(by.loc["google", "orders"])

    tw = aggregate_tw_channels(raw)
    validate_channel_frame(tw)
    assert tw.loc[Channel.META_ADS.value, "orders"] == 50.0
    assert tw.loc[Channel.GOOGLE_ADS.value, "revenue"] == 1000.0


def test_parse_tw_metrics_list_values_current():
    from shared.tw_summary_client import parse_tw_metrics_list

    parsed = parse_tw_metrics_list([
        {"metricId": "totalSales", "values": {"current": 123.45}},
        {"metricName": "legacy", "value": 9.0},
    ])
    assert parsed["totalSales"] == pytest.approx(123.45)
    assert parsed["legacy"] == pytest.approx(9.0)
