"""Tests for shared TW summary adapter."""
from shared.tw_summary_client import extract_ltv, parse_tw_metrics_list


def test_parse_tw_metrics_list_metric_id():
    parsed = parse_tw_metrics_list([
        {"metricId": "googleConversionValue", "values": {"current": 100.0}},
    ])
    assert parsed["googleConversionValue"] == 100.0


def test_extract_ltv():
    assert extract_ltv({"ltv": 42.0}) == 42.0
    assert extract_ltv({"revenue": 99.0}) is None
