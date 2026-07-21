"""Tests for research channel validation orchestration (warnings + enrich)."""
import pandas as pd
import pytest

from shared.channel_completeness import enrich_comparison, evaluate_warnings


def test_enrich_comparison_adds_flags_and_metadata():
    comp = pd.DataFrame({
        "channel": ["Google Ads", "Email"],
        "ga4": [1000.0, 0.0],
        "tw": [1200.0, 500.0],
        "abs_gap": [-200.0, -500.0],
        "pct_gap": [-16.67, -100.0],
        "coverage_pct": [83.33, 0.0],
    })
    out = enrich_comparison(
        comp, metric="revenue", window_days=30,
        run_at=pd.Timestamp("2026-06-10", tz="UTC"),
    )
    assert list(out.columns) == [
        "channel", "metric", "ga4_value", "tw_value", "abs_gap", "pct_gap",
        "coverage_pct", "missing_in_ga4", "missing_in_tw", "window_days", "run_at",
    ]
    assert not out.loc[0, "missing_in_ga4"]
    assert out.loc[1, "missing_in_ga4"]
    assert not out.loc[1, "missing_in_tw"]


def test_evaluate_warnings_low_coverage():
    comp = pd.DataFrame({
        "channel": ["Google Ads"],
        "ga4_value": [100.0],
        "tw_value": [1000.0],
        "missing_in_ga4": [False],
    })
    msgs = evaluate_warnings(comp, coverage_pct=50.0)
    assert any("coverage" in m.lower() for m in msgs)


def test_evaluate_warnings_missing_high_revenue_channel():
    comp = pd.DataFrame({
        "channel": ["Email"],
        "ga4_value": [0.0],
        "tw_value": [800.0],
        "missing_in_ga4": [True],
    })
    msgs = evaluate_warnings(comp, coverage_pct=90.0)
    assert any("Email" in m for m in msgs)
