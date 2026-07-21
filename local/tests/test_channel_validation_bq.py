"""Tests for channel_validation_bq schema and coercion."""
import pandas as pd

from shared.channel_validation_bq import _coerce, _schema


def test_schema_has_spec_columns():
    names = [f.name for f in _schema()]
    assert "channel" in names
    assert "run_at" in names
    assert "missing_in_ga4" in names


def test_coerce_dtypes():
    df = pd.DataFrame({
        "channel": ["Google Ads"],
        "metric": ["revenue"],
        "ga4_value": [1.0],
        "tw_value": [2.0],
        "abs_gap": [-1.0],
        "pct_gap": [-50.0],
        "coverage_pct": [50.0],
        "missing_in_ga4": [False],
        "missing_in_tw": [False],
        "window_days": [30],
        "run_at": [pd.Timestamp("2026-06-10", tz="UTC")],
    })
    out = _coerce(df)
    assert str(out["ga4_value"].dtype) == "float64"
    assert out["missing_in_ga4"].dtype == bool
