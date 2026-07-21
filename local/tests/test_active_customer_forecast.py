"""Tests for active-customer growth forecast."""
from __future__ import annotations

import pandas as pd
import pytest

from dashboard.active_customer_forecast import forecast_active_customer_growth


def test_forecast_uses_median_mom_delta(monkeypatch, tmp_path):
    """Median MoM delta projects linearly over 1m and 3m horizons."""
    month_ends = pd.date_range("2025-01-31", periods=4, freq="ME")
    series = pd.Series([100, 110, 105, 120], index=month_ends, dtype=int)

    monkeypatch.setattr(
        "dashboard.active_customer_forecast.monthly_active_series",
        lambda *a, **k: series,
    )

    out = forecast_active_customer_growth(120, cache_dir=tmp_path)
    assert out is not None
    assert out["source"] == "mom_median"
    # deltas: +10, -5, +15 -> median +10
    assert out["mom_delta"] == 10.0
    assert out["month_1"]["forecast_n"] == 130
    assert out["month_1"]["delta"] == 10
    assert out["month_3"]["forecast_n"] == 150
    assert out["month_3"]["delta"] == 30


def test_forecast_returns_none_without_history(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "dashboard.active_customer_forecast.monthly_active_series",
        lambda *a, **k: pd.Series(dtype=int),
    )
    assert forecast_active_customer_growth(50, cache_dir=tmp_path) is None
