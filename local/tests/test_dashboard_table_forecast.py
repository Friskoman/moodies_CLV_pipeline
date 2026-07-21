"""Tests for CLV trend forecast extrapolation in dashboard_table."""
from __future__ import annotations

from dashboard.dashboard_table import forecast_clv_by_month


def test_forecast_clv_steps_by_mom_delta():
    vals = forecast_clv_by_month(100.0, [80, 90, 100], [10, 10, 10], 3)
    assert vals == [110.0, 120.0, 130.0]


def test_forecast_clv_flat_with_one_active_month():
    vals = forecast_clv_by_month(100.0, [0, 0, 100], [0, 0, 5], 3)
    assert vals == [100.0, 100.0, 100.0]


def test_forecast_clv_clamps_at_zero():
    vals = forecast_clv_by_month(5.0, [20, 10, 5], [5, 5, 5], 2)
    assert vals == [0.0, 0.0]
