"""Shared CLV ML training constants and helpers (RF + XGBoost notebooks)."""
from __future__ import annotations

import pandas as pd

HOLDOUT_TRAIN_END = pd.Timestamp("2024-09-30", tz="UTC")
HOLDOUT_TEST_START = pd.Timestamp("2024-10-01", tz="UTC")
RANDOM_STATE = 222

TIER_HIGH_MIN = 150.0
TIER_MEDIUM_MIN = 50.0


def assign_clv_tier(predicted_revenue_12m: float) -> str:
    if predicted_revenue_12m >= TIER_HIGH_MIN:
        return "high"
    if predicted_revenue_12m >= TIER_MEDIUM_MIN:
        return "medium"
    return "low"


def split_holdout(
    df: pd.DataFrame,
    *,
    date_col: str = "first_order_date",
    train_end: pd.Timestamp = HOLDOUT_TRAIN_END,
    test_start: pd.Timestamp = HOLDOUT_TEST_START,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based train/test split for CLV backtests."""
    dates = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    train = df.loc[dates <= train_end].copy()
    test = df.loc[dates >= test_start].copy()
    return train, test
