"""Safe numeric formatting for dashboard UI (NaN / None tolerant)."""
from __future__ import annotations

import pandas as pd


def is_missing(val) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def as_int(val, default: int = 0) -> int:
    if is_missing(val):
        return default
    try:
        return int(val)
    except (ValueError, TypeError, OverflowError):
        return default


def as_float(val, default: float = 0.0) -> float:
    if is_missing(val):
        return default
    try:
        return float(val)
    except (ValueError, TypeError, OverflowError):
        return default
