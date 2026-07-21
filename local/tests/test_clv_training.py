"""Tests for shared CLV training helpers."""
import pandas as pd

from research.clv_training import assign_clv_tier, split_holdout


def test_assign_clv_tier():
    assert assign_clv_tier(200) == "high"
    assert assign_clv_tier(75) == "medium"
    assert assign_clv_tier(10) == "low"


def test_split_holdout():
    df = pd.DataFrame({
        "first_order_date": [
            "2024-01-01",
            "2024-08-01",
            "2024-11-01",
        ],
        "x": [1, 2, 3],
    })
    train, test = split_holdout(df)
    assert len(train) == 2
    assert len(test) == 1
