"""backtest_three_month_fraction.py — validate THREE_MONTH_FRACTION (NF-06).

Standalone plain-Python script (no Marimo decorators). Backtests the scalar
that converts the 12-month ML ensemble CLV to a 3-month estimate against the
Q4 2024 holdout window, and prints the MAE-winning fraction.

Run:
    python local/research/backtest_three_month_fraction.py

Per D-07/D-08:
- Actuals come ONLY from the Q4 2024 holdout window (2024-10-01 .. 2024-12-31),
  never the full orders history.
- Cancelled orders are excluded via the epoch sentinel (pd.Timestamp(0, tz="UTC")).
- Metric is total MAE = sum of per-customer absolute error.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants (D-07, D-08)
# ---------------------------------------------------------------------------
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"
HOLDOUT_START = "2024-10-01"
HOLDOUT_END = "2024-12-31"
FRACTIONS_TO_TEST = [0.30, 0.35, 0.40]


def run_backtest() -> float:
    """Backtest THREE_MONTH_FRACTION candidates against Q4 2024 actuals.

    Returns
    -------
    float
        The fraction with the lowest total MAE.
    """
    # ------------------------------------------------------------------
    # Step 1 — Holdout actuals from orders.parquet
    # ------------------------------------------------------------------
    orders = pd.read_parquet(CACHE_DIR / "orders.parquet")

    created = pd.to_datetime(orders["order_created_at"], utc=True)
    cancelled = pd.to_datetime(
        orders["order_cancelled_at"].fillna(pd.Timestamp(0)), utc=True
    )
    epoch = pd.Timestamp(0, tz="UTC")

    holdout_start = pd.Timestamp(HOLDOUT_START, tz="UTC")
    holdout_end = pd.Timestamp(HOLDOUT_END, tz="UTC")

    mask = (
        (created >= holdout_start)
        & (created <= holdout_end)
        & (cancelled == epoch)
    )
    holdout = orders.loc[mask].copy()

    # ML parquets are keyed by bare numeric customer_id; orders carries the
    # Shopify GID form (gid://shopify/Customer/NNN). Strip the prefix so the
    # inner join aligns. Use .str.split('/').str[-1] per project convention — NOT
    # .lstrip() which silently eats leading digits.
    holdout["customer_id"] = (
        holdout["customer_id"].astype(str).str.split("/").str[-1]
    )

    actual_3m = (
        holdout.groupby("customer_id")["total_price"]
        .sum()
        .clip(lower=0)
        .rename("actual_3m_revenue")
    )

    # ------------------------------------------------------------------
    # Step 2 — ML 12m predictions → ensemble
    # ------------------------------------------------------------------
    rf = pd.read_parquet(CACHE_DIR / "ml_clv_rf.parquet")["predicted_revenue_12m"]
    xgb = pd.read_parquet(CACHE_DIR / "ml_clv_xgboost.parquet")["predicted_revenue_12m"]
    if rf.index.name is None:
        rf.index.name = "customer_id"
    if xgb.index.name is None:
        xgb.index.name = "customer_id"

    # The ML parquets carry a handful of duplicate customer_id rows (data
    # artifact). Label-aligned arithmetic on duplicate labels explodes the
    # join, so drop duplicates (keep first) before combining.
    rf = rf[~rf.index.duplicated(keep="first")]
    xgb = xgb[~xgb.index.duplicated(keep="first")]

    ensemble = ((rf + xgb) / 2).rename("ensemble_12m")

    # ------------------------------------------------------------------
    # Step 3 — Align on customer_id (keep only customers with ML predictions)
    # ------------------------------------------------------------------
    combined = pd.concat([ensemble, actual_3m], axis=1)
    combined = combined.dropna(subset=["ensemble_12m"])
    combined["actual_3m_revenue"] = combined["actual_3m_revenue"].fillna(0)
    print(
        f"Backtest coverage: {len(combined):,} customers "
        f"({len(combined) / len(ensemble) * 100:.1f}% of ensemble)"
    )

    # ------------------------------------------------------------------
    # Step 4 — MAE table (D-08: sum of per-customer absolute error)
    # ------------------------------------------------------------------
    print(f"{'Fraction':<10} {'Total MAE':>14}")
    print("-" * 26)
    results: dict[float, float] = {}
    for frac in FRACTIONS_TO_TEST:
        predicted_3m = combined["ensemble_12m"] * frac
        total_mae = np.abs(predicted_3m - combined["actual_3m_revenue"]).sum()
        results[frac] = total_mae
        print(f"  {frac:<8.2f}  EUR{total_mae:>12,.2f}")

    # ------------------------------------------------------------------
    # Step 5 — Winner
    # ------------------------------------------------------------------
    winner = min(results, key=results.get)
    print(f"\nWinner: THREE_MONTH_FRACTION = {winner}")
    print(f"Update channel_aggregator.py line: THREE_MONTH_FRACTION = {winner}")
    return winner


if __name__ == "__main__":
    run_backtest()
    raise SystemExit(0)
