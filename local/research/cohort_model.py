"""Historical cohort CLV model — the statistical baseline for the CLV comparison.

Implements the PvA definition:  CLV = AOV x expected repeat purchases x margin,
computed *per acquisition cohort* from historical (pre-calibration) customers and
projected onto newly-acquired customers.

Why this design
---------------
The backtest test set in ``clv_feature_matrix.py`` is the population acquired AFTER
the calibration cut-off (``first_order_date > CALIBRATION_END``). Those customers
have no history before the holdout window, so a cohort model cannot use their own
past. Instead it learns, from customers acquired BEFORE the cut-off, how much
revenue a freshly-acquired customer generates in their first ``HOLDOUT_DAYS`` days,
grouped by acquisition channel. That historical "expected first-period value" is the
prediction for every new customer in the same channel. This is leak-free: only
pre-calibration orders feed the cohort statistics.

The comparison in ``clv_comparison.py`` works in REVENUE space (it back-converts the
BG/NBD CLV by dividing out the margin), so this model uses ``GROSS_MARGIN = 1.0`` to
stay in revenue terms. The margin term is documented for the paper but does not enter
the revenue comparison.

Run as a script to (re)write ``cohort_scores.parquet`` into the parquet cache:

    python local/research/cohort_model.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"

# Backtesting windows — MUST match clv_feature_matrix.py / clv_comparison.py
CALIBRATION_END = pd.Timestamp("2024-09-30", tz="UTC")
HOLDOUT_START = pd.Timestamp("2024-10-01", tz="UTC")
HOLDOUT_END = pd.Timestamp("2025-04-01", tz="UTC")  # exclusive
HOLDOUT_DAYS = (HOLDOUT_END - HOLDOUT_START).days  # 182

# Revenue comparison => margin held at 1.0. Documented for the paper; profit-CLV
# would multiply by the real gross margin (~0.40 used elsewhere for BG/NBD).
GROSS_MARGIN = 1.0

_EPOCH = pd.Timestamp(0, tz="UTC")


def _load_active_orders() -> pd.DataFrame:
    """Active (non-cancelled) orders with stripped customer_id and clamped revenue."""
    df = pd.read_parquet(CACHE_DIR / "orders.parquet")
    df["customer_id"] = df["customer_id"].astype(str).str.split("/").str[-1]
    df["order_cancelled_at"] = pd.to_datetime(
        df["order_cancelled_at"].fillna(pd.Timestamp(0)), utc=True
    )
    df = df[df["order_cancelled_at"] == _EPOCH].copy()
    df["order_created_at"] = pd.to_datetime(df["order_created_at"], utc=True)
    df["revenue"] = (df["total_price"] - df["total_refunded"].fillna(0)).clip(lower=0)
    return df[["customer_id", "order_created_at", "revenue"]]


def _load_customer_cohorts() -> pd.DataFrame:
    """Per-customer first_order_date and acquisition_channel (string) from RFM table."""
    rfm = pd.read_parquet(CACHE_DIR / "rfm_features.parquet")
    rfm["customer_id"] = rfm["customer_id"].astype(str).str.split("/").str[-1]
    rfm["first_order_date"] = pd.to_datetime(rfm["first_order_date"], utc=True)
    cohort = rfm[["customer_id", "first_order_date", "acquisition_channel"]].copy()
    cohort["acquisition_channel"] = (
        cohort["acquisition_channel"].fillna("Unknown/Direct").astype(str)
    )
    return cohort


def fit_cohort_table(
    orders: pd.DataFrame, cohorts: pd.DataFrame
) -> pd.DataFrame:
    """Learn AOV, expected repeats and expected first-period revenue per channel.

    Uses ONLY customers acquired on/before CALIBRATION_END and only their orders
    inside the first ``HOLDOUT_DAYS`` days after acquisition — leak-free.
    Returns a frame indexed by acquisition_channel with columns
    ``aov``, ``expected_repeats``, ``expected_revenue``.
    """
    ref = cohorts[cohorts["first_order_date"] <= CALIBRATION_END].copy()
    merged = orders.merge(ref, on="customer_id", how="inner")

    # Keep orders within the first HOLDOUT_DAYS days of the customer's lifetime
    window_end = merged["first_order_date"] + pd.Timedelta(days=HOLDOUT_DAYS)
    in_window = (merged["order_created_at"] >= merged["first_order_date"]) & (
        merged["order_created_at"] < window_end
    )
    win = merged[in_window]

    # Per-customer first-period revenue and order count
    per_cust = win.groupby(["customer_id", "acquisition_channel"]).agg(
        revenue=("revenue", "sum"), orders=("revenue", "size")
    ).reset_index()

    # Customers with zero in-window orders still count (denominator) — reindex to all ref
    per_cust = ref[["customer_id", "acquisition_channel"]].merge(
        per_cust.drop(columns="acquisition_channel"), on="customer_id", how="left"
    )
    per_cust[["revenue", "orders"]] = per_cust[["revenue", "orders"]].fillna(0.0)

    grp = per_cust.groupby("acquisition_channel")
    table = pd.DataFrame({
        "n_customers": grp.size(),
        "total_revenue": grp["revenue"].sum(),
        "total_orders": grp["orders"].sum(),
        "expected_repeats": grp["orders"].mean(),
        "expected_revenue": grp["revenue"].mean(),
    })
    # AOV = total revenue / total orders (guard divide-by-zero)
    table["aov"] = table["total_revenue"] / table["total_orders"].replace(0, pd.NA)
    table["aov"] = table["aov"].fillna(0.0)
    # CLV identity (revenue space): aov * expected_repeats == expected_revenue
    table["expected_revenue"] = table["expected_revenue"] * GROSS_MARGIN
    return table[["n_customers", "aov", "expected_repeats", "expected_revenue"]]


def predict(
    cohort_table: pd.DataFrame, cohorts: pd.DataFrame
) -> pd.Series:
    """Map each customer to their cohort's expected first-period revenue.

    Customers in channels unseen during fitting fall back to the global mean.
    Returns a Series indexed by customer_id named ``pred_cohort``.
    """
    global_mean = float(
        (cohort_table["expected_revenue"] * cohort_table["n_customers"]).sum()
        / cohort_table["n_customers"].sum()
    )
    channel_pred = cohort_table["expected_revenue"].to_dict()
    pred = (
        cohorts.set_index("customer_id")["acquisition_channel"]
        .map(channel_pred)
        .fillna(global_mean)
        .rename("pred_cohort")
    )
    return pred


def main() -> None:
    orders = _load_active_orders()
    cohorts = _load_customer_cohorts()
    table = fit_cohort_table(orders, cohorts)

    print("=== Historical cohort table (pre-calibration reference customers) ===")
    print(f"Holdout/first-period window: {HOLDOUT_DAYS} days  |  margin={GROSS_MARGIN}")
    with pd.option_context("display.float_format", lambda v: f"{v:,.2f}"):
        print(table.to_string())

    pred = predict(table, cohorts)
    out = pred.to_frame()
    out_path = CACHE_DIR / "cohort_scores.parquet"
    out.to_parquet(out_path)
    print(f"\nSaved {out_path.name} — {len(out):,} customers")
    print(f"  pred_cohort range: €{pred.min():.2f} – €{pred.max():.2f}  "
          f"(mean €{pred.mean():.2f})")


if __name__ == "__main__":
    main()
