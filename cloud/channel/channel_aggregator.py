"""channel_aggregator.py — joins parquets; groups by (channel, tier).

Produces the per-channel CLV DataFrame at three horizons: 2-week, 1-month,
and 3-month. BG/NBD scores supply clv_2w and clv_1m; the ML ensemble
(Random Forest + XGBoost) supplies clv_3m via THREE_MONTH_FRACTION.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np  # noqa: F401 — kept for consistency with segmentation module pattern
import pandas as pd

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
DATA_SOURCE: str = "parquet"

from shared.paths import CACHE_DIR

# THREE_MONTH_FRACTION converts ensemble 12-month CLV to a 3-month estimate.
# validated by backtest_three_month_fraction.py — Q4 2024 holdout MAE winner
# (0.30 beat 0.35/0.40: total MAE EUR191,360 vs 196,933 / 202,597; 100% coverage).
THREE_MONTH_FRACTION: float = 0.30

REQUIRED_PARQUETS: list[str] = [
    "clv_scores.parquet",
    "ml_feature_matrix.parquet",
    "ml_clv_rf.parquet",
    "ml_clv_xgboost.parquet",
]


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def build_channel_forecast(
    df_spine: pd.DataFrame,
    df_clv: pd.DataFrame,
    df_rf: pd.DataFrame,
    df_xgb: pd.DataFrame,
    three_month_fraction: float = THREE_MONTH_FRACTION,
) -> pd.DataFrame:
    """Join four parquets and produce one row per (acquisition_channel, rf_tier).

    Parameters
    ----------
    df_spine:
        Customer-level feature matrix (ml_feature_matrix.parquet schema).
        Index name must be "customer_id"; index values are bare numeric strings.
    df_clv:
        BG/NBD CLV scores (clv_scores.parquet schema).
        Index may contain Shopify GID strings — they are stripped here.
        Must contain columns: clv_2w, clv_1m.
    df_rf:
        Random Forest CLV predictions (ml_clv_rf.parquet schema).
        Must contain: predicted_revenue_12m, predicted_clv_tier, is_test.
    df_xgb:
        XGBoost CLV predictions (ml_clv_xgboost.parquet schema).
        Must contain: predicted_revenue_12m.
    three_month_fraction:
        Scalar applied to the 12m ensemble average to derive clv_3m.
        Defaults to THREE_MONTH_FRACTION (0.30).

    Returns
    -------
    pd.DataFrame with columns:
        acquisition_channel, rf_tier, clv_2w, clv_1m, clv_3m,
        customer_count, bgnbd_scored_count, bgnbd_imputed_count
    One row per (acquisition_channel, rf_tier) combination.
    """
    # ------------------------------------------------------------------
    # 1. Validate required column
    # ------------------------------------------------------------------
    if "clv_2w" not in df_clv.columns:
        raise KeyError(
            "clv_2w column not found in clv_scores.parquet. "
            "Run: marimo run local/research/clv_probabilistic.py"
        )

    # ------------------------------------------------------------------
    # 2. Strip GID prefix from df_clv index
    #    Per project convention: use .str.split('/').str[-1] — NOT .lstrip() which
    #    silently eats leading digits.
    # ------------------------------------------------------------------
    df_clv = df_clv.copy()
    df_clv.index = df_clv.index.str.split("/").str[-1]
    df_clv.index.name = "customer_id"

    # ------------------------------------------------------------------
    # 3. Left join chain — reset_index() on every DataFrame before merging
    # ------------------------------------------------------------------
    df = df_spine.reset_index()

    # Join BG/NBD columns
    clv_cols = df_clv[["clv_2w", "clv_1m"]].reset_index()
    df = df.merge(clv_cols, on="customer_id", how="left")

    # Join RF columns (rename to avoid ambiguity)
    _rf_select = ["predicted_revenue_12m", "predicted_clv_tier"]
    if "is_test" in df_rf.columns:
        _rf_select.append("is_test")
    rf_cols = (
        df_rf[_rf_select]
        .reset_index()
        .rename(
            columns={
                "predicted_revenue_12m": "rf_rev_12m",
                "predicted_clv_tier": "rf_tier",
            }
        )
    )
    df = df.merge(rf_cols, on="customer_id", how="left")

    # Join XGBoost column (rename to avoid ambiguity)
    xgb_cols = (
        df_xgb[["predicted_revenue_12m"]]
        .reset_index()
        .rename(columns={"predicted_revenue_12m": "xgb_rev_12m"})
    )
    df = df.merge(xgb_cols, on="customer_id", how="left")

    # ------------------------------------------------------------------
    # 4. Ensemble CLV + 3-month horizon
    # ------------------------------------------------------------------
    df["ensemble_clv_12m"] = (
        df["rf_rev_12m"].fillna(0) + df["xgb_rev_12m"].fillna(0)
    ) / 2
    df["clv_3m"] = df["ensemble_clv_12m"] * three_month_fraction

    # ------------------------------------------------------------------
    # 5. Channel-median imputation for BG/NBD columns (D-03/D-05)
    #    Channels where ALL rows are NaN stay NaN (zero-scored suppression).
    # ------------------------------------------------------------------
    for col in ("clv_2w", "clv_1m"):
        channel_median = df.groupby("acquisition_channel", observed=True)[col].transform("median")
        df[col] = df[col].fillna(channel_median)

    # ------------------------------------------------------------------
    # 6. Track BG/NBD missing flag before groupby
    # ------------------------------------------------------------------
    df["_bgnbd_missing"] = df["clv_2w"].isna()

    # ------------------------------------------------------------------
    # 7. Groupby (acquisition_channel, rf_tier)
    # ------------------------------------------------------------------
    result = (
        df.groupby(["acquisition_channel", "rf_tier"], observed=True)
        .agg(
            clv_2w=("clv_2w", "sum"),
            clv_1m=("clv_1m", "sum"),
            clv_3m=("clv_3m", "sum"),
            customer_count=("customer_id", "count"),
            bgnbd_scored_count=("_bgnbd_missing", lambda x: (~x).sum()),
            bgnbd_imputed_count=("_bgnbd_missing", "sum"),
        )
        .reset_index()
    )

    # ------------------------------------------------------------------
    # 8. Clamp negative values
    # ------------------------------------------------------------------
    for col in ("clv_2w", "clv_1m", "clv_3m"):
        result[col] = result[col].clip(lower=0)

    # ------------------------------------------------------------------
    # 9. Summary print
    # ------------------------------------------------------------------
    print(
        f"Channel forecast — {len(df):,} customers across "
        f"{result['acquisition_channel'].nunique()} channels"
    )

    return result
