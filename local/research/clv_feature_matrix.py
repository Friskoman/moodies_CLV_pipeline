import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import pandas as pd
    import numpy as np
    return Path, pd, np


@app.cell
def _(Path, pd):
    CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"

    # ── Backtesting windows (must match clv_probabilistic.py) ──────────────
    CALIBRATION_END = pd.Timestamp("2024-09-30", tz="UTC")
    HOLDOUT_START   = pd.Timestamp("2024-10-01", tz="UTC")
    HOLDOUT_END     = pd.Timestamp("2025-04-01", tz="UTC")  # exclusive upper bound

    # CLV tier percentiles
    HIGH_THRESHOLD   = 0.80   # top 20% → High
    MEDIUM_THRESHOLD = 0.40   # next 40% → Medium; bottom 40% → Low

    return (
        CACHE_DIR, CALIBRATION_END, HOLDOUT_START, HOLDOUT_END,
        HIGH_THRESHOLD, MEDIUM_THRESHOLD,
    )


@app.cell
def _(CACHE_DIR, pd):
    # ── Load model_features.parquet (index = stripped customer_id) ─────────
    df_features = pd.read_parquet(CACHE_DIR / "model_features.parquet")
    print(f"model_features loaded: {df_features.shape}")
    print(f"  Index name: {df_features.index.name}")
    return (df_features,)


@app.cell
def _(CACHE_DIR, pd):
    # ── Load rfm_features for datetime first_order_date ───────────────────
    # rfm_features customer_id is already stripped (no GID prefix)
    _df_rfm = pd.read_parquet(CACHE_DIR / "rfm_features.parquet")
    _df_rfm["customer_id"] = _df_rfm["customer_id"].astype(str).str.split("/").str[-1]
    df_dates = _df_rfm.set_index("customer_id")[["first_order_date"]]
    print(f"df_dates loaded: {df_dates.shape}")
    return (df_dates,)


@app.cell
def _(CACHE_DIR, HOLDOUT_START, HOLDOUT_END, pd):
    # ── Derive holdout-window revenue targets from orders.parquet ──────────
    _EPOCH = pd.Timestamp(0, tz="UTC")
    _df_orders = pd.read_parquet(CACHE_DIR / "orders.parquet")

    # Strip GID prefix so customer_id matches model_features index
    _df_orders["customer_id"] = (
        _df_orders["customer_id"].astype(str).str.split("/").str[-1]
    )

    # Active orders only (not cancelled)
    _df_orders["order_cancelled_at"] = pd.to_datetime(
        _df_orders["order_cancelled_at"].fillna(pd.Timestamp(0)), utc=True
    )
    _df_active = _df_orders[_df_orders["order_cancelled_at"] == _EPOCH].copy()

    # Filter to holdout window
    _df_holdout = _df_active[
        (_df_active["order_created_at"] >= HOLDOUT_START) &
        (_df_active["order_created_at"] < HOLDOUT_END)
    ].copy()

    # Revenue per customer in holdout (clamped >= 0)
    _df_holdout["revenue"] = (
        _df_holdout["total_price"] - _df_holdout["total_refunded"].fillna(0)
    ).clip(lower=0)

    df_holdout_revenue = (
        _df_holdout.groupby("customer_id")["revenue"].sum().rename("target_revenue_12m")
    )
    print(f"Holdout customers with any purchase: {len(df_holdout_revenue):,}")
    print(f"  Median holdout revenue: €{df_holdout_revenue.median():.2f}")
    return (df_holdout_revenue,)


@app.cell
def _(
    df_features, df_dates, df_holdout_revenue,
    HIGH_THRESHOLD, MEDIUM_THRESHOLD,
    pd,
):
    # ── Assemble feature matrix ────────────────────────────────────────────
    df = df_features.copy()

    # 1. Impute days_to_second_purchase NaN → -1 (signals one-time buyer)
    df["days_to_second_purchase"] = df["days_to_second_purchase"].fillna(-1)

    # 2. Fill GA4 and Klaviyo NaNs with 0 (no data = no activity)
    _ga4_klav_cols = [
        c for c in df.columns
        if c.startswith(("klav_", "ga4_", "avg_funnel", "avg_events", "avg_pages",
                         "avg_time", "product_page", "add_to_cart", "view_item",
                         "remove_from", "select_item", "search_rate"))
    ]
    df[_ga4_klav_cols] = df[_ga4_klav_cols].fillna(0)

    # 3. Join first_order_date (datetime) for train/test splitting
    #    Drop the int64 ordinal version already in model_features before joining
    df = df.drop(columns=["first_order_date"], errors="ignore")
    df = df.join(df_dates, how="left")

    # 4. Join holdout revenue target (0 for customers with no holdout purchase)
    df = df.join(df_holdout_revenue, how="left")
    df["target_revenue_12m"] = df["target_revenue_12m"].fillna(0.0)

    # 5. Derive CLV tier from holdout revenue percentiles
    #    Percentile computed over non-zero revenue customers only; zero → Low
    _nonzero_revenue = df.loc[df["target_revenue_12m"] > 0, "target_revenue_12m"]
    _high_cutoff   = float(_nonzero_revenue.quantile(HIGH_THRESHOLD))
    _medium_cutoff = float(_nonzero_revenue.quantile(MEDIUM_THRESHOLD))

    def _assign_tier(rev):
        if rev <= 0:
            return "Low"
        if rev >= _high_cutoff:
            return "High"
        if rev >= _medium_cutoff:
            return "Medium"
        return "Low"

    df["target_clv_tier"] = df["target_revenue_12m"].apply(_assign_tier)

    print(f"Feature matrix assembled: {df.shape}")
    print(f"Tier distribution:\n{df['target_clv_tier'].value_counts().to_string()}")
    print(f"High cutoff : €{_high_cutoff:.2f}")
    print(f"Medium cutoff: €{_medium_cutoff:.2f}")

    df_feature_matrix = df
    return (df_feature_matrix,)


@app.cell
def _(df_feature_matrix, np, pd):
    # ── Exploratory: feature correlation with target (full dataset) ───────
    # Actual feature selection is done on training data only in clv_rf.py /
    # clv_xgboost.py to avoid test-set leakage. This cell is read-only.
    _numeric = df_feature_matrix.select_dtypes(include=[np.number]).columns
    _feat_cols = [c for c in _numeric if not c.startswith("target_")]
    _corr = (
        df_feature_matrix[_feat_cols]
        .corrwith(df_feature_matrix["target_revenue_12m"])
        .abs()
        .sort_values(ascending=False)
    )
    print("=== Feature |Pearson r| with target_revenue_12m (full dataset) ===")
    print(_corr.to_string())


@app.cell
def _(df_feature_matrix, CACHE_DIR):
    # ── Validate and save ──────────────────────────────────────────────────
    _required = [
        "recency_days", "frequency", "monetary", "target_revenue_12m",
        "target_clv_tier", "first_order_date",
    ]
    _missing = [c for c in _required if c not in df_feature_matrix.columns]
    assert not _missing, f"Missing required columns: {_missing}"

    assert df_feature_matrix["target_clv_tier"].isin(["High", "Medium", "Low"]).all()
    assert df_feature_matrix["days_to_second_purchase"].isna().sum() == 0

    _out = CACHE_DIR / "ml_feature_matrix.parquet"
    df_feature_matrix.to_parquet(_out)
    print(f"Saved ml_feature_matrix.parquet — {df_feature_matrix.shape[0]:,} rows x "
          f"{df_feature_matrix.shape[1]} cols")
    return


if __name__ == "__main__":
    app.run()
