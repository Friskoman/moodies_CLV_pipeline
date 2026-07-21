"""Unified leak-free CLV backtest — the honest comparison for DV3.

Replaces the previous comparison harness (clv_comparison.py), which suffered from
target leakage: the ML models were scored on a population that was ~80% their own
training data, and the features were computed over all-time orders (including the
holdout window). See .planning/PAPER-WRITING-PLAN.md (Wave 1b) for the full diagnosis.

Protocol (single coherent design shared by ALL four models)
-----------------------------------------------------------
* Population : customers with >=1 active order on/before CALIBRATION_END.
               Customers acquired after the cut-off are out of scope (they belong to
               new-customer projection, not future-value-of-known-customers).
* Features X : computed ONLY from orders dated <= CALIBRATION_END (leak-free, as-of
               cut-off RFM: recency, frequency, monetary, AOV, discount_rate, tenure,
               has_returned). Engagement (Klaviyo/GA4) is intentionally EXCLUDED — it
               cannot be reconstructed as-of the cut-off from the cached data, and the
               all-time aggregates would re-introduce leakage. Documented limitation.
* Target  y  : revenue from active orders in the holdout window
               [HOLDOUT_START, HOLDOUT_END) — a true forward window, 0 if no purchase.
* Split      : random 80/20 of the population (stratified on a revenue tier), shared
               by every model. Legitimate because temporal leakage is structurally
               prevented (features pre-cut-off, target post-cut-off). RANDOM_STATE=42.
* Models     : Historical Cohort, BG/NBD + Gamma-Gamma, Random Forest, XGBoost — each
               trained/fit using only TRAIN information and scored on the SAME test set.
* Metrics    : MAE, RMSE, Pearson r on the common test set.

Run:
    python local/research/clv_backtest.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from lifetimes import BetaGeoFitter, GammaGammaFitter

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"
RANDOM_STATE = 42

# ── Backtesting windows ────────────────────────────────────────────────────
CALIBRATION_END = pd.Timestamp("2024-09-30", tz="UTC")
HOLDOUT_START = pd.Timestamp("2024-10-01", tz="UTC")
HOLDOUT_END = pd.Timestamp("2025-10-01", tz="UTC")  # 12-month forward target
HOLDOUT_DAYS = (HOLDOUT_END - HOLDOUT_START).days
HOLDOUT_WEEKS = HOLDOUT_DAYS / 7.0

RFM_FEATURES = [
    "recency_days", "frequency", "monetary", "avg_order_value",
    "discount_rate", "tenure_days", "has_returned",
]


# ──────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────
def load_orders() -> pd.DataFrame:
    """Active (non-cancelled) orders, GID stripped, revenue clamped >= 0."""
    df = pd.read_parquet(CACHE_DIR / "orders.parquet")
    df["customer_id"] = df["customer_id"].astype(str).str.split("/").str[-1]
    df["order_created_at"] = pd.to_datetime(df["order_created_at"], utc=True)
    # Active orders: cancelled timestamp is NaT (see CLAUDE.md orders.parquet note)
    df = df[df["order_cancelled_at"].isna()].copy()
    df["revenue"] = (df["total_price"] - df["total_refunded"].fillna(0)).clip(lower=0)
    df["total_discounts"] = df["total_discounts"].fillna(0)
    df["returned"] = df["return_status"].fillna("").astype(str).str.upper().ne("") & \
        ~df["return_status"].fillna("").astype(str).str.upper().isin(["NO_RETURN", "NONE", ""])
    return df


def load_channels() -> pd.Series:
    """customer_id -> acquisition_channel (string) from the RFM table."""
    rfm = pd.read_parquet(CACHE_DIR / "rfm_features.parquet")
    rfm["customer_id"] = rfm["customer_id"].astype(str).str.split("/").str[-1]
    ch = rfm.set_index("customer_id")["acquisition_channel"].fillna("Unknown/Direct")
    return ch.astype(str)


# ──────────────────────────────────────────────────────────────────────────
# Feature engineering (as-of CALIBRATION_END — leak-free)
# ──────────────────────────────────────────────────────────────────────────
def build_calibration_features(
    orders: pd.DataFrame,
    calibration_end: pd.Timestamp = CALIBRATION_END,
) -> pd.DataFrame:
    """RFM-style features from orders dated <= calibration_end, one row per customer."""
    cal = orders[orders["order_created_at"] <= calibration_end].copy()
    g = cal.groupby("customer_id")
    feat = pd.DataFrame({
        "first_order_date": g["order_created_at"].min(),
        "last_order_date": g["order_created_at"].max(),
        "frequency": g.size(),
        "monetary": g["revenue"].sum(),
        "sum_price": g["total_price"].sum(),
        "sum_discounts": g["total_discounts"].sum(),
        "has_returned": g["returned"].any().astype(int),
    })
    feat["recency_days"] = (calibration_end - feat["last_order_date"]).dt.days
    feat["tenure_days"] = (calibration_end - feat["first_order_date"]).dt.days
    feat["avg_order_value"] = feat["monetary"] / feat["frequency"].replace(0, np.nan)
    feat["discount_rate"] = (
        feat["sum_discounts"] / feat["sum_price"].replace(0, np.nan)
    ).fillna(0.0).clip(0, 1)
    feat["avg_order_value"] = feat["avg_order_value"].fillna(0.0)
    return feat


def build_target(
    orders: pd.DataFrame,
    holdout_start: pd.Timestamp = HOLDOUT_START,
    holdout_end: pd.Timestamp = HOLDOUT_END,
) -> pd.Series:
    """Holdout-window revenue per customer (0 if no purchase in window)."""
    hold = orders[
        (orders["order_created_at"] >= holdout_start)
        & (orders["order_created_at"] < holdout_end)
    ]
    return hold.groupby("customer_id")["revenue"].sum().rename("target_revenue")


# ──────────────────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────────────────
def predict_cohort(train_idx, test_idx, channels, y) -> pd.Series:
    """Historical cohort: per-channel mean holdout revenue, learned on TRAIN only."""
    train_df = pd.DataFrame({"channel": channels.reindex(train_idx).values,
                             "y": y.reindex(train_idx).values}, index=train_idx)
    cohort_mean = train_df.groupby("channel")["y"].mean()
    global_mean = float(train_df["y"].mean())
    test_ch = channels.reindex(test_idx)
    return test_ch.map(cohort_mean).fillna(global_mean).rename("pred_cohort")


def predict_bgnbd(
    orders,
    feat,
    train_idx,
    test_idx,
    calibration_end: pd.Timestamp = CALIBRATION_END,
    holdout_weeks: float = HOLDOUT_WEEKS,
) -> pd.Series:
    """BG/NBD + Gamma-Gamma fit on calibration transactions; predict holdout revenue.

    Fit uses only pre-cut-off transactions (legitimately available for all customers).
    Gamma-Gamma monetary model is fit on TRAIN repeat-buyers only.
    """
    from lifetimes.utils import summary_data_from_transaction_data

    cal = orders[orders["order_created_at"] <= calibration_end]
    summ = summary_data_from_transaction_data(
        cal, "customer_id", "order_created_at", monetary_value_col="revenue",
        observation_period_end=calibration_end, freq="W",
    )
    summ = summ.reindex(feat.index).dropna(subset=["frequency"])

    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(summ["frequency"], summ["recency"], summ["T"])

    # Gamma-Gamma on TRAIN repeat-buyers with positive monetary value
    ggf = GammaGammaFitter(penalizer_coef=0.01)
    gg_train = summ.loc[summ.index.isin(train_idx)]
    gg_train = gg_train[(gg_train["frequency"] > 0) & (gg_train["monetary_value"] > 0)]
    fallback_aov = float(gg_train["monetary_value"].mean()) if len(gg_train) else 0.0
    use_gg = len(gg_train) >= 5
    if use_gg:
        try:
            ggf.fit(gg_train["frequency"], gg_train["monetary_value"])
        except Exception:
            use_gg = False

    exp_purch = bgf.conditional_expected_number_of_purchases_up_to_time(
        holdout_weeks, summ["frequency"], summ["recency"], summ["T"]
    )
    if use_gg:
        exp_value = ggf.conditional_expected_average_profit(
            summ["frequency"],
            summ["monetary_value"].replace(0, np.nan).fillna(fallback_aov),
        )
    else:
        exp_value = pd.Series(fallback_aov, index=summ.index)
    pred = (exp_purch * exp_value).reindex(test_idx).fillna(0.0)
    return pred.clip(lower=0).rename("pred_bgnbd")


def predict_ml(model, feat, y, train_idx, test_idx) -> pd.Series:
    X = feat[RFM_FEATURES].fillna(0.0)
    model.fit(X.loc[train_idx], y.loc[train_idx])
    pred = pd.Series(model.predict(X.loc[test_idx]), index=test_idx).clip(lower=0)
    return pred


# ──────────────────────────────────────────────────────────────────────────
def metrics(y_true, y_pred) -> dict:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    r = float(np.corrcoef(yt, yp)[0, 1]) if yp.std() > 0 else float("nan")
    return {
        "MAE (EUR)": round(float(mean_absolute_error(yt, yp)), 2),
        "RMSE (EUR)": round(float(np.sqrt(mean_squared_error(yt, yp))), 2),
        "Pearson r": round(r, 4),
    }


def run_clv_comparison(
    orders: pd.DataFrame,
    channels: pd.Series | None = None,
    calibration_end: pd.Timestamp = CALIBRATION_END,
    holdout_start: pd.Timestamp = HOLDOUT_START,
    holdout_end: pd.Timestamp = HOLDOUT_END,
    feature_cols: list[str] | None = None,
    include_ml: bool = True,
    extra_features: pd.DataFrame | None = None,
) -> dict:
    """Run leak-free CLV comparison; returns metrics table + run metadata.

    extra_features: optional DataFrame indexed by customer_id (e.g. behavior
    columns) left-joined onto calibration RFM before ML training.
    """
    if channels is None:
        channels = pd.Series("Unknown/Direct", index=orders["customer_id"].unique())

    holdout_days = (holdout_end - holdout_start).days
    holdout_weeks = holdout_days / 7.0
    feat = build_calibration_features(orders, calibration_end)
    if extra_features is not None:
        extra = extra_features[~extra_features.index.duplicated(keep="first")]
        feat = feat.join(extra, how="left")
        for col in extra_features.columns:
            if col in feat.columns:
                feat[col] = feat[col].fillna(0.0)
    target = build_target(orders, holdout_start, holdout_end)
    y = target.reindex(feat.index).fillna(0.0)
    cols = feature_cols or RFM_FEATURES

    pos = y[y > 0]
    stratify = None
    if len(pos):
        q80 = float(pos.quantile(0.8))
        if q80 > 0:
            stratify = pd.cut(
                y, bins=[-1, 0, q80, np.inf], labels=["zero", "mid", "high"]
            )
    train_idx, test_idx = train_test_split(
        feat.index, test_size=0.20, random_state=RANDOM_STATE, stratify=stratify
    )
    y_test = y.loc[test_idx]

    preds = {
        "Historical Cohort": predict_cohort(train_idx, test_idx, channels, y),
        "BG/NBD + Gamma-Gamma": predict_bgnbd(
            orders, feat, train_idx, test_idx, calibration_end, holdout_weeks
        ),
    }
    if include_ml:
        rf = RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=1
        )
        x_cols = [c for c in cols if c in feat.columns]
        preds["Random Forest"] = _predict_ml_cols(rf, feat, y, train_idx, test_idx, x_cols)
        if _HAS_XGB:
            xgb = XGBRegressor(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=RANDOM_STATE, n_jobs=1,
            )
            preds["XGBoost"] = _predict_ml_cols(xgb, feat, y, train_idx, test_idx, x_cols)

    results = {
        name: metrics(y_test, p.reindex(test_idx).fillna(0.0))
        for name, p in preds.items()
    }
    return {
        "n_customers": int(len(feat)),
        "holdout_repurchase_rate": round(float((y > 0).mean()), 4),
        "mean_holdout_revenue": round(float(y.mean()), 2),
        "feature_columns": cols,
        "models": results,
    }


def _predict_ml_cols(model, feat, y, train_idx, test_idx, cols: list[str]) -> pd.Series:
    X = feat[cols].fillna(0.0)
    model.fit(X.loc[train_idx], y.loc[train_idx])
    pred = pd.Series(model.predict(X.loc[test_idx]), index=test_idx).clip(lower=0)
    return pred


def main() -> None:
    orders = load_orders()
    channels = load_channels()
    out = run_clv_comparison(orders, channels)
    table = pd.DataFrame(out["models"]).T

    print(f"Population (>=1 order <= {CALIBRATION_END.date()}): {out['n_customers']:,} customers")
    print(f"Holdout window: {HOLDOUT_START.date()} -> {HOLDOUT_END.date()} "
          f"({HOLDOUT_DAYS} days)")
    print(f"  customers with holdout purchase: "
          f"{int(out['holdout_repurchase_rate'] * out['n_customers']):,} "
          f"({out['holdout_repurchase_rate']:.1%})")
    print(f"  mean holdout revenue: EUR {out['mean_holdout_revenue']:.2f}\n")
    print("=== Leak-free CLV model comparison (common test set) ===")
    print(table.to_string())

    best_mae = table["MAE (EUR)"].idxmin()
    best_r = table["Pearson r"].idxmax()
    print(f"\nBest MAE     : {best_mae} ({table.loc[best_mae, 'MAE (EUR)']:.2f} EUR)")
    print(f"Best Pearson r: {best_r} (r={table.loc[best_r, 'Pearson r']:.4f})")


if __name__ == "__main__":
    main()
