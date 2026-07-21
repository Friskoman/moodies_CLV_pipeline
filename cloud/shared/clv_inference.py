"""clv_inference.py — BQ-native CLV inference from pickled models.

Runs the CLV models on *fresh* data in the cloud (no precomputed score parquets).
Three pickled inference bundles are produced by the research notebooks and loaded
here:

* ``clv_bgnbd_bundle.pkl``   — fitted ``BetaGeoFitter`` + ``GammaGammaFitter``
* ``ml_clv_rf_bundle.pkl``   — Random Forest regressor + tier classifier
* ``ml_clv_xgboost_bundle.pkl`` — XGBoost regressor + tier classifier
* ``inference_encoders.pkl`` — categorical codebooks + medians (train/serve parity)

The feature vector is rebuilt with the *same* canonical
``shared.rfm_features.build_rfm_features`` used at training time, then encoded
with the persisted codebooks — so there is no train/serve skew.

Only the 9 features the models actually use (after correlation-based selection)
are needed; the persisted ``selected_features`` list drives the vector shape.

Design notes for Cloud Run (1 CPU / 1 GB):
* Inputs are small (orders ~41k, line_items ~77k, customers ~54k).
* All prediction is vectorised; no multiprocessing.
* Returns in-memory DataFrames keyed the same way the old score parquets were,
  so ``enrich_customer_features`` and the channel forecast consume them unchanged.
"""
from __future__ import annotations

import sys as _sys
import os as _os
from pathlib import Path

import numpy as np
import pandas as pd

_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)

from shared.rfm_features import build_rfm_features

# Bundle filenames (uploaded to GCS after each local research run).
BGNBD_BUNDLE = "clv_bgnbd_bundle.pkl"
RF_BUNDLE = "ml_clv_rf_bundle.pkl"
XGB_BUNDLE = "ml_clv_xgboost_bundle.pkl"
ENCODERS_BUNDLE = "inference_encoders.pkl"

# BG/NBD constants — mirror research/clv_probabilistic.py. Overridable per-bundle.
_MARGIN_RATE = 0.40
_MONTHLY_DISCOUNT_RATE = 0.01
_WEEKLY_DISCOUNT_RATE = (1 + _MONTHLY_DISCOUNT_RATE) ** (1 / 4.345) - 1
_HORIZON_12M_WEEKS = 52
_T_2WEEK = 2
_T_1MONTH = 4.3482


def _strip_gid(series: pd.Series) -> pd.Series:
    return series.astype(str).str.split("/").str[-1]


# ── Feature vector reconstruction (train/serve parity) ──────────────────────

def build_inference_matrix(
    df_orders: pd.DataFrame,
    df_customers: pd.DataFrame,
    df_line_items: pd.DataFrame | None,
    encoders: dict,
    *,
    selected_features: list[str],
    df_klaviyo: pd.DataFrame | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Rebuild the encoded model feature matrix, one row per customer.

    Uses the canonical RFM builder (identical to training) then applies the
    persisted categorical codebooks and median imputation. The returned frame is
    indexed by ``customer_id`` and always carries ``acquisition_channel`` (int
    code) plus every column in ``selected_features``.
    """
    rfm = build_rfm_features(df_orders, df_customers, df_line_items, as_of=as_of)

    # Attach klav_opens from Klaviyo engagement (by email) when available.
    if "klav_opens" in selected_features:
        rfm["klav_opens"] = _join_klaviyo_opens(rfm, df_klaviyo)

    df = rfm.set_index("customer_id")

    # has_returned bool → int (matches feature_enrichment)
    if "has_returned" in df.columns:
        df["has_returned"] = df["has_returned"].fillna(False).astype(int)

    # Categorical codebooks — same alphabetical order captured at training time.
    _apply_categorical(df, "first_product_type", encoders.get("first_product_type_categories"))
    _apply_categorical(df, "acquisition_channel", encoders.get("acquisition_channel_categories"))

    # Ensure every selected feature exists as a column.
    for col in selected_features:
        if col not in df.columns:
            df[col] = np.nan

    # Imputation parity: days_to_second_purchase → -1 sentinel; everything else
    # → persisted training median; final fillna(0) mirrors the model's .fillna(0).
    medians = encoders.get("medians", {})
    for col in selected_features:
        if col == "days_to_second_purchase":
            df[col] = df[col].fillna(-1)
        elif col in medians:
            df[col] = df[col].fillna(medians[col])
    df[selected_features] = df[selected_features].fillna(0)

    # Keep acquisition_channel available for the channel forecast spine even if
    # it is not in selected_features.
    keep = list(dict.fromkeys(selected_features + ["acquisition_channel"]))
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()
    out.index = _strip_gid(pd.Series(out.index, index=out.index))
    out.index.name = "customer_id"
    return out


def _join_klaviyo_opens(rfm: pd.DataFrame, df_klaviyo: pd.DataFrame | None) -> pd.Series:
    """Return a klav_opens series aligned to rfm rows (NaN where no Klaviyo match)."""
    if df_klaviyo is None or df_klaviyo.empty or "email" not in df_klaviyo.columns:
        return pd.Series(np.nan, index=rfm.index)

    klav = df_klaviyo.copy()
    if "klav_opens" not in klav.columns:
        # Cloud KlaviyoClient exposes total_opens; research uses klav_opens.
        if "total_opens" in klav.columns:
            klav = klav.rename(columns={"total_opens": "klav_opens"})
        else:
            return pd.Series(np.nan, index=rfm.index)
    klav = klav[["email", "klav_opens"]].dropna(subset=["email"]).drop_duplicates("email")
    merged = rfm[["email"]].merge(klav, on="email", how="left")
    return merged["klav_opens"].to_numpy()


def _apply_categorical(df: pd.DataFrame, col: str, categories) -> None:
    if col not in df.columns:
        return
    if categories is None:
        # No codebook — fall back to raw pandas Categorical (best-effort).
        df[col] = pd.Categorical(df[col].fillna("__missing__")).codes
        return
    df[col] = pd.Categorical(
        df[col].astype("object").fillna("__missing__"),
        categories=list(categories),
    ).codes.astype("int16")


# ── ML prediction (RF / XGBoost) ────────────────────────────────────────────

def predict_ml(matrix: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score every customer with a pickled regressor + tier classifier bundle.

    Returns a frame indexed by customer_id with the same columns the old
    ml_clv_*.parquet carried: predicted_revenue_12m, predicted_clv_tier,
    clv_tier_proba_high/medium/low, is_test (always False for fresh scoring).
    """
    selected = bundle["selected_features"]
    X = matrix.reindex(columns=selected).fillna(0)

    reg = bundle["model_reg"]
    cls = bundle["model_cls"]

    pred_rev = pd.Series(reg.predict(X), index=matrix.index).clip(lower=0)

    label_encoder = bundle.get("label_encoder")
    raw_pred = cls.predict(X)
    if label_encoder is not None:
        tier = label_encoder.inverse_transform(raw_pred)
    else:
        tier = raw_pred
    tier = pd.Series(tier, index=matrix.index)

    proba = cls.predict_proba(X)
    # proba columns follow the classifier's class order. For XGB the classes are
    # int-encoded 0..n; label_encoder.classes_ gives the matching string labels
    # in that same int order. For RF the classifier already holds string classes.
    if label_encoder is not None:
        classes = list(label_encoder.classes_)
    else:
        classes = list(bundle.get("tier_classes") or getattr(cls, "classes_", []))

    def _p(label: str) -> np.ndarray:
        if label in classes:
            return proba[:, classes.index(label)]
        return np.zeros(len(matrix))

    out = pd.DataFrame(
        {
            "predicted_revenue_12m": pred_rev,
            "predicted_clv_tier": tier,
            "clv_tier_proba_high": _p("High"),
            "clv_tier_proba_medium": _p("Medium"),
            "clv_tier_proba_low": _p("Low"),
            "is_test": False,
        },
        index=matrix.index,
    )
    out.index.name = "customer_id"
    return out


# ── BG/NBD prediction ───────────────────────────────────────────────────────

def _rebuild_lifetimes_fitters(bundle: dict):
    """Reconstruct lifetimes fitters from persisted params (pickle-safe).

    ``lifetimes`` sets ``bgf.predict`` only inside ``.fit()``. Params-only bundles
    must wire it manually or ``GammaGammaFitter.customer_lifetime_value`` fails.
    """
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    import pandas as pd

    def _wire_bgnbd_predict(bgf):
        if not hasattr(bgf, "predict"):
            bgf.predict = bgf.conditional_expected_number_of_purchases_up_to_time
        return bgf

    if "bgf" in bundle and "ggf" in bundle:
        return _wire_bgnbd_predict(bundle["bgf"]), bundle["ggf"]

    bgf = BetaGeoFitter(penalizer_coef=float(bundle.get("bgf_penalizer", 0.01)))
    bgf.params_ = pd.Series(bundle["bgf_params"])
    bgf = _wire_bgnbd_predict(bgf)
    ggf = GammaGammaFitter(penalizer_coef=float(bundle.get("ggf_penalizer", 0.01)))
    ggf.params_ = pd.Series(bundle["ggf_params"])
    return bgf, ggf


def predict_bgnbd(
    df_orders: pd.DataFrame,
    bundle: dict,
    *,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Score customers with the pickled BG/NBD + Gamma-Gamma bundle on fresh data.

    Mirrors research/clv_probabilistic.py: builds the lifetimes summary from raw
    orders (weeks), predicts clv_2w/clv_1m/clv_12m/p_alive. Returns a frame
    indexed by customer_id.
    """
    from lifetimes.utils import summary_data_from_transaction_data

    bgf, ggf = _rebuild_lifetimes_fitters(bundle)
    global_median = float(bundle.get("global_median_aov", 0.0))
    margin = float(bundle.get("margin_rate", _MARGIN_RATE))
    weekly_discount = float(bundle.get("weekly_discount_rate", _WEEKLY_DISCOUNT_RATE))
    h12 = int(bundle.get("horizon_12m_weeks", _HORIZON_12M_WEEKS))
    t_2w = float(bundle.get("t_2week", _T_2WEEK))
    t_1m = float(bundle.get("t_1month", _T_1MONTH))

    obs_end = as_of or pd.Timestamp.now(tz="UTC")

    orders = df_orders.copy()
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True, errors="coerce")
    orders["order_cancelled_at"] = pd.to_datetime(orders["order_cancelled_at"], utc=True, errors="coerce")
    active = orders[orders["order_cancelled_at"].isna()].copy()
    active["customer_id"] = _strip_gid(active["customer_id"])
    active = active[active["order_created_at"] <= obs_end]
    active["monetary_value"] = (
        active["total_price"].fillna(0) - active["total_refunded"].fillna(0)
    ).clip(lower=0)
    tx = active[["customer_id", "order_created_at", "monetary_value"]].dropna(subset=["customer_id"])

    summary = summary_data_from_transaction_data(
        tx,
        customer_id_col="customer_id",
        datetime_col="order_created_at",
        monetary_value_col="monetary_value",
        observation_period_end=obs_end,
        freq="W",
    )

    # Predicted average order value: Gamma-Gamma for repeat buyers, global median
    # fallback for one-time buyers (mirrors clv_probabilistic.py).
    predicted_aov = pd.Series(global_median, index=summary.index, name="predicted_avg_order_value")
    repeat_mask = (summary["frequency"] > 0) & (summary["monetary_value"] > 0)
    if repeat_mask.any():
        aov_repeat = ggf.conditional_expected_average_profit(
            summary.loc[repeat_mask, "frequency"],
            summary.loc[repeat_mask, "monetary_value"],
        )
        predicted_aov.update(aov_repeat)
    # Guard against degenerate Gamma-Gamma outputs (NaN) — fall back to the median.
    predicted_aov = predicted_aov.fillna(global_median)

    monetary_filled = summary["monetary_value"].fillna(predicted_aov)

    clv_12m = (
        ggf.customer_lifetime_value(
            bgf,
            summary["frequency"],
            summary["recency"],
            summary["T"],
            monetary_filled,
            time=h12,
            discount_rate=weekly_discount,
            freq="W",
        )
        * margin
    ).fillna(0).clip(lower=0)

    p_alive = pd.Series(
        bgf.conditional_probability_alive(
            summary["frequency"], summary["recency"], summary["T"]
        ),
        index=summary.index,
    )

    exp_2w = bgf.conditional_expected_number_of_purchases_up_to_time(
        t_2w, summary["frequency"], summary["recency"], summary["T"]
    )
    exp_1m = bgf.conditional_expected_number_of_purchases_up_to_time(
        t_1m, summary["frequency"], summary["recency"], summary["T"]
    )
    clv_2w = (exp_2w * predicted_aov * margin).fillna(0).clip(lower=0)
    clv_1m = (exp_1m * predicted_aov * margin).fillna(0).clip(lower=0)

    out = pd.DataFrame(
        {
            "clv_2w": clv_2w,
            "clv_1m": clv_1m,
            "clv_12m": clv_12m,
            "p_alive": p_alive,
            "predicted_avg_order_value": predicted_aov,
        }
    )
    out.index = _strip_gid(pd.Series(out.index, index=out.index))
    out.index.name = "customer_id"
    return out


# ── Bundle loading ──────────────────────────────────────────────────────────

def load_bundles(bundles_dir: Path) -> dict:
    """Load the four inference bundles from a local directory.

    Missing bundles are returned as absent keys — callers decide whether to skip.
    """
    import joblib

    bundles_dir = Path(bundles_dir)
    result: dict = {}
    for key, fname in (
        ("bgnbd", BGNBD_BUNDLE),
        ("rf", RF_BUNDLE),
        ("xgb", XGB_BUNDLE),
        ("encoders", ENCODERS_BUNDLE),
    ):
        path = bundles_dir / fname
        if path.exists():
            result[key] = joblib.load(path)
    return result


# ── Orchestration ───────────────────────────────────────────────────────────

def run_clv_inference(
    df_orders: pd.DataFrame,
    df_customers: pd.DataFrame,
    df_line_items: pd.DataFrame | None,
    bundles: dict,
    *,
    df_klaviyo: pd.DataFrame | None = None,
    as_of: pd.Timestamp | None = None,
) -> dict:
    """Run all CLV inference and return score frames keyed by their legacy names.

    Returns a dict shaped exactly like the old GCS score parquets so downstream
    consumers (enrich_customer_features, channel forecast) need no changes:

        {
          "clv_scores.parquet":      <clv_2w/clv_1m/clv_12m/p_alive by customer_id>,
          "ml_clv_rf.parquet":       <RF predictions by customer_id>,
          "ml_clv_xgboost.parquet":  <XGB predictions by customer_id>,
          "ml_feature_matrix.parquet": <feature spine w/ acquisition_channel>,
        }

    Any model whose bundle is absent is simply omitted from the result.
    """
    result: dict = {}
    encoders = bundles.get("encoders", {})

    # ── ML ensemble (RF + XGB) share one encoded feature matrix ──────────────
    rf_bundle = bundles.get("rf")
    xgb_bundle = bundles.get("xgb")
    ml_bundle = rf_bundle or xgb_bundle
    if ml_bundle is not None:
        selected = ml_bundle["selected_features"]
        matrix = build_inference_matrix(
            df_orders, df_customers, df_line_items, encoders,
            selected_features=selected, df_klaviyo=df_klaviyo, as_of=as_of,
        )
        result["ml_feature_matrix.parquet"] = matrix
        if rf_bundle is not None:
            result["ml_clv_rf.parquet"] = predict_ml(matrix, rf_bundle)
        if xgb_bundle is not None:
            result["ml_clv_xgboost.parquet"] = predict_ml(matrix, xgb_bundle)

    # ── BG/NBD ───────────────────────────────────────────────────────────────
    bgnbd_bundle = bundles.get("bgnbd")
    if bgnbd_bundle is not None:
        result["clv_scores.parquet"] = predict_bgnbd(df_orders, bgnbd_bundle, as_of=as_of)

    return result
