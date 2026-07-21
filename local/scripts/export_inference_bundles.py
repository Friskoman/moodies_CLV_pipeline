"""Headless export of CLV inference bundles for GCS upload.

Mirrors the export cells in:
  research/feature_enrichment.py  → inference_encoders.pkl
  research/clv_probabilistic.py   → clv_bgnbd_bundle.pkl
  research/clv_rf.py                → ml_clv_rf_bundle.pkl
  research/clv_xgboost.py           → ml_clv_xgboost_bundle.pkl

Run from repo root:
  ..\\.venv_moodies\\Scripts\\python.exe scripts/export_inference_bundles.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

CACHE_DIR = _REPO.parent / "data" / "temp_data"
RANDOM_STATE = 42
FEATURE_COLS = [
    "recency_days", "frequency", "monetary", "avg_order_value", "discount_rate",
    "has_returned", "days_to_second_purchase", "first_product_type",
    "acquisition_channel", "customer_age_days",
    "klav_opens", "klav_clicks", "klav_bounced", "klav_unsubscribed", "klav_spam",
    "klav_click_to_open_rate",
    "avg_funnel_depth", "ga4_conversion_rate", "ga4_checkout_rate",
    "avg_events_per_session", "ga4_session_count", "avg_pages_per_session",
    "avg_time_on_site_seconds", "product_page_ratio", "add_to_cart_rate",
    "view_item_rate", "view_item_list_rate", "remove_from_cart_rate",
    "select_item_rate", "search_rate", "vanderveld_type",
]

# BG/NBD constants — mirror research/clv_probabilistic.py
HOLDOUT_END = "2026-01-01"
CALIBRATION_END = "2024-09-30"
PREDICTION_HORIZON_12 = 52
T_2WEEK_HORIZON = 2
T_1MONTH_HORIZON = 4.3482
MONTHLY_DISCOUNT_RATE = 0.01
WEEKLY_DISCOUNT_RATE = (1 + MONTHLY_DISCOUNT_RATE) ** (1 / 4.345) - 1
MARGIN_RATE = 0.40


def _select_features(X_train, y_reg_train, available_features: list[str]) -> list[str]:
    import pandas as pd

    corr_target = X_train.corrwith(y_reg_train).abs()
    feat_pool = corr_target[corr_target >= 0.03].index.tolist()
    feat_corr = X_train[feat_pool].corr().abs()
    to_drop: set[str] = set()
    for i in range(len(feat_pool)):
        for j in range(i + 1, len(feat_pool)):
            fi, fj = feat_pool[i], feat_pool[j]
            if fi not in to_drop and fj not in to_drop:
                if feat_corr.loc[fi, fj] > 0.85:
                    to_drop.add(fj if corr_target[fi] >= corr_target[fj] else fi)
    return [f for f in feat_pool if f not in to_drop]


def export_encoders() -> Path:
    import joblib
    import pandas as pd

    from shared.rfm_features import build_rfm_features

    orders = pd.read_parquet(CACHE_DIR / "orders.parquet")
    customers = pd.read_parquet(CACHE_DIR / "customers.parquet")
    line_items = pd.read_parquet(CACHE_DIR / "line_items.parquet")
    matrix = pd.read_parquet(CACHE_DIR / "ml_feature_matrix.parquet")

    rfm = build_rfm_features(orders, customers, line_items)
    # acquisition_channel is already mapped to bucket names by build_rfm_features.

    cat_categories: dict = {}
    for col in ("first_product_type", "acquisition_channel"):
        cat = pd.Categorical(rfm[col].astype("object").fillna("__missing__"))
        cat_categories[col] = list(cat.categories)

    numeric_cols = matrix.select_dtypes(include="number").columns
    encoders = {
        "first_product_type_categories": cat_categories.get("first_product_type"),
        "acquisition_channel_categories": cat_categories.get("acquisition_channel"),
        "medians": matrix[numeric_cols].median().to_dict(),
    }
    out = CACHE_DIR / "inference_encoders.pkl"
    joblib.dump(encoders, out)
    print(
        f"Saved {out.name} — "
        f"first_product_type: {len(encoders['first_product_type_categories'] or [])} cats, "
        f"acquisition_channel: {len(encoders['acquisition_channel_categories'] or [])} cats"
    )
    return out


def export_bgnbd() -> Path:
    import joblib
    import pandas as pd
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from lifetimes.utils import calibration_and_holdout_data, summary_data_from_transaction_data

    raw = pd.read_parquet(CACHE_DIR / "orders.parquet")
    epoch = pd.Timestamp(0, tz="UTC")
    raw["order_cancelled_at"] = pd.to_datetime(
        raw["order_cancelled_at"].fillna(pd.Timestamp(0)), utc=True
    )
    active = raw[raw["order_cancelled_at"] == epoch].copy()
    active["order_created_at"] = pd.to_datetime(active["order_created_at"], utc=True)
    obs_end = pd.Timestamp(HOLDOUT_END, tz="UTC")
    active = active[active["order_created_at"] <= obs_end]
    active["monetary_value"] = (
        active["total_price"] - active["total_refunded"].fillna(0)
    ).clip(lower=0)
    tx = active[["customer_id", "order_created_at", "monetary_value"]].dropna(subset=["customer_id"])

    df_summary = summary_data_from_transaction_data(
        tx,
        customer_id_col="customer_id",
        datetime_col="order_created_at",
        monetary_value_col="monetary_value",
        observation_period_end=obs_end,
        freq="W",
    )
    df_cal = calibration_and_holdout_data(
        tx,
        customer_id_col="customer_id",
        datetime_col="order_created_at",
        calibration_period_end=pd.Timestamp(CALIBRATION_END, tz="UTC"),
        observation_period_end=obs_end,
        monetary_value_col="monetary_value",
        freq="W",
    )

    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(df_cal["frequency_cal"], df_cal["recency_cal"], df_cal["T_cal"])

    repeat = df_summary[(df_summary["frequency"] > 0) & (df_summary["monetary_value"] > 0)]
    ggf = GammaGammaFitter(penalizer_coef=0.01)
    ggf.fit(repeat["frequency"], repeat["monetary_value"])
    global_median_aov = float(repeat["monetary_value"].median())

    bundle = {
        "bgf_params": bgf.params_.to_dict(),
        "ggf_params": ggf.params_.to_dict(),
        "bgf_penalizer": 0.01,
        "ggf_penalizer": 0.01,
        "global_median_aov": global_median_aov,
        "margin_rate": MARGIN_RATE,
        "weekly_discount_rate": WEEKLY_DISCOUNT_RATE,
        "horizon_12m_weeks": PREDICTION_HORIZON_12,
        "t_2week": T_2WEEK_HORIZON,
        "t_1month": T_1MONTH_HORIZON,
    }
    out = CACHE_DIR / "clv_bgnbd_bundle.pkl"
    joblib.dump(bundle, out)
    print(f"Saved {out.name} — global median AOV €{global_median_aov:.2f}")
    return out


def export_rf() -> Path:
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import train_test_split

    df = pd.read_parquet(CACHE_DIR / "ml_feature_matrix.parquet")
    available = [c for c in FEATURE_COLS if c in df.columns]
    X_all = df[available].fillna(0)
    y_reg = df["target_revenue_12m"]
    y_cls = df["target_clv_tier"]
    train_idx, _ = train_test_split(
        df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
    )
    X_train = X_all.loc[train_idx]
    selected = _select_features(X_train, y_reg.loc[train_idx], available)
    X_train = X_train[selected]

    rf_reg = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=1,
    )
    rf_reg.fit(X_train, y_reg.loc[train_idx])
    rf_cls = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=1,
    )
    rf_cls.fit(X_train, y_cls.loc[train_idx])

    bundle = {
        "model_reg": rf_reg,
        "model_cls": rf_cls,
        "selected_features": list(selected),
        "tier_classes": list(rf_cls.classes_),
    }
    out = CACHE_DIR / "ml_clv_rf_bundle.pkl"
    joblib.dump(bundle, out)
    print(f"Saved {out.name} — {len(selected)} selected features")
    return out


def export_xgb() -> Path:
    import joblib
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier, XGBRegressor

    df = pd.read_parquet(CACHE_DIR / "ml_feature_matrix.parquet")
    available = [c for c in FEATURE_COLS if c in df.columns]
    X_all = df[available].fillna(0)
    y_reg = df["target_revenue_12m"]
    y_cls = df["target_clv_tier"]
    train_idx, _ = train_test_split(
        df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
    )
    X_train = X_all.loc[train_idx]
    le = LabelEncoder()
    y_cls_train_enc = le.fit_transform(y_cls.loc[train_idx])
    selected = _select_features(X_train, y_reg.loc[train_idx], available)
    X_train = X_train[selected]

    xgb_reg = XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        random_state=RANDOM_STATE, n_jobs=1,
    )
    xgb_reg.fit(X_train, y_reg.loc[train_idx])
    sample_weights = compute_sample_weight("balanced", y_cls_train_enc)
    xgb_cls = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        objective="multi:softprob", num_class=len(le.classes_),
        random_state=RANDOM_STATE, n_jobs=1,
    )
    xgb_cls.fit(X_train, y_cls_train_enc, sample_weight=sample_weights)

    bundle = {
        "model_reg": xgb_reg,
        "model_cls": xgb_cls,
        "selected_features": list(selected),
        "tier_classes": list(le.classes_),
        "label_encoder": le,
    }
    out = CACHE_DIR / "ml_clv_xgboost_bundle.pkl"
    joblib.dump(bundle, out)
    print(f"Saved {out.name} — {len(selected)} selected features")
    return out


def main() -> None:
    print(f"Cache dir: {CACHE_DIR}\n")
    required = [
        "ml_feature_matrix.parquet", "orders.parquet",
        "customers.parquet", "line_items.parquet",
    ]
    missing = [f for f in required if not (CACHE_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing cache files: {missing}")

    paths = [
        export_encoders(),
        export_bgnbd(),
        export_rf(),
        export_xgb(),
    ]
    print("\nAll bundles exported:")
    for p in paths:
        print(f"  {p.name}  ({p.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
