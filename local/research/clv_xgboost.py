import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from xgboost import XGBRegressor, XGBClassifier
    from sklearn.metrics import mean_absolute_error, mean_squared_error, classification_report
    from sklearn.preprocessing import LabelEncoder
    from sklearn.utils.class_weight import compute_sample_weight
    import shap
    return (
        Path, pd, np, plt,
        XGBRegressor, XGBClassifier,
        mean_absolute_error, mean_squared_error, classification_report,
        LabelEncoder, compute_sample_weight, shap,
    )


@app.cell
def _(Path):
    CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"
    RANDOM_STATE = 42

    # Candidate feature columns — final set narrowed by correlation-based
    # selection computed on training data only (inside the data-prep cell).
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

    return CACHE_DIR, RANDOM_STATE, FEATURE_COLS


@app.cell
def _(CACHE_DIR, FEATURE_COLS, RANDOM_STATE, LabelEncoder, pd):
    from sklearn.model_selection import train_test_split

    df = pd.read_parquet(CACHE_DIR / "ml_feature_matrix.parquet")

    available_features = [c for c in FEATURE_COLS if c in df.columns]
    missing_features   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_features:
        print(f"WARNING: missing feature columns (skipped): {missing_features}")

    _X_all = df[available_features].fillna(0)
    y_reg = df["target_revenue_12m"]
    y_cls = df["target_clv_tier"]

    # Stratified 80/20 split — preserves tier proportions in both sets
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
    )

    X_train = _X_all.loc[train_idx]
    X_test  = _X_all.loc[test_idx]
    y_reg_train = y_reg.loc[train_idx]
    y_reg_test  = y_reg.loc[test_idx]

    # XGBoost needs integer labels — fit encoder on training labels only
    le = LabelEncoder()
    y_cls_train_enc = le.fit_transform(y_cls.loc[train_idx])
    y_cls_test_enc  = le.transform(y_cls.loc[test_idx])
    TIER_CLASSES = list(le.classes_)

    # ── Feature selection on training data only (no test-set leakage) ────────
    # Step 1: drop features with near-zero correlation with the target
    _corr_target = X_train.corrwith(y_reg_train).abs()
    _feat_pool   = _corr_target[_corr_target >= 0.03].index.tolist()

    # Step 2: from each highly collinear pair, drop the weaker predictor
    _feat_corr = X_train[_feat_pool].corr().abs()
    _to_drop: set = set()
    for _i in range(len(_feat_pool)):
        for _j in range(_i + 1, len(_feat_pool)):
            _fi, _fj = _feat_pool[_i], _feat_pool[_j]
            if _fi not in _to_drop and _fj not in _to_drop:
                if _feat_corr.loc[_fi, _fj] > 0.85:
                    _drop = _fj if _corr_target[_fi] >= _corr_target[_fj] else _fi
                    _to_drop.add(_drop)

    selected_features = [f for f in _feat_pool if f not in _to_drop]
    X_train = X_train[selected_features]
    X_test  = X_test[selected_features]

    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}  (80 / 20 stratified)")
    print(f"Features: {len(available_features)} candidates "
          f"→ {len(selected_features)} selected "
          f"(dropped low-r: {len(available_features) - len(_feat_pool)}, "
          f"multicollinear: {len(_to_drop)})")
    print(f"Tier label encoding: {dict(zip(TIER_CLASSES, le.transform(TIER_CLASSES)))}")

    return (
        df, X_train, X_test, y_reg_train, y_reg_test,
        y_cls_train_enc, y_cls_test_enc, TIER_CLASSES, le,
        available_features, selected_features, test_idx,
    )


@app.cell
def _(
    RANDOM_STATE, XGBRegressor,
    X_train, X_test, y_reg_train, y_reg_test,
    mean_absolute_error, mean_squared_error, np,
):
    xgb_reg = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    xgb_reg.fit(X_train, y_reg_train, eval_set=[(X_test, y_reg_test)], verbose=False)

    _pred = xgb_reg.predict(X_test)
    xgb_reg_mae  = float(mean_absolute_error(y_reg_test, _pred))
    xgb_reg_rmse = float(np.sqrt(mean_squared_error(y_reg_test, _pred)))

    print(f"=== XGBoost Regressor ===")
    print(f"  MAE : €{xgb_reg_mae:.2f}")
    print(f"  RMSE: €{xgb_reg_rmse:.2f}")
    return xgb_reg, xgb_reg_mae, xgb_reg_rmse


@app.cell
def _(
    RANDOM_STATE, XGBClassifier, TIER_CLASSES,
    X_train, X_test, y_cls_train_enc, y_cls_test_enc,
    classification_report, compute_sample_weight,
):
    _sample_weights = compute_sample_weight("balanced", y_cls_train_enc)

    xgb_cls = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        objective="multi:softprob",
        num_class=len(TIER_CLASSES),
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    xgb_cls.fit(
        X_train, y_cls_train_enc,
        sample_weight=_sample_weights,
        eval_set=[(X_test, y_cls_test_enc)], verbose=False,
    )

    _pred_cls = xgb_cls.predict(X_test)
    print(f"=== XGBoost Classifier ===")
    print(classification_report(y_cls_test_enc, _pred_cls, target_names=TIER_CLASSES))
    return (xgb_cls,)


@app.cell
def _(xgb_reg, X_train, selected_features, shap, plt):
    _explainer = shap.TreeExplainer(xgb_reg)
    _shap_sample = X_train.sample(min(500, len(X_train)), random_state=42)
    _shap_values = _explainer.shap_values(_shap_sample)

    _fig, _ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        _shap_values, _shap_sample,
        feature_names=selected_features,
        max_display=15,
        show=False,
    )
    plt.title("XGBoost CLV Regressor — SHAP Feature Importance")
    plt.tight_layout()
    fig_shap = _fig
    return (fig_shap,)


@app.cell
def _(df, xgb_reg, xgb_cls, selected_features, test_idx, TIER_CLASSES, le, pd, CACHE_DIR):
    # Score all customers; flag which rows were held out during training
    _X_all = df[selected_features].fillna(0)
    _pred_rev  = pd.Series(xgb_reg.predict(_X_all), index=df.index, name="predicted_revenue_12m")
    _pred_enc  = xgb_cls.predict(_X_all)
    _pred_tier = pd.Series(le.inverse_transform(_pred_enc), index=df.index, name="predicted_clv_tier")
    _proba     = xgb_cls.predict_proba(_X_all)

    # TIER_CLASSES is alphabetical (LabelEncoder sorts): ["High", "Low", "Medium"]
    # _proba columns follow the same order (XGBoost preserves LabelEncoder int order)
    df_xgb_out = pd.DataFrame({
        "predicted_revenue_12m": _pred_rev.clip(lower=0),
        "predicted_clv_tier":    _pred_tier,
        "clv_tier_proba_high":   _proba[:, TIER_CLASSES.index("High")],
        "clv_tier_proba_medium": _proba[:, TIER_CLASSES.index("Medium")],
        "clv_tier_proba_low":    _proba[:, TIER_CLASSES.index("Low")],
        "is_test":               df.index.isin(test_idx),
    }, index=df.index)
    df_xgb_out.index.name = "customer_id"

    _out = CACHE_DIR / "ml_clv_xgboost.parquet"
    df_xgb_out.to_parquet(_out)
    print(f"Saved ml_clv_xgboost.parquet — {df_xgb_out.shape}")
    return (df_xgb_out,)


@app.cell
def _(CACHE_DIR, TIER_CLASSES, le, selected_features, xgb_cls, xgb_reg):
    # ── Inference bundle for BQ-native cloud scoring ──────────────────────────
    # The cloud loads this pickle and calls .predict() on fresh BigQuery features
    # (see shared/clv_inference.py). label_encoder is persisted so the int-coded
    # tier predictions map back to the same "High"/"Medium"/"Low" labels.
    import joblib as _joblib

    _bundle = {
        "model_reg": xgb_reg,
        "model_cls": xgb_cls,
        "selected_features": list(selected_features),
        "tier_classes": list(TIER_CLASSES),
        "label_encoder": le,
    }
    _joblib.dump(_bundle, CACHE_DIR / "ml_clv_xgboost_bundle.pkl")
    print(f"Saved ml_clv_xgboost_bundle.pkl — {len(selected_features)} selected features")
    return


if __name__ == "__main__":
    app.run()
