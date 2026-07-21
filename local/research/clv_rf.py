import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.metrics import mean_absolute_error, mean_squared_error, classification_report

    return (
        Path,
        RandomForestClassifier,
        RandomForestRegressor,
        classification_report,
        mean_absolute_error,
        mean_squared_error,
        np,
        pd,
        plt,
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
    return CACHE_DIR, FEATURE_COLS, RANDOM_STATE


@app.cell
def _(CACHE_DIR, FEATURE_COLS, RANDOM_STATE, pd):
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
    y_cls_train = y_cls.loc[train_idx]
    y_cls_test  = y_cls.loc[test_idx]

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
    print(f"\nSelected features (sorted by |r| with target):")
    for _f in sorted(selected_features, key=lambda f: _corr_target.get(f, 0), reverse=True):
        print(f"  {_f:<35}  r={_corr_target[_f]:.4f}")

    return (
        X_test,
        X_train,
        selected_features,
        test_idx,
        df,
        y_cls_test,
        y_cls_train,
        y_reg_test,
        y_reg_train,
    )


@app.cell
def _(
    RANDOM_STATE,
    RandomForestRegressor,
    X_test,
    X_train,
    mean_absolute_error,
    mean_squared_error,
    np,
    y_reg_test,
    y_reg_train,
):
    rf_reg = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=1,  # Cloud Run: 1 CPU constraint
    )
    rf_reg.fit(X_train, y_reg_train)

    pred_test = rf_reg.predict(X_test)
    rf_reg_mae  = float(mean_absolute_error(y_reg_test, pred_test))
    rf_reg_rmse = float(np.sqrt(mean_squared_error(y_reg_test, pred_test)))

    print(f"=== RF Regressor (test set) ===")
    print(f"  MAE : €{rf_reg_mae:.2f}")
    print(f"  RMSE: €{rf_reg_rmse:.2f}")
    return rf_reg, rf_reg_mae, rf_reg_rmse


@app.cell
def _(
    RANDOM_STATE,
    RandomForestClassifier,
    X_test,
    X_train,
    classification_report,
    y_cls_test,
    y_cls_train,
):
    rf_cls = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rf_cls.fit(X_train, y_cls_train)

    pred_cls = rf_cls.predict(X_test)
    print(f"=== RF Classifier (test set) ===")
    print(classification_report(y_cls_test, pred_cls))
    return (rf_cls,)


@app.cell
def _(selected_features, np, plt, rf_reg):
    # Feature importance plot
    importances = rf_reg.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    feat_names = [selected_features[i] for i in indices]
    feat_vals  = [importances[i] for i in indices]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(feat_names[::-1], feat_vals[::-1], color="steelblue", alpha=0.8)
    ax.set_xlabel("Mean Impurity Decrease")
    ax.set_title("RF Regressor — Top 15 Feature Importances")
    plt.tight_layout()
    fig_rf_importance = fig
    return (fig_rf_importance,)


@app.cell
def _(CACHE_DIR, selected_features, test_idx, df, pd, rf_cls, rf_reg):
    # Score all customers; flag which rows were held out during training
    X_all = df[selected_features].fillna(0)
    pred_rev  = pd.Series(rf_reg.predict(X_all), index=df.index, name="predicted_revenue_12m")
    pred_tier = pd.Series(rf_cls.predict(X_all), index=df.index, name="predicted_clv_tier")
    proba     = rf_cls.predict_proba(X_all)
    classes   = rf_cls.classes_

    df_rf_out = pd.DataFrame({
        "predicted_revenue_12m": pred_rev.clip(lower=0),
        "predicted_clv_tier":    pred_tier,
        "clv_tier_proba_high":   proba[:, list(classes).index("High")],
        "clv_tier_proba_medium": proba[:, list(classes).index("Medium")],
        "clv_tier_proba_low":    proba[:, list(classes).index("Low")],
        "is_test":               df.index.isin(test_idx),
    }, index=df.index)
    df_rf_out.index.name = "customer_id"

    out_path = CACHE_DIR / "ml_clv_rf.parquet"
    df_rf_out.to_parquet(out_path)
    print(f"Saved ml_clv_rf.parquet — {df_rf_out.shape}")
    return


@app.cell
def _(CACHE_DIR, rf_cls, rf_reg, selected_features):
    # ── Inference bundle for BQ-native cloud scoring ──────────────────────────
    # The cloud loads this pickle and calls .predict() on fresh BigQuery features
    # (see shared/clv_inference.py) — no parquet score transfer, no retraining.
    # selected_features is persisted so the cloud builds the exact same vector.
    import joblib as _joblib

    _bundle = {
        "model_reg": rf_reg,
        "model_cls": rf_cls,
        "selected_features": list(selected_features),
        "tier_classes": list(rf_cls.classes_),
    }
    _joblib.dump(_bundle, CACHE_DIR / "ml_clv_rf_bundle.pkl")
    print(f"Saved ml_clv_rf_bundle.pkl — {len(selected_features)} selected features")
    return


if __name__ == "__main__":
    app.run()
