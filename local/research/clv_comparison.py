import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    return Path, pd, np, plt, mean_absolute_error, mean_squared_error


@app.cell
def _(Path, pd):
    CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"
    HOLDOUT_START = pd.Timestamp("2024-10-01", tz="UTC")
    HOLDOUT_END   = pd.Timestamp("2025-04-01", tz="UTC")  # exclusive upper bound — matches clv_feature_matrix.py
    CALIBRATION_END = pd.Timestamp("2024-09-30", tz="UTC")
    return CACHE_DIR, HOLDOUT_START, HOLDOUT_END, CALIBRATION_END


@app.cell
def _(CACHE_DIR, CALIBRATION_END, pd):
    # Load ground truth from feature matrix.
    # Use the ML test-set indices (is_test flag written by clv_rf.py) so the
    # comparison population exactly matches what the models were evaluated on.
    # Falls back to time-based split if the parquet pre-dates this change.
    _df_fm = pd.read_parquet(CACHE_DIR / "ml_feature_matrix.parquet")
    _rf_meta = pd.read_parquet(CACHE_DIR / "ml_clv_rf.parquet")
    if "is_test" in _rf_meta.columns:
        _test_ids = _rf_meta[_rf_meta["is_test"]].index
        df_actual = _df_fm.loc[_df_fm.index.isin(_test_ids), ["target_revenue_12m"]].copy()
        print(f"Test-set customers (stratified 80/20): {len(df_actual):,}")
    else:
        _test_mask = _df_fm["first_order_date"] > CALIBRATION_END
        df_actual = _df_fm.loc[_test_mask, ["target_revenue_12m"]].copy()
        print(f"Test-set customers (time-based fallback): {len(df_actual):,}")
    return (df_actual,)


@app.cell
def _(CACHE_DIR, pd):
    # Load BG/NBD predictions — strip GID prefix from index
    _df_bgnbd_raw = pd.read_parquet(CACHE_DIR / "clv_scores.parquet")
    _df_bgnbd_raw.index = _df_bgnbd_raw.index.str.split("/").str[-1]
    _df_bgnbd_raw.index.name = "customer_id"
    # clv_12m is in euros with assumed margin — back-convert to revenue
    BGNBD_MARGIN = 0.40
    df_bgnbd = _df_bgnbd_raw[["clv_12m"]].rename(columns={"clv_12m": "pred_bgnbd"})
    df_bgnbd["pred_bgnbd"] = df_bgnbd["pred_bgnbd"] / BGNBD_MARGIN
    print(f"BG/NBD loaded: {len(df_bgnbd):,} customers")
    return (df_bgnbd,)


@app.cell
def _(CACHE_DIR, pd):
    # Filter to test-set rows so in-sample train predictions don't bias ML metrics
    _rf_raw  = pd.read_parquet(CACHE_DIR / "ml_clv_rf.parquet")
    _xgb_raw = pd.read_parquet(CACHE_DIR / "ml_clv_xgboost.parquet")
    _rf_rows  = _rf_raw[_rf_raw["is_test"]]  if "is_test" in _rf_raw.columns  else _rf_raw
    _xgb_rows = _xgb_raw[_xgb_raw["is_test"]] if "is_test" in _xgb_raw.columns else _xgb_raw
    df_rf  = _rf_rows[["predicted_revenue_12m"]].rename(columns={"predicted_revenue_12m": "pred_rf"})
    df_xgb = _xgb_rows[["predicted_revenue_12m"]].rename(columns={"predicted_revenue_12m": "pred_xgb"})
    print(f"RF test rows: {len(df_rf):,}  |  XGBoost test rows: {len(df_xgb):,}")
    return df_rf, df_xgb


@app.cell
def _(CACHE_DIR, df_actual, df_bgnbd, df_rf, df_xgb, mean_absolute_error, mean_squared_error, np, pd):
    # Join all predictions to test-set actuals
    df_cmp = df_actual.join(df_bgnbd, how="left").join(df_rf, how="left").join(df_xgb, how="left")

    # Historical cohort model: AOV x expected repeats per acquisition channel,
    # learned leak-free from pre-calibration customers (see cohort_model.py).
    # Falls back to the test-set global mean only if cohort_scores.parquet is absent.
    _cohort_path = CACHE_DIR / "cohort_scores.parquet"
    if _cohort_path.exists():
        _df_cohort = pd.read_parquet(_cohort_path)["pred_cohort"]
        df_cmp = df_cmp.join(_df_cohort, how="left")
        df_cmp["pred_cohort"] = df_cmp["pred_cohort"].fillna(
            float(df_actual["target_revenue_12m"].mean())
        )
        print("Cohort model: loaded cohort_scores.parquet")
    else:
        df_cmp["pred_cohort"] = float(df_actual["target_revenue_12m"].mean())
        print("Cohort model: cohort_scores.parquet absent — using global-mean fallback. "
              "Run cohort_model.py to enable the proper historical cohort model.")

    _actuals = df_cmp["target_revenue_12m"]
    results = {}
    for _name, _col in [
        ("Historical Cohort", "pred_cohort"),
        ("BG/NBD + Gamma-Gamma", "pred_bgnbd"),
        ("Random Forest", "pred_rf"),
        ("XGBoost", "pred_xgb"),
    ]:
        _preds = df_cmp[_col].fillna(0)
        results[_name] = {
            "MAE (EUR)":   round(float(mean_absolute_error(_actuals, _preds)), 2),
            "RMSE (EUR)":  round(float(np.sqrt(mean_squared_error(_actuals, _preds))), 2),
            "Pearson r": round(float(np.corrcoef(_actuals, _preds)[0, 1]), 4),
        }

    df_results = pd.DataFrame(results).T
    print("=== Quantitative Model Comparison (test set) ===")
    print(df_results.to_string())
    return df_cmp, df_results, results


@app.cell
def _(df_results, plt):
    # Bar chart: MAE and RMSE comparison
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4))

    _models = df_results.index.tolist()
    _mae    = df_results["MAE (EUR)"].tolist()
    _rmse   = df_results["RMSE (EUR)"].tolist()

    _axes[0].bar(_models, _mae, color=["#8ecae6", "#219ebc", "#023047", "#ffb703"], alpha=0.85)
    _axes[0].set_title("MAE by Model (EUR)")
    _axes[0].set_ylabel("MAE (EUR)")
    _axes[0].tick_params(axis="x", rotation=20)

    _axes[1].bar(_models, _rmse, color=["#8ecae6", "#219ebc", "#023047", "#ffb703"], alpha=0.85)
    _axes[1].set_title("RMSE by Model (EUR)")
    _axes[1].set_ylabel("RMSE (EUR)")
    _axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig_comparison = _fig
    return (fig_comparison,)


@app.cell
def _(CACHE_DIR, df_cmp, plt, np, pd):
    # Triple Whale cross-check (only runs if tw_clv.parquet exists)
    _tw_path = CACHE_DIR / "tw_clv.parquet"
    if not _tw_path.exists():
        print("tw_clv.parquet not found — skipping Triple Whale cross-check")
        print("Populate tw_clv.parquet first to enable this section.")
    else:
        _df_tw = pd.read_parquet(_tw_path)[["ltv_12m"]].rename(columns={"ltv_12m": "tw_ltv_12m"})
        _df_tw_cmp = df_cmp.join(_df_tw, how="inner")
        print(f"Customers with TW match: {len(_df_tw_cmp):,}")

        _fig, _axes = plt.subplots(1, 3, figsize=(15, 4))
        for _ax, (_model_col, _label) in zip(
            _axes,
            [("pred_bgnbd", "BG/NBD"), ("pred_rf", "Random Forest"), ("pred_xgb", "XGBoost")],
        ):
            _x = _df_tw_cmp["tw_ltv_12m"].clip(upper=_df_tw_cmp["tw_ltv_12m"].quantile(0.99))
            _y = _df_tw_cmp[_model_col].fillna(0).clip(upper=_x.max())
            _r = float(np.corrcoef(_x, _y)[0, 1])
            _bias = float((_y - _x).mean())
            _ax.scatter(_x, _y, alpha=0.2, s=5, color="steelblue")
            _lim = max(_x.max(), _y.max())
            _ax.plot([0, _lim], [0, _lim], "r--", linewidth=1, label="Perfect")
            _ax.set_xlabel("TW LTV 12m (EUR)")
            _ax.set_ylabel(f"{_label} Predicted (EUR)")
            _ax.set_title(f"{_label}\nr={_r:.3f}  bias={_bias:+.0f}EUR")
            _ax.legend(fontsize=8)
        plt.tight_layout()
        plt.show()


@app.cell
def _(df_results):
    # Final recommendation print-out
    _best_mae_model = df_results["MAE (EUR)"].idxmin()
    _best_r_model   = df_results["Pearson r"].idxmax()

    print("\n=== RECOMMENDATION ===")
    print(f"  Best MAE     : {_best_mae_model}  ({df_results.loc[_best_mae_model, 'MAE (EUR)']:.2f} EUR)")
    print(f"  Best Pearson r: {_best_r_model}  (r={df_results.loc[_best_r_model, 'Pearson r']:.4f})")
    print()
    print("5 Contextual Criteria (score manually after reviewing results):")
    print("  [ ] Non-contractual fitness -- does the model handle churn implicitly?")
    print("  [ ] Minimum data requirement -- robust with <1,000 repeat buyers?")
    print("  [ ] Interpretability -- can the marketing team understand why a customer scored High?")
    print("  [ ] One-time buyer handling -- does it assign meaningful CLV to frequency=0 customers?")
    print("  [ ] Stability across cohorts -- consistent predictions for recent vs older cohorts?")


if __name__ == "__main__":
    app.run()
