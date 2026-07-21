"""Pure step functions for the channel CLV forecast pipeline."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from channel.channel_aggregator import REQUIRED_PARQUETS, build_channel_forecast
from channel.confidence_calculator import enrich_with_confidence
from channel.horizon_scaler import add_conformal_intervals
from shared.paths import CACHE_DIR as _DEFAULT_CACHE

ENABLE_CONFORMAL = os.environ.get("ENABLE_CONFORMAL", "").lower() in ("1", "true", "yes")


def check_required_parquets(cache_dir: Path) -> bool:
    from shared import sources

    for name in REQUIRED_PARQUETS:
        if not sources.exists(cache_dir, name):
            print(
                f"WARNING: {name} not found — skipping channel forecast "
                "(first Cloud Run run?)"
            )
            return False
    return True


def load_forecast_inputs(cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from shared import sources

    # Cloud (DASH_SOURCE=bq): served from the in-memory registry populated by the
    # CLV inference step. Local: read parquet from the cache dir as before.
    df_spine = sources.read(cache_dir, "ml_feature_matrix.parquet")
    df_clv = sources.read(cache_dir, "clv_scores.parquet")
    df_rf = sources.read(cache_dir, "ml_clv_rf.parquet")
    df_xgb = sources.read(cache_dir, "ml_clv_xgboost.parquet")
    return df_spine, df_clv, df_rf, df_xgb


def aggregate_forecast(
    df_spine: pd.DataFrame,
    df_clv: pd.DataFrame,
    df_rf: pd.DataFrame,
    df_xgb: pd.DataFrame,
) -> pd.DataFrame | None:
    try:
        return build_channel_forecast(df_spine, df_clv, df_rf, df_xgb)
    except KeyError as exc:
        print(f"WARNING: Channel forecast skipped — {exc}")
        return None


def apply_conformal_intervals(
    df_result: pd.DataFrame,
    cache_dir: Path,
    df_spine: pd.DataFrame,
    df_rf: pd.DataFrame,
    df_xgb: pd.DataFrame,
) -> pd.DataFrame:
    if not ENABLE_CONFORMAL:
        print("WARNING: conformal intervals disabled (set ENABLE_CONFORMAL=1 to enable)")
        return df_result

    rf_pkl = cache_dir / "ml_clv_rf_bundle.pkl"
    xgb_pkl = cache_dir / "ml_clv_xgboost_bundle.pkl"
    if not (rf_pkl.exists() and xgb_pkl.exists()):
        print("WARNING: model bundle .pkl files not found — conformal intervals skipped")
        return df_result

    import joblib  # noqa: PLC0415

    rf_regressor = joblib.load(rf_pkl)["model_reg"]
    df_spine_reset = df_spine.reset_index()
    feat_cols = [c for c in df_spine_reset.columns if c != "customer_id"]

    if "is_test" in df_rf.columns:
        df_rf_test = df_rf[df_rf["is_test"] == True]  # noqa: E712
    else:
        df_rf_test = df_rf.iloc[int(len(df_rf) * 0.8):]

    rf_test_ids = df_rf_test.reset_index()["customer_id"]
    X_cal = df_spine_reset[df_spine_reset["customer_id"].isin(rf_test_ids)][feat_cols].values
    y_cal = df_rf_test["predicted_revenue_12m"].values
    X_new = df_spine_reset[feat_cols].values

    # Customer-grain conformal — aggregate to channel after (TODO: roll-up step)
    out = add_conformal_intervals(
        df_result, rf_regressor, X_cal, y_cal, X_new, confidence_level=0.9
    )
    return out.rename(columns={"clv_3m_lower": "clv_3m_low", "clv_3m_upper": "clv_3m_high"})


def enrich_forecast(
    df_result: pd.DataFrame,
    df_clv: pd.DataFrame,
    df_spine: pd.DataFrame,
) -> pd.DataFrame:
    try:
        return enrich_with_confidence(df_result, df_clv=df_clv, df_spine=df_spine)
    except KeyError as exc:
        print(f"WARNING: confidence enrichment skipped — {exc}")
        return df_result


def persist_forecast(df_result: pd.DataFrame, cache_dir: Path) -> Path:
    from shared import sources

    sources.write(cache_dir, "channel_forecast.parquet", df_result)
    print(f"Saved -> channel_forecast  ({df_result.shape[0]:,} rows x {df_result.shape[1]} cols)")
    return cache_dir / "channel_forecast.parquet"
