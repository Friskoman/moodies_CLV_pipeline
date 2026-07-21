"""channel_forecast.py — ChannelForecastPipeline orchestrator.

Called from pipeline.py after build_features(). Returns None gracefully if
any upstream parquet is absent (first Cloud Run run scenario per D-11).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from channel.channel_forecast_steps import (
    aggregate_forecast,
    apply_conformal_intervals,
    check_required_parquets,
    enrich_forecast,
    load_forecast_inputs,
    persist_forecast,
)
from shared.paths import CACHE_DIR


def _join_new_customer_projections(
    df_result: pd.DataFrame, cache_dir: Path = CACHE_DIR
) -> pd.DataFrame:
    """Join LONG new_customer_projections onto WIDE forecast (D-09/D-10)."""
    from shared import sources

    if not sources.exists(cache_dir, "new_customer_projections.parquet"):
        print("WARNING: new_customer_projections absent — projector join skipped")
        return df_result

    df_proj = sources.read(cache_dir, "new_customer_projections.parquet")
    wide = df_proj.pivot(
        index="channel_name",
        columns="horizon",
        values=["projected_new_customers", "ci_low", "ci_high"],
    )
    wide.columns = [
        (
            f"new_customers_{h}" if v == "projected_new_customers"
            else f"new_customers_{h}_ci_low" if v == "ci_low"
            else f"new_customers_{h}_ci_high"
        )
        for v, h in wide.columns
    ]
    trend = df_proj.groupby("channel_name")[["trend_direction", "trend_basis"]].first()
    projector_wide = wide.join(trend).reset_index()

    from channel.confidence_calculator import CHANNEL_CODE_TO_NAME

    result = df_result.copy()
    if "channel_name" not in result.columns:
        result["channel_name"] = result["acquisition_channel"].astype(int).map(
            CHANNEL_CODE_TO_NAME
        )
    result = result.merge(projector_wide, on="channel_name", how="left")
    print(f"Projector join complete — {df_proj.shape[0]} projection rows pivoted/merged")
    return result


class ChannelForecastPipeline:
    """Orchestrates the channel-level CLV forecast pipeline."""

    def __init__(self, cache_dir: Path | None = None, bq=None):
        self._cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
        self._bq = bq

    def run(self) -> pd.DataFrame | None:
        cache_dir = self._cache_dir
        if not check_required_parquets(cache_dir):
            return None

        print("\n[Step 1] Loading parquets")
        df_spine, df_clv, df_rf, df_xgb = load_forecast_inputs(cache_dir)

        print("\n[Step 2] Building channel aggregation")
        df_result = aggregate_forecast(df_spine, df_clv, df_rf, df_xgb)
        if df_result is None:
            return None

        print("\n[Step 3] Conformal intervals (optional)")
        df_result = apply_conformal_intervals(df_result, cache_dir, df_spine, df_rf, df_xgb)

        print("\n[Step 4] Confidence enrichment")
        df_result = enrich_forecast(df_result, df_clv, df_spine)

        print("\n[Step 5] New-customer projections join")
        df_result = _join_new_customer_projections(df_result, cache_dir=cache_dir)

        print("\n[Step 6] Triple Whale validation")
        try:
            from channel.tw_validator import enrich_with_tw_benchmark
            df_result = enrich_with_tw_benchmark(df_result)
        except Exception as exc:
            print(f"WARNING: TW validation skipped — {exc}")
            for col, default in [
                ("tw_fetch_status", "unavailable"),
                ("tw_ltv_benchmark", None),
                ("tw_vs_model_delta_pct", None),
            ]:
                if col not in df_result.columns:
                    df_result[col] = default

        print("\n[Step 7] Persist channel_forecast.parquet")
        persist_forecast(df_result, cache_dir)
        return df_result


if __name__ == "__main__":
    pipeline = ChannelForecastPipeline()
    result = pipeline.run()
    if result is not None:
        print(f"\nChannel forecast complete: {result.shape[0]} rows x {result.shape[1]} cols")
        print(result.head())
    else:
        print("\nChannel forecast skipped (missing upstream parquets or aggregation error).")
