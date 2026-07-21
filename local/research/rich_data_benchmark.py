"""
Compare CLV + segmentation on Moodies (sparse behavior) vs rich external datasets.

Demonstrates that the same models gain headroom when behavioral features are
available for most customers — without replacing Moodies production metrics.

Outputs: data/temp_data/rich_data_benchmark_summary.json

Run:
    python local/research/rich_data_benchmark.py
    python local/research/rich_data_benchmark.py --skip-globo
    python local/research/rich_data_benchmark.py --globo-years 2022
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

from benchmark_loaders import (
    BEHAVIOR_FEATURES,
    load_globo_mart_orders_web,
    load_kaggle_behavior_csv,
    merge_behavior_into_features,
)
from clv_backtest import (
    RFM_FEATURES,
    build_calibration_features,
    load_channels,
    load_orders,
    run_clv_comparison,
)

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"
OUT_PATH = CACHE_DIR / "rich_data_benchmark_summary.json"
RANDOM_STATE = 42

SEGMENT_FEATURES_RFM = [
    "recency_days", "frequency", "monetary", "avg_order_value", "discount_rate",
]
SEGMENT_FEATURES_FULL = SEGMENT_FEATURES_RFM + BEHAVIOR_FEATURES


def _behavior_as_of(
    web_events: pd.DataFrame,
    customer_col: str,
    session_col: str,
    calibration_end: pd.Timestamp,
    *,
    time_col: str = "event_time",
    event_col: str | None = None,
    pages_col: str | None = None,
    duration_col: str | None = None,
    converted_col: str | None = None,
    cart_flag_col: str | None = None,
    view_flag_col: str | None = None,
) -> pd.DataFrame:
    """Session-level behavior aggregated per customer, events <= calibration_end."""
    ev = web_events[web_events[time_col] <= calibration_end].copy()
    ev["customer_id"] = ev[customer_col].astype(str)

    if event_col:
        ev["is_cart"] = ev[event_col].astype(str).eq("cart")
        ev["is_view"] = ev[event_col].astype(str).eq("view")
        ev["converted"] = ev[event_col].astype(str).eq("purchase")
        agg = ev.groupby(["customer_id", session_col]).agg(
            pages=(event_col, "count"),
            converted=("converted", "any"),
            had_cart=("is_cart", "any"),
            had_view=("is_view", "any"),
        )
        agg["duration"] = agg["pages"] * 30
    else:
        agg = ev.groupby(["customer_id", session_col]).agg(
            pages=(pages_col, "max"),
            duration=(duration_col, "max"),
            converted=(converted_col, "max"),
            had_cart=(cart_flag_col, "any"),
            had_view=(view_flag_col, "any"),
        )

    sess = agg.reset_index()
    return sess.groupby("customer_id").agg(
        ga4_session_count=(session_col, "nunique"),
        ga4_conversion_rate=("converted", "mean"),
        avg_pages_per_session=("pages", "mean"),
        avg_time_on_site_seconds=("duration", "mean"),
        view_item_rate=("had_view", "mean"),
        add_to_cart_rate=("had_cart", "mean"),
    )


def _segmentation_silhouette(
    feat: pd.DataFrame,
    feature_cols: list[str],
    k: int = 3,
    max_n: int = 8000,
) -> dict:
    cols = [c for c in feature_cols if c in feat.columns]
    df = feat[cols].dropna()
    if len(df) < k + 5:
        return {"n": len(df), "k": k, "silhouette": None, "features": cols}
    if len(df) > max_n:
        df = df.sample(max_n, random_state=RANDOM_STATE)
    x = MinMaxScaler().fit_transform(df)
    labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(x)
    sil = float(silhouette_score(x, labels))
    return {"n": int(len(df)), "k": k, "silhouette": round(sil, 4), "features": cols}


def _moodies_sparse_behavior() -> pd.DataFrame | None:
    path = CACHE_DIR / "enriched.parquet"
    if not path.exists():
        return None
    enr = pd.read_parquet(path)
    if "customer_id" not in enr.columns:
        enr = enr.reset_index()
    enr["customer_id"] = enr["customer_id"].astype(str).str.split("/").str[-1]
    cols = [c for c in BEHAVIOR_FEATURES if c in enr.columns]
    if not cols:
        return None
    return enr.set_index("customer_id")[cols]


def run_moodies() -> dict:
    orders = load_orders()
    channels = load_channels()
    rfm_only = run_clv_comparison(orders, channels, feature_cols=RFM_FEATURES)

    behavior = _moodies_sparse_behavior()
    feat = build_calibration_features(orders)
    behavior_cov = 0.0
    if behavior is not None:
        feat, behavior_cov = merge_behavior_into_features(feat, behavior)
        ml_cols = RFM_FEATURES + [c for c in BEHAVIOR_FEATURES if c in feat.columns]
        rfm_behavior = run_clv_comparison(
            orders, channels, feature_cols=ml_cols, include_ml=True,
            extra_features=behavior,
        )
    else:
        rfm_behavior = None

    seg_rfm = _segmentation_silhouette(feat, SEGMENT_FEATURES_RFM)
    if behavior is not None and "ga4_session_count" in feat.columns:
        linked = feat[feat["ga4_session_count"] > 0]
        seg_full = _segmentation_silhouette(linked, SEGMENT_FEATURES_FULL)
    else:
        seg_full = {"n": 0, "silhouette": None}

    return {
        "dataset": "Moodies (production cache)",
        "behavior_coverage": round(behavior_cov, 4),
        "clv_rfm_only": rfm_only,
        "clv_rfm_plus_behavior": rfm_behavior,
        "segmentation": {
            "rfm_only": seg_rfm,
            "rfm_plus_behavior_linked": seg_full,
        },
    }


def run_globo(years: tuple[int, ...] = (2022, 2023), max_rows: int | None = 50_000) -> dict:
    orders, channels, behavior_alltime = load_globo_mart_orders_web(
        years=years, max_rows_per_partition=max_rows
    )
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)

    cal_end = pd.Timestamp(f"{min(years)}-12-31", tz="UTC")
    hold_start = pd.Timestamp(f"{max(years)}-01-01", tz="UTC")
    hold_end = pd.Timestamp(f"{max(years)}-12-31", tz="UTC") + pd.Timedelta(days=1)

    if max(years) <= min(years):
        hold_start = cal_end + pd.Timedelta(days=1)
        hold_end = hold_start + pd.DateOffset(months=6)

    feat = build_calibration_features(orders, cal_end)
    feat, cov = merge_behavior_into_features(feat, behavior_alltime)

    rfm_only = run_clv_comparison(
        orders, channels, cal_end, hold_start, hold_end, RFM_FEATURES
    )
    ml_cols = RFM_FEATURES + BEHAVIOR_FEATURES
    rfm_behavior = run_clv_comparison(
        orders, channels, cal_end, hold_start, hold_end, ml_cols,
        extra_features=behavior_alltime,
    )

    return {
        "dataset": "Globo-Mart (Hugging Face)",
        "years": list(years),
        "calibration_end": str(cal_end.date()),
        "holdout": f"{hold_start.date()} -> {hold_end.date()}",
        "behavior_coverage": round(cov, 4),
        "clv_rfm_only": rfm_only,
        "clv_rfm_plus_behavior": rfm_behavior,
        "segmentation": {
            "rfm_only": _segmentation_silhouette(feat, SEGMENT_FEATURES_RFM),
            "rfm_plus_behavior": _segmentation_silhouette(feat, SEGMENT_FEATURES_FULL),
        },
    }


def run_kaggle() -> dict | None:
    try:
        cal_end = pd.Timestamp("2019-10-31", tz="UTC")
        hold_start = pd.Timestamp("2019-11-01", tz="UTC")
        hold_end = pd.Timestamp("2019-12-01", tz="UTC")
        orders, channels, behavior = load_kaggle_behavior_csv(
            behavior_as_of=cal_end,
        )
    except FileNotFoundError as exc:
        return {"skipped": True, "reason": str(exc)}

    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)

    feat = build_calibration_features(orders, cal_end)
    feat, cov = merge_behavior_into_features(feat, behavior)

    return {
        "dataset": "Kaggle eCommerce behavior (mkechinov)",
        "calibration_end": str(cal_end.date()),
        "holdout": f"{hold_start.date()} -> {hold_end.date()}",
        "behavior_coverage": round(cov, 4),
        "clv_rfm_only": run_clv_comparison(
            orders, channels, cal_end, hold_start, hold_end, RFM_FEATURES
        ),
        "clv_rfm_plus_behavior": run_clv_comparison(
            orders, channels, cal_end, hold_start, hold_end,
            RFM_FEATURES + BEHAVIOR_FEATURES,
            extra_features=behavior,
        ),
        "segmentation": {
            "rfm_only": _segmentation_silhouette(feat, SEGMENT_FEATURES_RFM),
            "rfm_plus_behavior": _segmentation_silhouette(feat, SEGMENT_FEATURES_FULL),
        },
    }


def _delta_table(summary: dict) -> list[dict]:
    """RF vs XGB MAE improvement when adding behavior features."""
    rows = []
    for key in ("moodies", "globo_mart", "kaggle"):
        block = summary.get(key)
        if not block or block.get("skipped"):
            continue
        base = block.get("clv_rfm_only", {}).get("models", {})
        rich = block.get("clv_rfm_plus_behavior", {}).get("models", {})
        for model in ("Random Forest", "XGBoost"):
            if model not in base or model not in rich:
                continue
            mae0 = base[model]["MAE (EUR)"]
            mae1 = rich[model]["MAE (EUR)"]
            r0 = base[model]["Pearson r"]
            r1 = rich[model]["Pearson r"]
            rows.append({
                "dataset": block.get("dataset", key),
                "model": model,
                "behavior_coverage": block.get("behavior_coverage"),
                "mae_rfm_only": mae0,
                "mae_rfm_behavior": mae1,
                "mae_delta_pct": round(100 * (mae0 - mae1) / mae0, 1) if mae0 else None,
                "r_rfm_only": r0,
                "r_rfm_behavior": r1,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Rich-data CLV/segmentation benchmark")
    parser.add_argument("--skip-globo", action="store_true")
    parser.add_argument("--skip-kaggle", action="store_true")
    parser.add_argument("--globo-years", default="2022,2023")
    args = parser.parse_args()

    years = tuple(int(y) for y in args.globo_years.split(","))

    print("=== Moodies baseline ===")
    moodies = run_moodies()
    print(f"  behavior coverage: {moodies['behavior_coverage']:.1%}")
    print(f"  RF MAE (RFM only): {moodies['clv_rfm_only']['models']['Random Forest']['MAE (EUR)']}")

    summary: dict = {
        "purpose": (
            "Illustrative comparison: same leak-free CLV protocol on Moodies vs "
            "datasets with near-complete customer–behavior linkage. External results "
            "do not replace Moodies production metrics."
        ),
        "moodies": moodies,
    }

    if not args.skip_globo:
        print("\n=== Globo-Mart ===")
        try:
            globo = run_globo(years=years)
            summary["globo_mart"] = globo
            print(f"  N={globo['clv_rfm_only']['n_customers']:,}, "
                  f"coverage={globo['behavior_coverage']:.1%}")
            b = globo["clv_rfm_only"]["models"]["Random Forest"]["MAE (EUR)"]
            a = globo["clv_rfm_plus_behavior"]["models"]["Random Forest"]["MAE (EUR)"]
            print(f"  RF MAE: RFM {b} -> RFM+behavior {a}")
        except Exception as exc:
            summary["globo_mart"] = {"skipped": True, "reason": str(exc)}
            print(f"  SKIP: {exc}")

    if not args.skip_kaggle:
        print("\n=== Kaggle ===")
        kaggle = run_kaggle()
        summary["kaggle"] = kaggle
        if kaggle and kaggle.get("skipped"):
            print(f"  SKIP: {kaggle['reason'][:120]}...")
        elif kaggle:
            print(f"  N={kaggle['clv_rfm_only']['n_customers']:,}, "
                  f"coverage={kaggle['behavior_coverage']:.1%}")

    summary["ml_behavior_lift"] = _delta_table(summary)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")
    print("\n=== ML lift from behavior features (MAE) ===")
    for row in summary["ml_behavior_lift"]:
        d = row["mae_delta_pct"]
        sign = "better" if d and d > 0 else "worse"
        print(f"  {row['dataset']}: {row['model']} "
              f"{row['mae_rfm_only']} -> {row['mae_rfm_behavior']} EUR "
              f"({d}% {sign}, cov={row['behavior_coverage']:.1%})")


if __name__ == "__main__":
    main()
