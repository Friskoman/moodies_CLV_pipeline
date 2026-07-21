"""Wave 5 — Moodies-CLV Synthetic Training Set v1.0.

Closes PAPER-WRITING-PLAN.md Wave 5 / DV5: does synthetic augmentation of the
sparse repeat-buyer minority improve RF/XGBoost CLV prediction, compared to
training on real data only?

Reuses the exact leak-free protocol from clv_backtest.py (same population,
same as-of-cutoff RFM features, same 80/20 split, same RANDOM_STATE=42) so
results are directly comparable to the locked baseline (BG/NBD MAE 15.77,
RF 21.03, XGBoost 20.98). The TEST split is never touched by any synthetic
step — only TRAIN rows are oversampled.

Two synthetic methods, each balancing repeat-buyers (frequency>=2 at
calibration) to parity (50/50) with one-time buyers in TRAIN:
  1. Bootstrap + jitter — resample with replacement, add small Gaussian
     noise to continuous RFM columns.
  2. SMOTE-style k-NN interpolation — synthesize new rows by interpolating
     between a repeat-buyer and one of its nearest repeat-buyer neighbors,
     for both features and target. This is an explicit *adaptation* of
     SMOTE to a continuous regression target, not vanilla classification-
     only imblearn SMOTE.

See: Docs/superpowers/specs/2026-07-06-synthetic-clv-backtest-design.md

Run:
    python local/research/clv_synthetic_backtest.py
"""
from __future__ import annotations

import json
import os as _os
import sys as _sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False

_THIS_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _THIS_DIR not in _sys.path:
    _sys.path.insert(0, _THIS_DIR)

from clv_backtest import (  # noqa: E402
    CACHE_DIR,
    CALIBRATION_END,
    HOLDOUT_END,
    HOLDOUT_START,
    RANDOM_STATE,
    RFM_FEATURES,
    build_calibration_features,
    build_target,
    load_channels,
    load_orders,
    metrics,
    predict_bgnbd,
    predict_cohort,
)

TARGET_RATIO = 1.0  # balance repeat-buyers to 50/50 parity with one-time buyers
JITTER_STD_FRACTION = 0.05
SMOTE_K_NEIGHBORS = 5

_BOUNDS: dict[str, tuple[float, float | None]] = {
    "recency_days": (0.0, None),
    "frequency": (0.0, None),
    "monetary": (0.0, None),
    "avg_order_value": (0.0, None),
    "discount_rate": (0.0, 1.0),
    "tenure_days": (0.0, None),
}


def _clip_to_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Clamp continuous RFM columns to physically valid ranges after jitter/interpolation."""
    df = df.copy()
    for col, (lo, hi) in _BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def bootstrap_jitter_oversample(
    X: pd.DataFrame,
    y: pd.Series,
    repeat_mask: pd.Series,
    target_ratio: float = TARGET_RATIO,
    jitter_std_fraction: float = JITTER_STD_FRACTION,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Resample TRAIN repeat-buyer rows with replacement to parity with
    one-time buyers, then add small Gaussian jitter to continuous RFM
    columns so duplicated rows aren't byte-identical. `has_returned` is
    left untouched (binary flag, not jittered). X/y must already be
    reset_index(drop=True) and share the same positional index as
    repeat_mask.
    """
    rng = np.random.RandomState(random_state)
    n_one_time = int((~repeat_mask).sum())
    n_repeat = int(repeat_mask.sum())
    n_target = int(round(n_one_time * target_ratio))
    n_needed = max(n_target - n_repeat, 0)

    X_repeat = X.loc[repeat_mask].reset_index(drop=True)
    y_repeat = y.loc[repeat_mask].reset_index(drop=True)

    if n_needed == 0 or len(X_repeat) == 0:
        return X.reset_index(drop=True).copy(), y.reset_index(drop=True).copy()

    sample_pos = rng.randint(0, len(X_repeat), size=n_needed)
    X_new = X_repeat.iloc[sample_pos].reset_index(drop=True)
    y_new = y_repeat.iloc[sample_pos].reset_index(drop=True)

    for col in X_new.columns:
        if col == "has_returned":
            continue
        std = float(X[col].std())
        if std > 0:
            noise = rng.normal(0.0, std * jitter_std_fraction, size=len(X_new))
            X_new[col] = X_new[col].values + noise
    X_new = _clip_to_bounds(X_new)

    X_aug = pd.concat([X.reset_index(drop=True), X_new], ignore_index=True)
    y_aug = pd.concat([y.reset_index(drop=True), y_new], ignore_index=True)
    return X_aug, y_aug


def smote_style_oversample(
    X: pd.DataFrame,
    y: pd.Series,
    repeat_mask: pd.Series,
    target_ratio: float = TARGET_RATIO,
    k_neighbors: int = SMOTE_K_NEIGHBORS,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Synthesize new repeat-buyer rows by k-NN interpolation (SMOTE-style,
    adapted for a continuous target: the target is interpolated with the
    same lambda as the features). X/y must already be reset_index(drop=True)
    and share the same positional index as repeat_mask.
    """
    rng = np.random.RandomState(random_state)
    n_one_time = int((~repeat_mask).sum())
    n_repeat = int(repeat_mask.sum())
    n_target = int(round(n_one_time * target_ratio))
    n_needed = max(n_target - n_repeat, 0)

    X_repeat = X.loc[repeat_mask].reset_index(drop=True)
    y_repeat = y.loc[repeat_mask].reset_index(drop=True)

    if n_needed == 0 or len(X_repeat) < 2:
        return X.reset_index(drop=True).copy(), y.reset_index(drop=True).copy()

    k = min(k_neighbors, len(X_repeat) - 1)
    # Standardize features for the neighbor search only, so large-scale
    # columns (monetary, tenure_days) don't dominate distance over
    # small-scale ones (discount_rate). Interpolation below still uses the
    # original unscaled X_repeat/y_repeat.
    feature_std = X_repeat.std(axis=0)
    feature_mean = X_repeat.mean(axis=0)
    safe_std = feature_std.replace(0, 1.0)
    X_repeat_scaled = (X_repeat - feature_mean) / safe_std
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_repeat_scaled.values)
    _, neighbor_idx = nn.kneighbors(X_repeat_scaled.values)  # column 0 is always self

    base_positions = rng.randint(0, len(X_repeat), size=n_needed)
    new_X_rows = []
    new_y_rows = []
    for base_pos in base_positions:
        neighbor_choices = neighbor_idx[base_pos, 1:]  # drop self
        neighbor_pos = neighbor_choices[rng.randint(0, len(neighbor_choices))]
        lam = rng.uniform(0.0, 1.0)
        x_base, x_neighbor = X_repeat.iloc[base_pos], X_repeat.iloc[neighbor_pos]
        y_base, y_neighbor = y_repeat.iloc[base_pos], y_repeat.iloc[neighbor_pos]
        new_X_rows.append(x_base + lam * (x_neighbor - x_base))
        new_y_rows.append(y_base + lam * (y_neighbor - y_base))

    X_new = pd.DataFrame(new_X_rows).reset_index(drop=True)
    X_new = _clip_to_bounds(X_new)
    if "has_returned" in X_new.columns:
        X_new["has_returned"] = (X_new["has_returned"] >= 0.5).astype(float)
    y_new = pd.Series(new_y_rows).reset_index(drop=True)

    X_aug = pd.concat([X.reset_index(drop=True), X_new], ignore_index=True)
    y_aug = pd.concat([y.reset_index(drop=True), y_new], ignore_index=True)
    return X_aug, y_aug


def make_rf() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=1
    )


def make_xgb():
    return XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=RANDOM_STATE, n_jobs=1,
    )


def _fit_predict(model, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> pd.Series:
    model.fit(X_train, y_train)
    return pd.Series(model.predict(X_test), index=X_test.index).clip(lower=0)


def run_variant(
    variant_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, float]]:
    """Train RF (+ XGBoost if available) on X_train/y_train; score on the
    real, untouched X_test/y_test. variant_name labels the result keys,
    e.g. 'real', 'bootstrap+jitter', 'SMOTE-style'.
    """
    results: dict[str, dict[str, float]] = {}
    rf_pred = _fit_predict(make_rf(), X_train, y_train, X_test)
    results[f"Random Forest ({variant_name})"] = metrics(y_test, rf_pred)
    if _HAS_XGB:
        xgb_pred = _fit_predict(make_xgb(), X_train, y_train, X_test)
        results[f"XGBoost ({variant_name})"] = metrics(y_test, xgb_pred)
    return results


def split_population(feat: pd.DataFrame, y: pd.Series) -> tuple[pd.Index, pd.Index]:
    """Reproduce the exact clv_backtest.py train/test split: same stratify
    logic, same test_size, same RANDOM_STATE — so this experiment's split
    is identical to the locked baseline's.
    """
    pos = y[y > 0]
    stratify = None
    if len(pos):
        q80 = float(pos.quantile(0.8))
        if q80 > 0:
            stratify = pd.cut(y, bins=[-1, 0, q80, np.inf], labels=["zero", "mid", "high"])
    train_idx, test_idx = train_test_split(
        feat.index, test_size=0.20, random_state=RANDOM_STATE, stratify=stratify
    )
    return train_idx, test_idx


def run_experiment() -> dict:
    orders = load_orders()
    channels = load_channels()
    feat = build_calibration_features(orders, CALIBRATION_END)
    target = build_target(orders, HOLDOUT_START, HOLDOUT_END)
    y_full = target.reindex(feat.index).fillna(0.0)

    train_idx, test_idx = split_population(feat, y_full)

    X_full = feat[RFM_FEATURES].fillna(0.0)
    X_train_real, X_test = X_full.loc[train_idx], X_full.loc[test_idx]
    y_train_real, y_test = y_full.loc[train_idx], y_full.loc[test_idx]

    repeat_mask_train = (feat.loc[train_idx, "frequency"] >= 2).reset_index(drop=True)
    X_train_reset = X_train_real.reset_index(drop=True)
    y_train_reset = y_train_real.reset_index(drop=True)

    n_repeat_train = int(repeat_mask_train.sum())
    n_one_time_train = int((~repeat_mask_train).sum())

    X_bootstrap, y_bootstrap = bootstrap_jitter_oversample(
        X_train_reset, y_train_reset, repeat_mask_train
    )
    X_smote, y_smote = smote_style_oversample(
        X_train_reset, y_train_reset, repeat_mask_train
    )

    results: dict[str, dict[str, float]] = {}
    results["Historical Cohort"] = metrics(
        y_test, predict_cohort(train_idx, test_idx, channels, y_full).reindex(test_idx).fillna(0.0)
    )
    results["BG/NBD + Gamma-Gamma"] = metrics(
        y_test, predict_bgnbd(orders, feat, train_idx, test_idx).reindex(test_idx).fillna(0.0)
    )
    results.update(run_variant("real", X_train_real, y_train_real, X_test, y_test))
    results.update(run_variant("bootstrap+jitter", X_bootstrap, y_bootstrap, X_test, y_test))
    results.update(run_variant("SMOTE-style", X_smote, y_smote, X_test, y_test))

    summary: dict = {
        "experiment": "Moodies-CLV Synthetic Training Set v1.0",
        "n_customers": int(len(feat)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_repeat_buyers_train_real": n_repeat_train,
        "n_one_time_buyers_train_real": n_one_time_train,
        "n_train_after_bootstrap": int(len(X_bootstrap)),
        "n_train_after_smote": int(len(X_smote)),
        "models": results,
    }

    def _verdict(model_key: str, model_slug: str) -> None:
        real = results.get(f"{model_key} (real)")
        if real is None:
            return
        real_mae = real["MAE (EUR)"]
        for variant, variant_slug in (("bootstrap+jitter", "bootstrap"), ("SMOTE-style", "smote")):
            variant_result = results.get(f"{model_key} ({variant})")
            if variant_result is None:
                continue
            variant_mae = variant_result["MAE (EUR)"]
            pct_change = round((variant_mae - real_mae) / real_mae * 100, 2) if real_mae else None
            summary[f"pct_mae_change_{model_slug}_{variant_slug}"] = pct_change
            summary[f"{variant_slug}_helped_{model_slug}"] = bool(
                pct_change is not None and pct_change < 0
            )

    _verdict("Random Forest", "rf")
    _verdict("XGBoost", "xgb")

    return summary


def main() -> None:
    summary = run_experiment()
    table = pd.DataFrame(summary["models"]).T

    print("=== Wave 5: Moodies-CLV Synthetic Training Set v1.0 ===\n")
    print(f"Population (>=1 order <= {CALIBRATION_END.date()}): {summary['n_customers']:,} customers")
    print(f"Train: {summary['n_train']:,} | Test: {summary['n_test']:,} (real, untouched by synthesis)")
    print(
        f"Repeat-buyers in TRAIN (real): {summary['n_repeat_buyers_train_real']:,} "
        f"vs one-time buyers: {summary['n_one_time_buyers_train_real']:,}"
    )
    print(f"TRAIN size after bootstrap+jitter: {summary['n_train_after_bootstrap']:,}")
    print(f"TRAIN size after SMOTE-style:      {summary['n_train_after_smote']:,}\n")
    print(table.to_string())

    print("\n=== Verdict ===")
    for model_slug, model_label in (("rf", "Random Forest"), ("xgb", "XGBoost")):
        for variant_slug, variant_label in (("bootstrap", "bootstrap+jitter"), ("smote", "SMOTE-style")):
            pct_key = f"pct_mae_change_{model_slug}_{variant_slug}"
            helped_key = f"{variant_slug}_helped_{model_slug}"
            if pct_key in summary and summary[pct_key] is not None:
                verdict = "HELPED" if summary[helped_key] else "DID NOT HELP"
                print(f"{model_label} + {variant_label}: MAE change {summary[pct_key]:+.2f}% ({verdict})")

    out_path = CACHE_DIR / "clv_synthetic_backtest_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
