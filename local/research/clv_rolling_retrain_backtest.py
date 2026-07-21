"""Rolling vs. static BG/NBD retraining.

Motivated by a concrete finding in research/clv_probabilistic.py: the live production
model fits BG/NBD + Gamma-Gamma once, on data up to CALIBRATION_END = 2024-09-30, and
never refits those parameters, even though the pipeline runs monthly and newer
transaction data keeps arriving. Individual customer scores stay fresh (recency/
frequency/T are recomputed from the latest orders), but the underlying population-level
behavior model (churn rate, purchase rate, average value) is frozen forever on
pre-October-2024 customer behavior.

This script tests whether refitting BG/NBD + Gamma-Gamma on a more recent (but still
leak-free) cutoff changes prediction accuracy for a genuine, out-of-sample holdout
window that no prior backtest in this project has ever used.

Three arms, evaluated on the SAME population and the SAME holdout window:
  - Static:       cutoff = 2024-09-30 (matches the current production model, never refit)
  - Rolling 1yr:  cutoff = 2025-01-01 (retrained on data up to ~1 year before the holdout)
  - Rolling 3mo:  cutoff = 2025-10-01 (retrained on data up to ~3 months before the holdout)

Population: customers with >=1 active order on/before the STATIC cutoff (2024-09-30),
so all three arms are scored on an identical customer set -- newer customers, only
visible to the rolling arms, are deliberately excluded so no arm gets an unfair
advantage from a larger or different scoring population.

Target: actual revenue in the holdout window [2026-01-01, 2026-07-01) -- data through
2026-06-28 is available in the cache, so this window was never used by the locked
2026-06-04 backtest (which only went up to 2025-10-01).

Run:
    python local/research/clv_rolling_retrain_backtest.py
"""
from __future__ import annotations

import os as _os
import sys as _sys

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data

_THIS_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _THIS_DIR not in _sys.path:
    _sys.path.insert(0, _THIS_DIR)

from clv_backtest import load_orders, metrics  # noqa: E402

STATIC_CUTOFF = pd.Timestamp("2024-09-30", tz="UTC")
ROLLING_1YR_CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")
ROLLING_3MO_CUTOFF = pd.Timestamp("2025-10-01", tz="UTC")
HOLDOUT_START = pd.Timestamp("2026-01-01", tz="UTC")
HOLDOUT_END = pd.Timestamp("2026-07-01", tz="UTC")

ARMS = {
    "Static (2024-09-30)": STATIC_CUTOFF,
    "Rolling 1 jaar (2025-01-01)": ROLLING_1YR_CUTOFF,
    "Rolling 3 maanden (2025-10-01)": ROLLING_3MO_CUTOFF,
}


def build_target(
    orders: pd.DataFrame,
    holdout_start: pd.Timestamp = HOLDOUT_START,
    holdout_end: pd.Timestamp = HOLDOUT_END,
) -> pd.Series:
    """Actual revenue per customer in the holdout window."""
    hold = orders[
        (orders["order_created_at"] >= holdout_start)
        & (orders["order_created_at"] < holdout_end)
    ]
    return hold.groupby("customer_id")["revenue"].sum().rename("target_revenue")


def fit_and_predict(
    orders: pd.DataFrame, population_ids: pd.Index, cutoff: pd.Timestamp
) -> pd.Series:
    """Fit BG/NBD + Gamma-Gamma on ALL customers active on/before cutoff (more data
    for later cutoffs), then predict holdout-window revenue for population_ids only,
    so every arm is scored on the same fixed customer set.
    """
    cal = orders[orders["order_created_at"] <= cutoff]
    summ_full = summary_data_from_transaction_data(
        cal, "customer_id", "order_created_at", monetary_value_col="revenue",
        observation_period_end=cutoff, freq="W",
    )

    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(summ_full["frequency"], summ_full["recency"], summ_full["T"])

    ggf = GammaGammaFitter(penalizer_coef=0.01)
    repeat = summ_full[(summ_full["frequency"] > 0) & (summ_full["monetary_value"] > 0)]
    fallback_aov = float(repeat["monetary_value"].mean()) if len(repeat) else 0.0
    use_gg = len(repeat) >= 5
    if use_gg:
        try:
            ggf.fit(repeat["frequency"], repeat["monetary_value"])
        except Exception:
            use_gg = False

    summ = summ_full.reindex(population_ids)
    summ["frequency"] = summ["frequency"].fillna(0.0)
    summ["recency"] = summ["recency"].fillna(0.0)
    summ["T"] = summ["T"].fillna(0.0)

    t_to_start = max((HOLDOUT_START - cutoff).days / 7.0, 0.0)
    t_to_end = (HOLDOUT_END - cutoff).days / 7.0

    exp_to_end = bgf.conditional_expected_number_of_purchases_up_to_time(
        t_to_end, summ["frequency"], summ["recency"], summ["T"]
    )
    exp_to_start = bgf.conditional_expected_number_of_purchases_up_to_time(
        t_to_start, summ["frequency"], summ["recency"], summ["T"]
    )
    exp_purch_in_window = (exp_to_end - exp_to_start).clip(lower=0.0)

    if use_gg:
        exp_value = ggf.conditional_expected_average_profit(
            summ["frequency"],
            summ["monetary_value"].replace(0, np.nan).fillna(fallback_aov),
        )
    else:
        exp_value = pd.Series(fallback_aov, index=summ.index)

    pred = (exp_purch_in_window * exp_value).clip(lower=0.0)
    return pred.rename("predicted_revenue")


def run_experiment() -> dict:
    orders = load_orders()

    population = pd.Index(
        orders.loc[orders["order_created_at"] <= STATIC_CUTOFF, "customer_id"].unique()
    )
    y = build_target(orders).reindex(population).fillna(0.0)

    arm_results = {}
    for arm_name, cutoff in ARMS.items():
        pred = fit_and_predict(orders, population, cutoff)
        arm_results[arm_name] = metrics(y, pred.reindex(population).fillna(0.0))

    return {
        "n_customers": int(len(population)),
        "holdout_start": str(HOLDOUT_START.date()),
        "holdout_end": str(HOLDOUT_END.date()),
        "mean_holdout_revenue": round(float(y.mean()), 2),
        "arms": arm_results,
    }


def main() -> None:
    out = run_experiment()
    table = pd.DataFrame(out["arms"]).T

    print("=== Rolling vs. statische BG/NBD-retraining ===\n")
    print(f"Populatie (>=1 order <= {STATIC_CUTOFF.date()}): {out['n_customers']:,} klanten")
    print(f"Holdout-venster: {out['holdout_start']} -> {out['holdout_end']}")
    print(f"Gemiddelde omzet in venster: EUR {out['mean_holdout_revenue']:.2f}\n")
    print(table.to_string())

    best = table["MAE (EUR)"].idxmin()
    print(f"\nLaagste MAE: {best} ({table.loc[best, 'MAE (EUR)']:.2f} EUR)")


if __name__ == "__main__":
    main()
