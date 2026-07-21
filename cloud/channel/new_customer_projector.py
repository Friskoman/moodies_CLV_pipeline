"""new_customer_projector.py — Poisson GLM + exact-CI new-customer projections.

Standalone module. Reads ``orders.parquet`` directly, identifies the first
active order per customer (the acquisition event), aggregates new-customer
counts per channel per month, and projects counts at the 2w / 1m / 3m horizons.

Channels with >= MIN_MONTHS_FOR_GLM months of history use a log-linear Poisson
GLM (statsmodels); channels with fewer months fall back to the Garwood exact
Poisson confidence interval and are forced to a "flat" trend.

Independent of channel_aggregator (SC #5) — runs before/without the CLV pipeline.

Run:
    python cloud/channel/new_customer_projector.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
from shared.channel_identity import SOURCE_NAME_TO_CHANNEL
from shared.paths import CACHE_DIR
MIN_MONTHS_FOR_GLM: int = 6
CONFIDENCE: float = 0.90
HORIZON_DELTAS: dict[str, float] = {"2w": 0.5, "1m": 1.0, "3m": 3.0}

# n_jobs=1 everywhere — Cloud Run 1 CPU / 1 GB. No threading/multiprocessing.
# The projection loop is sequential over channels (a handful of channels).


# ---------------------------------------------------------------------------
# Data loading + monthly aggregation
# ---------------------------------------------------------------------------

def _load_monthly_counts(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Read orders.parquet and return monthly new-customer counts per channel.

    Returns a DataFrame with columns [channel_name, year_month, new_customers],
    where each customer is counted once (their first ACTIVE order).
    """
    from shared import sources

    orders = sources.read(cache_dir, "orders.parquet")
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)

    # CRITICAL: active orders use NaT / NULL (not the epoch sentinel).
    # Use .isna() — comparing against the zero-epoch timestamp drops every active row.
    active = orders[orders["order_cancelled_at"].isna()]

    # First active order per customer = the acquisition event.
    first_orders = (
        active.sort_values("order_created_at")
        .groupby("customer_id", sort=False)
        .first()
        .reset_index()
    )

    # Map source_name -> clean channel label; any unmapped value -> Unknown/Direct.
    first_orders["channel_name"] = (
        first_orders["source_name"].map(SOURCE_NAME_TO_CHANNEL).fillna("Unknown/Direct")
    )

    # Suppress timezone before Period conversion (avoids pandas UserWarning).
    first_orders["year_month"] = (
        first_orders["order_created_at"].dt.tz_localize(None).dt.to_period("M")
    )

    monthly = (
        first_orders.groupby(["channel_name", "year_month"], sort=True)
        .size()
        .reset_index(name="new_customers")
    )
    return monthly


# ---------------------------------------------------------------------------
# Poisson GLM helpers
# ---------------------------------------------------------------------------

def _fit_poisson_glm(monthly_counts: np.ndarray):
    """Fit a log-linear Poisson GLM on the monthly counts. Returns (beta_1, result)."""
    t = np.arange(len(monthly_counts), dtype=float)
    X = sm.add_constant(t)
    res = sm.GLM(monthly_counts, X, family=sm.families.Poisson()).fit()
    return float(res.params[1]), res


def _project_horizon(glm_result, t_last: float, delta_months: float) -> tuple[float, float, float]:
    """Return (point, ci_low, ci_high) for the GLM mean at t_last + delta_months."""
    X_future = np.array([[1.0, t_last + delta_months]])
    pred = glm_result.get_prediction(X_future)
    summary = pred.summary_frame(alpha=1 - CONFIDENCE)
    return (
        float(summary["mean"].iloc[0]),
        float(summary["mean_ci_lower"].iloc[0]),
        float(summary["mean_ci_upper"].iloc[0]),
    )


def _compute_trend(beta_1: float) -> str:
    """D-07: +-5% MoM band on the log slope beta_1."""
    mom_growth = np.exp(beta_1) - 1.0
    if mom_growth >= 0.05:
        return "up"
    if mom_growth <= -0.05:
        return "down"
    return "flat"


def _poisson_exact_ci(n_total: int, n_months: int) -> tuple[float, float]:
    """Garwood exact CI for the monthly rate. Returns (rate_low, rate_high)."""
    alpha = 1.0 - CONFIDENCE
    lower_rate = (
        0.0 if n_total == 0
        else stats.chi2.ppf(alpha / 2, 2 * n_total) / 2 / n_months
    )
    upper_rate = stats.chi2.ppf(1 - alpha / 2, 2 * (n_total + 1)) / 2 / n_months
    return float(lower_rate), float(upper_rate)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def project_new_customers(cache_dir: Path | None = None) -> pd.DataFrame:
    """Project new-customer counts per channel at 2w / 1m / 3m horizons.

    Writes ``data/temp_data/new_customer_projections.parquet`` and returns the
    LONG DataFrame (one row per channel_name x horizon).
    """
    _dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    monthly = _load_monthly_counts(_dir)

    rows: list[dict] = []
    for channel_name, group in monthly.groupby("channel_name", sort=True):
        counts = group.sort_values("year_month")["new_customers"].to_numpy(dtype=float)
        n_months = len(counts)
        n_total = int(counts.sum())

        # D-08: branch on history length BEFORE any sm.GLM call. Fitting a GLM on
        # < MIN_MONTHS_FOR_GLM points yields ConvergenceWarning / pathological CIs.
        if n_months >= MIN_MONTHS_FOR_GLM:
            beta_1, glm_res = _fit_poisson_glm(counts)
            trend_direction = _compute_trend(beta_1)
            trend_basis = "glm"
            t_last = float(n_months - 1)
            for horizon, delta in HORIZON_DELTAS.items():
                point, ci_low, ci_high = _project_horizon(glm_res, t_last, delta)
                rows.append({
                    "channel_name": channel_name,
                    "horizon": horizon,
                    "projected_new_customers": point,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "trend_direction": trend_direction,
                    "trend_basis": trend_basis,
                })
        else:
            rate_low, rate_high = _poisson_exact_ci(n_total, n_months)
            rate_mid = n_total / n_months if n_months else 0.0
            for horizon, delta in HORIZON_DELTAS.items():
                rows.append({
                    "channel_name": channel_name,
                    "horizon": horizon,
                    "projected_new_customers": rate_mid * delta,
                    "ci_low": rate_low * delta,
                    "ci_high": rate_high * delta,
                    "trend_direction": "flat",          # D-08: short history forced flat
                    "trend_basis": "insufficient_history",
                })

    df_proj = pd.DataFrame(rows, columns=[
        "channel_name", "horizon", "projected_new_customers",
        "ci_low", "ci_high", "trend_direction", "trend_basis",
    ])

    # Clamp monetary/count outputs to >= 0 (counts and CI bounds cannot be negative).
    for col in ("projected_new_customers", "ci_low", "ci_high"):
        df_proj[col] = df_proj[col].clip(lower=0)

    from shared import sources

    sources.write(_dir, "new_customer_projections.parquet", df_proj)
    print(f"Saved -> new_customer_projections  ({len(df_proj)} rows)")
    return df_proj


if __name__ == "__main__":
    result = project_new_customers()
    print(result)
