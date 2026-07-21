"""horizon_scaler.py — MAPIE conformal intervals for clv_3m (ML ensemble).

BGNBD_FREQ guard ensures BG/NBD time unit is always weeks. Conformal
prediction intervals are added to the channel forecast DataFrame via
SplitConformalRegressor.conformalize() — no model retraining occurs.
"""
from __future__ import annotations

from pathlib import Path  # noqa: F401 — kept for consistency with module pattern

import numpy as np
import pandas as pd
from mapie.regression import SplitConformalRegressor

# ---------------------------------------------------------------------------
# Module-level constants (mirrored from clv_probabilistic.py per NF-05)
# ---------------------------------------------------------------------------
BGNBD_FREQ: str = "W"
T_2WEEK_HORIZON: float = 2
T_1MONTH_HORIZON: float = 4.3482


# ---------------------------------------------------------------------------
# BGNBD_FREQ guard — callable function so tests can invoke directly
# ---------------------------------------------------------------------------

def _validate_bgnbd_freq(freq: str) -> None:
    """Raise AssertionError if freq is not 'W'.

    Called at module level with BGNBD_FREQ so it runs on import.
    Exposed for direct testing — no monkey-patching or importlib.reload needed.

    Parameters
    ----------
    freq:
        Time frequency string used by the BG/NBD model.
        Must be 'W' (weekly). Any other value produces silent 4-8x CLV errors.
    """
    if freq != "W":
        raise AssertionError(
            f"BG/NBD freq must be 'W' (weeks). Got '{freq}'. "
            "Wrong freq produces silent 4-8x errors."
        )


# Guard fires on import with the real constant
_validate_bgnbd_freq(BGNBD_FREQ)

# Constant sanity checks
if __debug__:
    assert T_2WEEK_HORIZON == 2
    assert abs(T_1MONTH_HORIZON - 4.3482) < 0.0001


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def add_conformal_intervals(
    df_forecast: pd.DataFrame,
    fitted_regressor,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_new: np.ndarray,
    confidence_level: float = 0.9,
) -> pd.DataFrame:
    """Add conformal prediction intervals to the 3-month CLV estimate.

    Uses MAPIE SplitConformalRegressor with prefit=True — the regressor
    is never retrained. Only conformality scores are computed on the
    calibration set (X_cal, y_cal).

    Parameters
    ----------
    df_forecast:
        Channel forecast DataFrame produced by build_channel_forecast().
        Must contain a 'clv_3m' column.
    fitted_regressor:
        Pre-fitted sklearn-compatible regressor. Must expose predict().
        coef_ or feature_importances_ will be unchanged after this call.
    X_cal:
        Calibration feature matrix (numpy array, shape [n_cal, n_features]).
        Typically is_test==True rows from the ML training set.
    y_cal:
        Calibration target array (numpy array, shape [n_cal,]).
    X_new:
        Feature matrix for prediction (numpy array, shape [n_rows, n_features]).
        Must have the same number of rows as df_forecast.
    confidence_level:
        Desired coverage probability for the conformal intervals. Default 0.9.

    Returns
    -------
    pd.DataFrame — copy of df_forecast with two additional columns:
        clv_3m_lower: lower bound of the conformal interval, clipped at 0
        clv_3m_upper: upper bound of the conformal interval, clipped at 0
    """
    # ------------------------------------------------------------------
    # 1. Validate required column
    # ------------------------------------------------------------------
    if "clv_3m" not in df_forecast.columns:
        raise KeyError("clv_3m column required in df_forecast")

    # ------------------------------------------------------------------
    # 2. Build SplitConformalRegressor with prefit=True
    #    prefit=True means .conformalize() does NOT call .fit()
    # ------------------------------------------------------------------
    mapie_reg = SplitConformalRegressor(
        estimator=fitted_regressor,
        confidence_level=confidence_level,
        conformity_score="absolute",
        prefit=True,
        n_jobs=1,
    )

    # ------------------------------------------------------------------
    # 3. Conformalize — compute conformity scores on calibration set
    #    No retraining occurs. fit() is never called.
    # ------------------------------------------------------------------
    mapie_reg.conformalize(X_cal, y_cal)

    # ------------------------------------------------------------------
    # 4. Predict with intervals
    # ------------------------------------------------------------------
    y_pred, y_intervals = mapie_reg.predict_interval(X_new)
    lower = y_intervals[:, 0, 0].clip(min=0)
    upper = y_intervals[:, 1, 0].clip(min=0)

    # ------------------------------------------------------------------
    # 5. Add interval columns to a copy of df_forecast
    # ------------------------------------------------------------------
    result = df_forecast.copy()
    result["clv_3m_lower"] = lower
    result["clv_3m_upper"] = upper

    return result
