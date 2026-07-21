"""confidence_calculator.py — bootstrap ranges + N-bracket confidence labels.

Pure post-processing on the Phase 2 ``channel_forecast`` DataFrame. Adds:
  - ``confidence_label`` (High/Medium/Low) from per-channel customer counts (D-04/D-05)
  - bootstrapped p10/p90 revenue ranges for the 2w and 1m horizons (D-02/D-03)
  - the MAPIE conformal interval passed through as the 3m range (D-01)
  - ``suppression_display`` = "Insufficient data, N=X" for thin channels (D-06, NF-03)

Grain: the input is one row per (acquisition_channel, rf_tier); horizons are WIDE
columns. Confidence labels and revenue ranges are computed at CHANNEL grain (the
range point estimate is the channel-summed clv) and broadcast across that channel's
tier rows. The eps-clamp guarantees range_low < point < range_high.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
from shared.channel_identity import ACQUISITION_CODE_TO_NAME
from shared.paths import CACHE_DIR
N_RESAMPLES: int = 1000
BOOTSTRAP_SEED: int = 42

# Decode map: pd.Categorical assigns codes alphabetically.
CHANNEL_CODE_TO_NAME: dict[int, str] = ACQUISITION_CODE_TO_NAME

# N brackets (D-05): >=300 High, >=100 Medium, >=30 Low, else suppress (None).
_CONFIDENCE_BRACKETS: list[tuple[int, str | None]] = [
    (300, "High"),
    (100, "Medium"),
    (30, "Low"),
    (0, None),
]

# n_jobs=1 everywhere — Cloud Run 1 CPU / 1 GB. Sequential per-channel loop caps
# peak RAM at one bootstrap matrix at a time (~122 MB worst case). No multiprocessing.

_CLV_2W_KEYERROR = (
    "clv_2w column not found in clv_scores.parquet. "
    "Run: marimo run local/research/clv_probabilistic.py"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _confidence_bracket(n: int) -> str | None:
    """Return the first label whose threshold n meets; None means suppress (D-05)."""
    for threshold, label in _CONFIDENCE_BRACKETS:
        if n >= threshold:
            return label
    return None


def _bootstrap_range(
    clv_values: np.ndarray,
    point_estimate: float,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = N_RESAMPLES,
) -> tuple[float, float]:
    """Return (range_low, range_high) with range_low >= 0 and
    range_low < point_estimate < range_high (defensive eps clamp, Pitfall 6)."""
    rng = np.random.default_rng(seed)  # modern Generator API — not the legacy global RNG
    resamples = rng.choice(clv_values, size=(n_resamples, len(clv_values)), replace=True)
    aggregated = resamples.sum(axis=1)
    p_low = float(np.percentile(aggregated, 10.0))
    p_high = float(np.percentile(aggregated, 90.0))
    eps = 1e-6
    range_low = max(0.0, min(p_low, point_estimate - eps))
    range_high = max(p_high, point_estimate + eps)
    return range_low, range_high


def _load_per_customer_clv(
    df_clv: pd.DataFrame | None = None,
    df_spine: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a per-customer frame [customer_id, channel_name, clv_2w, clv_1m].

    Production: reads clv_scores.parquet + ml_feature_matrix.parquet. Tests may
    inject a pre-joined ``df_clv`` (customer_id index, with an acquisition_channel
    column) to avoid touching production parquets. Raises KeyError naming the marimo
    refresh command if clv_2w is absent (T-03-07, Pitfall 5).
    """
    if df_clv is not None:
        if "clv_2w" not in df_clv.columns:
            raise KeyError(_CLV_2W_KEYERROR)
        df_clv = df_clv.copy()
        # GID strip — split on '/' and take the last token (string-eating prefix-trim is wrong).
        df_clv.index = df_clv.index.astype(str).str.split("/").str[-1]
        df_clv.index.name = "customer_id"
        per = df_clv.reset_index()
        if "acquisition_channel" in per.columns:
            per["channel_name"] = per["acquisition_channel"].astype(int).map(
                CHANNEL_CODE_TO_NAME
            )
            return per[["customer_id", "channel_name", "clv_2w", "clv_1m"]]
        if df_spine is None:
            raise ValueError(
                "df_spine is required when injected df_clv has no acquisition_channel column"
            )
        spine = df_spine.reset_index().copy()
        spine["channel_name"] = spine["acquisition_channel"].astype(int).map(
            CHANNEL_CODE_TO_NAME
        )
        merged = per.merge(spine[["customer_id", "channel_name"]], on="customer_id", how="left")
        return merged[["customer_id", "channel_name", "clv_2w", "clv_1m"]]

    # ---- production parquet path ----
    df_clv = pd.read_parquet(CACHE_DIR / "clv_scores.parquet")
    if "clv_2w" not in df_clv.columns:
        raise KeyError(_CLV_2W_KEYERROR)
    df_clv = df_clv.copy()
    df_clv.index = df_clv.index.str.split("/").str[-1]
    df_clv.index.name = "customer_id"

    df_spine = pd.read_parquet(CACHE_DIR / "ml_feature_matrix.parquet")
    spine = df_spine.reset_index().copy()
    spine["channel_name"] = spine["acquisition_channel"].astype(int).map(CHANNEL_CODE_TO_NAME)

    per = df_clv[["clv_2w", "clv_1m"]].reset_index()
    merged = per.merge(spine[["customer_id", "channel_name"]], on="customer_id", how="left")
    return merged[["customer_id", "channel_name", "clv_2w", "clv_1m"]]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def enrich_with_confidence(
    df_forecast: pd.DataFrame,
    *,
    df_clv: pd.DataFrame | None = None,
    df_spine: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add confidence labels, revenue ranges, and suppression display to df_forecast.

    Adds columns: confidence_label, suppression_display, channel_name,
    clv_2w_range_low/high, clv_1m_range_low/high, clv_3m_range_low/high.
    """
    per_cust = _load_per_customer_clv(df_clv=df_clv, df_spine=df_spine)

    result = df_forecast.copy()
    # Decode int8 channel codes -> names BEFORE any grouping/join (Pitfall 3).
    result["channel_name"] = result["acquisition_channel"].astype(int).map(CHANNEL_CODE_TO_NAME)

    channel_n = result.groupby("channel_name")["customer_count"].sum()

    label_by_ch: dict[str, str | None] = {}
    disp_by_ch: dict[str, str | None] = {}
    r2_lo: dict[str, float] = {}
    r2_hi: dict[str, float] = {}
    r1_lo: dict[str, float] = {}
    r1_hi: dict[str, float] = {}

    # Sequential per-channel loop — one bootstrap matrix in memory at a time.
    for ch_name, n in channel_n.items():
        n_int = int(n)
        label = _confidence_bracket(n_int)
        label_by_ch[ch_name] = label
        if label is None:
            disp_by_ch[ch_name] = f"Insufficient data, N={n_int}"
            continue
        disp_by_ch[ch_name] = None

        ch_mask = result["channel_name"] == ch_name
        point_2w = float(result.loc[ch_mask, "clv_2w"].sum())
        point_1m = float(result.loc[ch_mask, "clv_1m"].sum())

        vals_2w = (
            per_cust.loc[per_cust["channel_name"] == ch_name, "clv_2w"].dropna().to_numpy(float)
        )
        vals_1m = (
            per_cust.loc[per_cust["channel_name"] == ch_name, "clv_1m"].dropna().to_numpy(float)
        )
        if len(vals_2w) > 0:
            r2_lo[ch_name], r2_hi[ch_name] = _bootstrap_range(vals_2w, point_2w)
        else:
            r2_lo[ch_name], r2_hi[ch_name] = max(0.0, point_2w - 1e-6), point_2w + 1e-6
        if len(vals_1m) > 0:
            r1_lo[ch_name], r1_hi[ch_name] = _bootstrap_range(vals_1m, point_1m)
        else:
            r1_lo[ch_name], r1_hi[ch_name] = max(0.0, point_1m - 1e-6), point_1m + 1e-6

    # Broadcast per-channel results onto every tier row of that channel.
    result["confidence_label"] = result["channel_name"].map(label_by_ch)
    result["suppression_display"] = result["channel_name"].map(disp_by_ch)
    result["clv_2w_range_low"] = result["channel_name"].map(r2_lo)
    result["clv_2w_range_high"] = result["channel_name"].map(r2_hi)
    result["clv_1m_range_low"] = result["channel_name"].map(r1_lo)
    result["clv_1m_range_high"] = result["channel_name"].map(r1_hi)

    # D-01: 3m range is the MAPIE passthrough — copy, never bootstrap.
    if "clv_3m_low" in result.columns and "clv_3m_high" in result.columns:
        result["clv_3m_range_low"] = result["clv_3m_low"]
        result["clv_3m_range_high"] = result["clv_3m_high"]
    else:
        result["clv_3m_range_low"] = np.nan
        result["clv_3m_range_high"] = np.nan

    # D-06 / NF-03: N<30 channels suppress point estimates AND ranges.
    suppress_mask = result["confidence_label"].isna()
    for col in (
        "clv_2w", "clv_1m", "clv_3m",
        "clv_2w_range_low", "clv_2w_range_high",
        "clv_1m_range_low", "clv_1m_range_high",
        "clv_3m_range_low", "clv_3m_range_high",
    ):
        result.loc[suppress_mask, col] = np.nan

    # Clamp negative range_low values to 0 (monetary values cannot be negative).
    for col in ("clv_2w_range_low", "clv_1m_range_low", "clv_3m_range_low"):
        result[col] = result[col].clip(lower=0)

    return result


if __name__ == "__main__":
    _path = CACHE_DIR / "channel_forecast.parquet"
    if _path.exists():
        _df = pd.read_parquet(_path)
        _enriched = enrich_with_confidence(_df)
        print(_enriched.head())
    else:
        print("WARNING: channel_forecast.parquet absent — nothing to enrich.")
