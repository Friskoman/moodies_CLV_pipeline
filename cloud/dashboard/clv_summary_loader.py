"""clv_summary_loader.py — aggregate BG/NBD CLV statistics for dashboard display."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from shared.paths import CACHE_DIR


def load_clv_summary(cache_dir: Path = CACHE_DIR) -> dict | None:
    """Return aggregate BG/NBD statistics (max 3-month horizon), or None if absent."""
    from shared import sources

    if sources.use_bq():
        # Prefer fresh inference output; fall back to last feat_customer_clv write
        # for standalone dashboard refresh (no inference in this process).
        if sources.has_frame("clv_scores"):
            df = sources.read(cache_dir, "clv_scores.parquet")
        else:
            try:
                df = sources.read_persisted_clv_scores()
            except Exception:
                return None
    elif not sources.exists(cache_dir, "clv_scores.parquet"):
        return None
    else:
        df = sources.read(cache_dir, "clv_scores.parquet")
    if "clv_1m" not in df.columns:
        return None
    out: dict = {"n_total": len(df)}
    if "clv_1m" in df.columns:
        out["avg_clv_1m"] = round(float(df["clv_1m"].mean()), 2)
    if "clv_2w" in df.columns:
        out["avg_clv_2w"] = round(float(df["clv_2w"].mean()), 2)
    if "clv_12m" in df.columns:
        # Same 3-month scaling as channel forecast (THREE_MONTH_FRACTION = 0.30)
        out["avg_clv_3m"] = round(float((df["clv_12m"] * 0.30).mean()), 2)
    if "p_alive" in df.columns:
        out["p_alive_mean"] = float(df["p_alive"].mean())
    return out
