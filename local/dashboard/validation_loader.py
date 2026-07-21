"""Load GA4/TW channel completeness report for the dashboard (isolated imports)."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from shared.paths import BQ_LOCATION, CACHE_DIR, bq_table

VALIDATION_PARQUET = CACHE_DIR / "channel_completeness_report.parquet"
VALIDATION_TABLE = bq_table("channel_completeness_report")
_DEFAULT_CRED = CACHE_DIR.parent / "API_keys" / "moodies-475114-b7890036b01f.json"


def load_validation(source: str | None = None) -> pd.DataFrame | None:
    """Load channel_completeness_report. Returns None if absent."""
    src = source or os.environ.get("DASH_DATA_SOURCE", "auto")
    if src == "parquet" or (src == "auto" and VALIDATION_PARQUET.exists()):
        if not VALIDATION_PARQUET.exists():
            return None
        return pd.read_parquet(VALIDATION_PARQUET)
    if src == "bigquery" or src == "auto":
        try:
            return _load_validation_bq()
        except Exception:
            return None
    return None


def _load_validation_bq() -> pd.DataFrame:
    from google.cloud import bigquery

    cred_path = os.environ.get("CREDENTIALS_PATH")
    if cred_path and Path(cred_path).exists():
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_file(
            cred_path,
            scopes=[
                "https://www.googleapis.com/auth/bigquery",
                "https://www.googleapis.com/auth/cloud-platform",
            ],
        )
        from shared.paths import GCP_PROJECT

        client = bigquery.Client(project=GCP_PROJECT, credentials=creds, location=BQ_LOCATION)
    elif _DEFAULT_CRED.exists():
        from google.oauth2 import service_account

        from shared.paths import GCP_PROJECT

        creds = service_account.Credentials.from_service_account_file(
            str(_DEFAULT_CRED),
            scopes=[
                "https://www.googleapis.com/auth/bigquery",
                "https://www.googleapis.com/auth/cloud-platform",
            ],
        )
        client = bigquery.Client(project=GCP_PROJECT, credentials=creds, location=BQ_LOCATION)
    else:
        from shared.paths import GCP_PROJECT

        client = bigquery.Client(project=GCP_PROJECT, location=BQ_LOCATION)
    sql = f"SELECT * FROM `{VALIDATION_TABLE}`"
    return client.query(sql).to_dataframe()


DEFAULT_VALIDATION_METRIC = "revenue"


def latest_validation_rows(
    val: pd.DataFrame | None,
    metric: str = DEFAULT_VALIDATION_METRIC,
) -> pd.DataFrame:
    """One row per channel for the latest run (single metric)."""
    if val is None or val.empty:
        return pd.DataFrame()
    v = val.sort_values("run_at", ascending=False)
    if "metric" in v.columns:
        v = v[v["metric"] == metric]
    if v.empty:
        return pd.DataFrame()
    return v.groupby("channel", as_index=False).first()


def overall_tw_coverage(
    val: pd.DataFrame | None,
    metric: str = DEFAULT_VALIDATION_METRIC,
) -> float | None:
    """GA4 ÷ TW over channels where TW has activity (same logic as research).

    TW is the reference denominator — channels only in GA4 (tw=0) are excluded
    so the percentage cannot exceed 100% from orphan GA4 rows.
    """
    latest = latest_validation_rows(val, metric)
    if latest.empty:
        return None
    ref = latest[latest["tw_value"] > 0]
    if ref.empty:
        return None
    ga4_sum = float(ref["ga4_value"].sum())
    tw_sum = float(ref["tw_value"].sum())
    if tw_sum <= 0:
        return None
    return round(ga4_sum / tw_sum * 100.0, 1)


def validation_warning_count(
    val: pd.DataFrame | None,
    metric: str = DEFAULT_VALIDATION_METRIC,
) -> int:
    latest = latest_validation_rows(val, metric)
    if latest.empty:
        return 0
    return int(latest["missing_in_ga4"].fillna(False).sum())


def validation_channel_flags(val: pd.DataFrame | None) -> dict[str, str]:
    """Map channel label -> trust status for the overview table."""
    if val is None or val.empty:
        return {}
    latest = latest_validation_rows(val)
    flags: dict[str, str] = {}
    for _, row in latest.iterrows():
        ch = str(row["channel"])
        flags[ch] = "⚠ mist in GA4" if row.get("missing_in_ga4") else "OK"
    return flags
