"""Load dash_channel_segment_monthly from local parquet or BigQuery."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from shared.paths import BQ_LOCATION, CACHE_DIR, GCP_PROJECT, bq_table  # noqa: F401

PARQUET_PATH = CACHE_DIR / "dash_channel_segment_monthly.parquet"
TABLE = bq_table("dash_channel_segment_monthly")
_DEFAULT_CRED = CACHE_DIR.parent / "API_keys" / "moodies-475114-b7890036b01f.json"


def load_dashboard(source: str | None = None) -> pd.DataFrame:
    """Load dashboard table. source: 'parquet' | 'bigquery' | None (auto)."""
    src = source or os.environ.get("DASH_DATA_SOURCE", "auto")
    if src == "parquet" or (src == "auto" and PARQUET_PATH.exists()):
        df = pd.read_parquet(PARQUET_PATH)
    elif src == "bigquery" or src == "auto":
        df = _load_bq()
    else:
        raise FileNotFoundError(
            f"No dashboard data at {PARQUET_PATH}. Run: python -m dashboard.build_all"
        )
    df["month_date"] = pd.to_datetime(df["month_date"])
    return df


def _load_bq() -> pd.DataFrame:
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
        client = bigquery.Client(project=GCP_PROJECT, credentials=creds, location=BQ_LOCATION)
    elif _DEFAULT_CRED.exists():
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_file(
            str(_DEFAULT_CRED),
            scopes=[
                "https://www.googleapis.com/auth/bigquery",
                "https://www.googleapis.com/auth/cloud-platform",
            ],
        )
        client = bigquery.Client(project=GCP_PROJECT, credentials=creds, location=BQ_LOCATION)
    else:
        client = bigquery.Client(project=GCP_PROJECT, location=BQ_LOCATION)
    return client.query(f"SELECT * FROM `{TABLE}`").to_dataframe()


# Re-exports for backward compatibility (aggregation logic lives in aggregations.py)
from dashboard.aggregations import (  # noqa: E402
    channel_summary,
    current_and_prior_month,
    monthly_channel_overview,
    segment_counts,
    segment_value,
)
from dashboard.validation_loader import load_validation, validation_channel_flags  # noqa: E402

__all__ = [
    "CACHE_DIR",
    "PARQUET_PATH",
    "load_dashboard",
    "load_validation",
    "channel_summary",
    "segment_counts",
    "segment_value",
    "monthly_channel_overview",
    "validation_channel_flags",
    "current_and_prior_month",
]
