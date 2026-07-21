"""channel_validation_bq.py — publish GA4 vs TW validation to the dashboard dataset.

Table: moodies-475114.Moodies.channel_completeness_report
WRITE_TRUNCATE — one snapshot per pipeline run (Looker reads latest run_at).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from shared.paths import (
    BQ_DASHBOARD_DATASET,
    BQ_LOCATION,
    CACHE_DIR,
    DEFAULT_GCP_CREDENTIALS,
    GCP_PROJECT,
    ensure_bq_dataset,
)

_DEFAULT_CRED = DEFAULT_GCP_CREDENTIALS
BQ_DATASET = BQ_DASHBOARD_DATASET
TABLE_NAME = "channel_completeness_report"


def _schema():
    from google.cloud import bigquery

    F = bigquery.SchemaField
    return [
        F("channel", "STRING", mode="REQUIRED"),
        F("metric", "STRING"),
        F("ga4_value", "FLOAT64"),
        F("tw_value", "FLOAT64"),
        F("abs_gap", "FLOAT64"),
        F("pct_gap", "FLOAT64"),
        F("coverage_pct", "FLOAT64"),
        F("missing_in_ga4", "BOOL"),
        F("missing_in_tw", "BOOL"),
        F("window_days", "INT64"),
        F("run_at", "TIMESTAMP"),
    ]


def _make_client(credentials_path: Path | None):
    from google.cloud import bigquery

    if credentials_path and Path(credentials_path).exists():
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_file(
            str(credentials_path),
            scopes=[
                "https://www.googleapis.com/auth/bigquery",
                "https://www.googleapis.com/auth/cloud-platform",
            ],
        )
        return bigquery.Client(project=GCP_PROJECT, credentials=creds, location=BQ_LOCATION)
    return bigquery.Client(project=GCP_PROJECT, location=BQ_LOCATION)


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("ga4_value", "tw_value", "abs_gap", "pct_gap", "coverage_pct"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["window_days"] = pd.to_numeric(df["window_days"], errors="coerce").astype("Int64")
    for c in ("missing_in_ga4", "missing_in_tw"):
        df[c] = df[c].fillna(False).astype(bool)
    if "run_at" in df.columns:
        df["run_at"] = pd.to_datetime(df["run_at"], utc=True, errors="coerce")
    return df


def write_to_bq(
    df: pd.DataFrame,
    project: str = GCP_PROJECT,
    dataset: str = BQ_DATASET,
    table: str = TABLE_NAME,
    credentials_path: Path | None = _DEFAULT_CRED,
) -> str:
    """Load validation snapshot into BigQuery (WRITE_TRUNCATE). Returns table id."""
    from google.cloud import bigquery

    df = _coerce(df.copy())
    schema = _schema()
    df = df[[f.name for f in schema]]

    client = _make_client(credentials_path)
    ensure_bq_dataset(dataset=dataset)
    table_id = f"{project}.{dataset}.{table}"
    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    client.load_table_from_dataframe(df, table_id, job_config=job_config).result()
    return table_id
