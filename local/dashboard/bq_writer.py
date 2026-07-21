"""bq_writer.py — publish dashboard tables to BigQuery.

Loads dash_* tables into `<project>.<dataset>.<table>` (WRITE_TRUNCATE).
Looker Studio reads these tables after each bi-daily pipeline run.

Public API:
    write_to_bq(df, ...) -> str          # dash_channel_segment_monthly (legacy)
    write_all(cache_dir, run_at=...) -> list[str]
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from shared.paths import (
    BQ_DASHBOARD_DATASET,
    BQ_LOCATION,
    DEFAULT_GCP_CREDENTIALS,
    GCP_PROJECT,
    ensure_bq_dataset,
)

CACHE_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "temp_data"
_DEFAULT_CRED = DEFAULT_GCP_CREDENTIALS
BQ_DATASET = BQ_DASHBOARD_DATASET
TABLE_NAME = "dash_channel_segment_monthly"

DASH_TABLE_NAMES = (
    "dash_channel_segment_monthly",
    "dash_order_channel_monthly",
    "dash_ga4_tracking_monthly",
    "dash_channel_segment_alltime",
    "dash_clv_summary",
    "dash_overview_channels",
)


def _schema_segment_monthly():
    from google.cloud import bigquery

    F = bigquery.SchemaField
    return [
        F("channel", "STRING", mode="REQUIRED"),
        F("segment", "STRING", mode="REQUIRED"),
        F("month_date", "DATE", mode="REQUIRED"),
        F("month_label", "STRING"),
        F("horizon_index", "INT64"),
        F("is_forecast", "BOOL"),
        F("avg_clv", "FLOAT64"),
        F("avg_clv_actual", "FLOAT64"),
        F("avg_clv_forecast", "FLOAT64"),
        F("avg_clv_low", "FLOAT64"),
        F("avg_clv_high", "FLOAT64"),
        F("n_month", "INT64"),
        F("segment_customer_count", "INT64"),
        F("segment_total_clv", "FLOAT64"),
        F("channel_customer_count", "INT64"),
        F("channel_total_clv", "FLOAT64"),
        F("run_at", "TIMESTAMP"),
    ]


def _schema_order_channel_monthly():
    from google.cloud import bigquery

    F = bigquery.SchemaField
    return [
        F("channel", "STRING", mode="REQUIRED"),
        F("month_date", "DATE", mode="REQUIRED"),
        F("month_label", "STRING"),
        F("revenue", "FLOAT64"),
        F("order_count", "INT64"),
        F("customer_count", "INT64"),
        F("avg_order_value", "FLOAT64"),
        F("run_at", "TIMESTAMP"),
    ]


def _schema_ga4_tracking_monthly():
    from google.cloud import bigquery

    F = bigquery.SchemaField
    return [
        F("month_date", "DATE", mode="REQUIRED"),
        F("month_label", "STRING"),
        F("order_count", "INT64"),
        F("orders_tracked", "INT64"),
        F("orders_untracked", "INT64"),
        F("tracked_pct", "FLOAT64"),
        F("untracked_pct", "FLOAT64"),
        F("untracked_revenue", "FLOAT64"),
        F("is_latest", "BOOL"),
        F("run_at", "TIMESTAMP"),
    ]


def _schema_channel_segment_alltime():
    from google.cloud import bigquery

    F = bigquery.SchemaField
    return [
        F("channel", "STRING", mode="REQUIRED"),
        F("segment", "STRING", mode="REQUIRED"),
        F("segment_uitleg", "STRING"),
        F("segment_label", "STRING"),
        F("customers", "INT64"),
        F("total_revenue", "FLOAT64"),
        F("pct_of_channel", "FLOAT64"),
        F("avg_revenue_per_customer", "FLOAT64"),
        F("run_at", "TIMESTAMP"),
    ]


def _schema_clv_summary():
    from google.cloud import bigquery

    F = bigquery.SchemaField
    return [
        F("n_total", "INT64"),
        F("avg_clv_1m", "FLOAT64"),
        F("avg_clv_2w", "FLOAT64"),
        F("avg_clv_3m", "FLOAT64"),
        F("p_alive_mean", "FLOAT64"),
        F("growth_1m_delta", "INT64"),
        F("growth_1m_pct", "FLOAT64"),
        F("growth_3m_delta", "INT64"),
        F("growth_3m_pct", "FLOAT64"),
        F("growth_source", "STRING"),
        F("run_at", "TIMESTAMP"),
    ]


def _schema_overview_channels():
    from google.cloud import bigquery

    F = bigquery.SchemaField
    return [
        F("channel", "STRING", mode="REQUIRED"),
        F("month_date", "DATE"),
        F("month_label", "STRING"),
        F("active_customers", "INT64"),
        F("spend_per_customer", "FLOAT64"),
        F("month_revenue", "FLOAT64"),
        F("mom_clv_delta", "FLOAT64"),
        F("mom_clv_pct", "FLOAT64"),
        F("total_clv", "FLOAT64"),
        F("customers", "INT64"),
        F("run_at", "TIMESTAMP"),
    ]


TABLE_SCHEMAS: dict[str, list] = {
    "dash_channel_segment_monthly": _schema_segment_monthly(),
    "dash_order_channel_monthly": _schema_order_channel_monthly(),
    "dash_ga4_tracking_monthly": _schema_ga4_tracking_monthly(),
    "dash_channel_segment_alltime": _schema_channel_segment_alltime(),
    "dash_clv_summary": _schema_clv_summary(),
    "dash_overview_channels": _schema_overview_channels(),
}


def _schema():
    """Backward-compatible alias for dash_channel_segment_monthly."""
    return TABLE_SCHEMAS["dash_channel_segment_monthly"]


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


def _ensure_dataset(
    client,
    dataset: str = BQ_DATASET,
    project: str = GCP_PROJECT,
) -> None:
    ensure_bq_dataset(dataset=dataset)


def _coerce_segment_monthly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month_date"] = pd.to_datetime(df["month_date"], errors="coerce").dt.date
    for c in ("horizon_index", "n_month", "segment_customer_count", "channel_customer_count"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    for c in (
        "avg_clv", "avg_clv_actual", "avg_clv_forecast", "avg_clv_low",
        "avg_clv_high", "segment_total_clv", "channel_total_clv",
    ):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "is_forecast" in df.columns:
        df["is_forecast"] = df["is_forecast"].fillna(False).astype(bool)
    if "run_at" in df.columns:
        df["run_at"] = pd.to_datetime(df["run_at"], utc=True, errors="coerce")
    return df


def _coerce_table(df: pd.DataFrame, table: str) -> pd.DataFrame:
    df = df.copy()
    schema = TABLE_SCHEMAS[table]
    col_names = [f.name for f in schema]

    for field in schema:
        name, dtype = field.name, field.field_type
        if name not in df.columns:
            continue
        if dtype == "DATE":
            df[name] = pd.to_datetime(df[name], errors="coerce").dt.date
        elif dtype == "TIMESTAMP":
            df[name] = pd.to_datetime(df[name], utc=True, errors="coerce")
        elif dtype == "INT64":
            df[name] = pd.to_numeric(df[name], errors="coerce").astype("Int64")
        elif dtype == "FLOAT64":
            df[name] = pd.to_numeric(df[name], errors="coerce")
        elif dtype == "BOOL":
            df[name] = df[name].fillna(False).astype(bool)
        elif dtype == "STRING":
            df[name] = df[name].astype(str).where(df[name].notna(), None)

    return df[[c for c in col_names if c in df.columns]]


COERCE_FNS = {
    "dash_channel_segment_monthly": _coerce_segment_monthly,
}


def _coerce(df: pd.DataFrame, table: str = TABLE_NAME) -> pd.DataFrame:
    fn = COERCE_FNS.get(table, lambda d: _coerce_table(d, table))
    return fn(df)


def _write_table(
    df: pd.DataFrame,
    table: str,
    project: str = GCP_PROJECT,
    dataset: str = BQ_DATASET,
    credentials_path: Path | None = _DEFAULT_CRED,
    run_at: datetime | pd.Timestamp | str | None = None,
) -> str:
    from google.cloud import bigquery

    if table not in TABLE_SCHEMAS:
        raise ValueError(f"Unknown table: {table}")

    df = df.copy()
    if run_at is not None:
        ts = pd.Timestamp(run_at)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        df["run_at"] = ts
    elif "run_at" not in df.columns:
        df["run_at"] = pd.Timestamp.now(tz="UTC")

    df = _coerce(df, table)
    schema = TABLE_SCHEMAS[table]
    df = df[[f.name for f in schema if f.name in df.columns]]
    # Ensure all schema columns present (nullable)
    for field in schema:
        if field.name not in df.columns:
            df[field.name] = pd.NA
    df = df[[f.name for f in schema]]

    client = _make_client(credentials_path)
    _ensure_dataset(client, dataset=dataset, project=project)
    table_id = f"{project}.{dataset}.{table}"
    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    client.load_table_from_dataframe(df, table_id, job_config=job_config).result()
    print(f"Loaded {len(df):,} rows -> {table_id}")
    return table_id


def write_to_bq(
    df: pd.DataFrame,
    project: str = GCP_PROJECT,
    dataset: str = BQ_DATASET,
    table: str = TABLE_NAME,
    credentials_path: Path | None = _DEFAULT_CRED,
    run_at: str | None = None,
) -> str:
    """Load one dashboard DataFrame into BigQuery (WRITE_TRUNCATE). Returns table id."""
    return _write_table(
        df, table, project=project, dataset=dataset,
        credentials_path=credentials_path, run_at=run_at,
    )


def write_dataframes(
    tables: dict[str, pd.DataFrame],
    project: str = GCP_PROJECT,
    dataset: str = BQ_DATASET,
    credentials_path: Path | None = _DEFAULT_CRED,
    run_at: datetime | pd.Timestamp | str | None = None,
) -> list[str]:
    """Write a dict of name→DataFrame directly to BigQuery without parquet intermediary."""
    loaded: list[str] = []
    for table, df in tables.items():
        if table not in TABLE_SCHEMAS:
            print(f"  WARNING: {table} has no schema — skipping")
            continue
        try:
            table_id = _write_table(
                df, table, project=project, dataset=dataset,
                credentials_path=credentials_path, run_at=run_at,
            )
            loaded.append(table_id)
        except Exception as exc:
            print(f"  WARNING: {table} BQ write failed — {exc}")
    return loaded


def write_all(
    cache_dir: Path = CACHE_DIR,
    project: str = GCP_PROJECT,
    dataset: str = BQ_DATASET,
    credentials_path: Path | None = _DEFAULT_CRED,
    run_at: datetime | pd.Timestamp | str | None = None,
) -> list[str]:
    """Load all dash_* parquets from cache_dir into BigQuery. Skips absent optional tables."""
    loaded: list[str] = []
    for table in DASH_TABLE_NAMES:
        path = cache_dir / f"{table}.parquet"
        if not path.exists():
            if table == "dash_clv_summary":
                print(f"  Skipping {table} — parquet absent (clv_scores not built)")
                continue
            print(f"  WARNING: {path.name} absent — skipping")
            continue
        df = pd.read_parquet(path)
        table_id = _write_table(
            df, table, project=project, dataset=dataset,
            credentials_path=credentials_path, run_at=run_at,
        )
        loaded.append(table_id)
    return loaded


def main() -> None:
    import sys

    if __package__ is None or __package__ == "":
        _root = Path(__file__).resolve().parents[1]
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))

    write_all(CACHE_DIR)


if __name__ == "__main__":
    main()
