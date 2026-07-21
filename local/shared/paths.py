"""Canonical workspace paths and BigQuery client factory.

Tests monkeypatch ``CACHE_DIR`` here instead of per-module constants.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT: Path = REPO_ROOT.parent
CACHE_DIR: Path = WORKSPACE_ROOT / "data" / "temp_data"
API_KEYS_DIR: Path = WORKSPACE_ROOT / "data" / "API_keys"
DEFAULT_GCP_CREDENTIALS: Path = API_KEYS_DIR / "moodies-475114-b7890036b01f.json"

GCP_PROJECT = "moodies-475114"
GA4_DATASET = "analytics_293136481"
# Everything (pipeline + dashboard + validation) writes to ONE dataset so all
# tables live together in moodies-475114.Moodies. Pinned (no env override) so a
# stray Cloud Run env var can never split tables across datasets.
BQ_PIPELINE_DATASET = "Moodies"
BQ_DASHBOARD_DATASET = "Moodies"
BQ_LOCATION = "europe-west1"


def bq_table(table: str, *, dataset: str = BQ_DASHBOARD_DATASET) -> str:
    """Fully-qualified BigQuery table id."""
    return f"{GCP_PROJECT}.{dataset}.{table}"


def ensure_bq_dataset(dataset: str = BQ_DASHBOARD_DATASET, credentials_path: Path | None = None) -> None:
    """Create BigQuery dataset if missing (idempotent)."""
    from google.cloud import bigquery

    client = bq_client(credentials_path)
    ref = bigquery.DatasetReference(GCP_PROJECT, dataset)
    try:
        client.get_dataset(ref)
    except Exception:
        try:
            ds = bigquery.Dataset(ref)
            ds.location = BQ_LOCATION
            client.create_dataset(ds, exists_ok=True)
        except Exception as exc:
            raise RuntimeError(
                f"Dataset {GCP_PROJECT}.{dataset} not found and could not be created "
                f"({exc}). Create it in GCP Console or set BQ_DASHBOARD_DATASET=Moodies."
            ) from exc


_BQ_SCOPES = [
    "https://www.googleapis.com/auth/bigquery",
    "https://www.googleapis.com/auth/cloud-platform",
]


def bq_client(credentials_path: Path | None = None):
    """BigQuery client — service account file locally, ADC on Cloud Run."""
    from google.cloud import bigquery

    cred_path = credentials_path or DEFAULT_GCP_CREDENTIALS
    if cred_path and Path(cred_path).exists():
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_file(
            str(cred_path),
            scopes=_BQ_SCOPES,
        )
        return bigquery.Client(project=GCP_PROJECT, credentials=creds, location=BQ_LOCATION)
    return bigquery.Client(project=GCP_PROJECT, location=BQ_LOCATION)
