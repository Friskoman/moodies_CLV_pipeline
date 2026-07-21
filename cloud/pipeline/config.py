import os


class Config:
    # ── Shopify ───────────────────────────────────────────────────────────────
    SHOP_DOMAIN   = os.environ.get("SHOP_DOMAIN",   "moodies-undies.myshopify.com")
    ACCESS_TOKEN  = os.environ.get("SHOPIFY_ACCESS_TOKEN", "")
    API_VERSION   = "2025-01"

    # "start"  → full bulk pipeline (customers + orders + line items)
    # "resume" → resume an already-running bulk operation
    # "skip"   → load from local parquet cache (for local re-runs only)
    SHOPIFY_MODE  = os.environ.get("SHOPIFY_MODE", "start")
    FETCH_JOURNEY = os.environ.get("FETCH_JOURNEY", "false").lower() == "true"
    MAX_ROWS      = None        # None = all customers
    POLL_INTERVAL = 60          # seconds between bulk operation status polls
    SAVE_PATH     = os.environ.get("SAVE_PATH", "/tmp/moodies_cache")

    # ── Google Cloud / BigQuery ───────────────────────────────────────────────
    # In Cloud Run: leave CREDENTIALS_PATH unset — the attached service account
    # is picked up automatically via Application Default Credentials (ADC).
    # In local dev: set CREDENTIALS_PATH to your service account JSON key file.
    CREDENTIALS_PATH = os.environ.get("CREDENTIALS_PATH")   # None = use ADC

    GCP_PROJECT_ID  = os.environ.get("GCP_PROJECT_ID",  "moodies-475114")
    GA4_PROPERTY_ID = os.environ.get("GA4_PROPERTY_ID", "293136481")
    GA4_BQ_DATASET  = os.environ.get("GA4_BQ_DATASET",  "analytics_293136481")
    # All pipeline + dashboard + validation tables live in ONE dataset:
    # moodies-475114.Moodies. Pinned (no env override) so a stray Cloud Run
    # env var can never split tables across datasets.
    BQ_DATASET      = "Moodies"
    BQ_LOCATION     = os.environ.get("BQ_LOCATION",     "europe-west1")
    # GA4_NUM_DAYS is used only as the fallback for the very first pipeline run.
    # After that, the pipeline auto-calculates days since the last successful run.
    # Override via env var if you want to force a specific window (e.g. GA4_NUM_DAYS=30).
    GA4_NUM_DAYS    = int(os.environ.get("GA4_NUM_DAYS", "30"))

    # ── Klaviyo ───────────────────────────────────────────────────────────────
    # In Cloud Run: set KLAVIYO_PRIVATE_KEY as a Secret Manager secret.
    # In local dev: leave unset — KlaviyoClient falls back to the JSON key file.
    KLAVIYO_PRIVATE_KEY    = os.environ.get("KLAVIYO_PRIVATE_KEY", "")
    # Rolling window for Klaviyo event fetch. Defaults to 365 days to keep
    # Cloud Run execution well within the 1-hour timeout.
    KLAVIYO_SINCE_DAYS     = int(os.environ.get("KLAVIYO_SINCE_DAYS", "30"))

    # ── GCS CLV score parquets ────────────────────────────────────────────────
    # Bucket and prefix where clv_scores.parquet / ml_clv_rf.parquet /
    # ml_clv_xgboost.parquet are uploaded after local research runs.
    # If GCS_BUCKET is empty, pipeline reads from SAVE_PATH (local fallback).
    GCS_BUCKET             = os.environ.get("GCS_BUCKET", "")
    GCS_CLV_SCORES_PREFIX  = os.environ.get("GCS_CLV_SCORES_PREFIX", "clv_scores/")

    # ── GCS CLV model bundles (pickles) ───────────────────────────────────────
    # Prefix where the pickled inference bundles live:
    #   clv_bgnbd_bundle.pkl, ml_clv_rf_bundle.pkl, ml_clv_xgboost_bundle.pkl,
    #   inference_encoders.pkl
    # Uploaded once after a local research run. The cloud loads these and runs
    # inference on fresh BigQuery data — no score parquets are transferred.
    GCS_MODELS_PREFIX      = os.environ.get("GCS_MODELS_PREFIX", "models/")
