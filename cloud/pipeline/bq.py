"""
bq.py — BigQuery data manager for the customer segmentation pipeline.

Owns all three schema layers:
  Layer 1 (raw_shopify_*)              — WRITE_TRUNCATE. Shopify bulk always pulls full dataset.
  Layer 1 (raw_ga4_events/paths)       — UPSERT on (user_pseudo_id, session_id). Archive: historical sessions kept forever.
  Layer 1 (raw_ga4_pages)              — WRITE_TRUNCATE. Page traffic aggregates, no session key.
  Layer 2 (stg_*)   — WRITE_TRUNCATE each run. Always reflects latest state.
  Layer 3 (feat_*)  — WRITE_TRUNCATE each run. ML-ready feature table.

BQ-specific design choices vs the old SQLite schema:
  - No lookup/dimension tables. BQ columnar storage compresses repeated
    strings (e.g. "tiktok", "paid") natively — normalisation adds join cost
    without storage benefit.
  - No vertical partitioning. BQ already stores data column-by-column.
  - BOOL for boolean flags, FLOAT64 for decimals, TIMESTAMP for datetimes.
  - Tables are range-partitioned by date and clustered by the columns most
    commonly used in WHERE / JOIN — this is BQ's equivalent of indexes.
"""

import re
from datetime import datetime, timezone

import pandas as pd
from google.cloud import bigquery
from google.oauth2 import service_account

# ── Channel / platform helpers ─────────────────────────────────────────────────

_PLATFORM_FRAGMENTS = {
    "tiktok": "tiktok", "tt": "tiktok",
    "instagram": "instagram", "ig": "instagram",
    "facebook": "facebook", "fb": "facebook", "meta": "facebook",
    "google": "google", "bing": "bing", "pinterest": "pinterest",
    "snapchat": "snapchat", "youtube": "youtube", "yt": "youtube",
    "email": "email", "klaviyo": "email",
}
_PAID_MEDIUMS    = {"cpc", "paid", "paid_social", "paidsocial", "ppc", "display", "paid_search"}
_ORGANIC_MEDIUMS = {"organic", "social", "referral", "seo", "email"}


def _classify_channel(utm_source, utm_medium, source_name) -> tuple[str, str]:
    import math
    def _safe(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        return str(v).lower()
    src = _safe(utm_source)
    med = _safe(utm_medium)
    sn  = _safe(source_name)
    if sn == "pos":
        return "in_store", "offline"
    if med in _PAID_MEDIUMS:
        channel_type = "paid"
    elif med in _ORGANIC_MEDIUMS:
        channel_type = "organic"
    elif not src and not med:
        channel_type = "direct"
    else:
        channel_type = "unknown"
    for fragment, platform in _PLATFORM_FRAGMENTS.items():
        if fragment in src:
            channel = f"{platform}_{channel_type}" if channel_type != "direct" else platform
            return channel, channel_type
    return ("direct", "direct") if not src else (src, channel_type)


def _platform_name(utm_source, utm_medium) -> str | None:
    combined = f"{(utm_source if isinstance(utm_source, str) else '').lower()} {(utm_medium if isinstance(utm_medium, str) else '').lower()}"
    for fragment, platform in _PLATFORM_FRAGMENTS.items():
        if fragment in combined:
            return platform
    return None


def _normalise_code(code: str) -> str:
    return re.sub(r"[\s\-_]", "", code.strip().lower())


# ── Schema definitions ─────────────────────────────────────────────────────────

def _f(name: str, ftype: str, required: bool = False) -> bigquery.SchemaField:
    return bigquery.SchemaField(name, ftype, mode="REQUIRED" if required else "NULLABLE")


# Each entry: (schema, partition_field, cluster_fields, write_disposition)
_TABLES: dict[str, dict] = {

    # ── Layer 1: Raw ──────────────────────────────────────────────────────────

    "raw_shopify_customers": {
        "schema": [
            _f("fetched_at",            "TIMESTAMP", required=True),
            _f("customer_id",           "STRING",    required=True),
            _f("first_name",            "STRING"),
            _f("last_name",             "STRING"),
            _f("email",                 "STRING"),
            _f("phone",                 "STRING"),
            _f("number_of_orders",      "INT64"),
            _f("total_spent",           "FLOAT64"),
            _f("email_marketing_state", "STRING"),
            _f("sms_marketing_state",   "STRING"),
            _f("country_code",          "STRING"),
            _f("city",                  "STRING"),
            _f("zip",                   "STRING"),
            _f("tags",                  "STRING"),
            _f("verified_email",        "BOOL"),
            _f("created_at",            "TIMESTAMP"),
            _f("updated_at",            "TIMESTAMP"),
        ],
        "partition_field": "created_at",
        "cluster_fields":  ["customer_id"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    "raw_shopify_orders": {
        "schema": [
            _f("fetched_at",              "TIMESTAMP", required=True),
            _f("order_id",                "STRING",    required=True),
            _f("customer_id",             "STRING"),
            _f("order_name",              "STRING"),
            _f("guest_email",             "STRING"),
            _f("order_created_at",        "TIMESTAMP"),
            _f("order_cancelled_at",      "TIMESTAMP"),
            _f("cancel_reason",           "STRING"),
            _f("total_price",             "FLOAT64"),
            _f("total_discounts",         "FLOAT64"),
            _f("total_shipping",          "FLOAT64"),
            _f("total_tax",               "FLOAT64"),
            _f("total_refunded",          "FLOAT64"),
            _f("financial_status",        "STRING"),
            _f("fulfillment_status",      "STRING"),
            _f("return_status",           "STRING"),
            _f("source_name",             "STRING"),
            _f("discount_codes",          "STRING"),
            _f("shipping_country_code",   "STRING"),
            _f("referrer_url",            "STRING"),
            _f("landing_page_url",        "STRING"),
            _f("journey_moments_count",   "INT64"),
            _f("customer_order_index",    "INT64"),
            _f("first_visit_at",          "TIMESTAMP"),
            _f("first_visit_source",      "STRING"),
            _f("first_visit_source_type", "STRING"),
            _f("first_utm_source",        "STRING"),
            _f("first_utm_medium",        "STRING"),
            _f("first_utm_campaign",      "STRING"),
            _f("last_visit_at",           "TIMESTAMP"),
            _f("last_visit_source",       "STRING"),
            _f("last_visit_source_type",  "STRING"),
            _f("last_utm_source",         "STRING"),
            _f("last_utm_medium",         "STRING"),
            _f("last_utm_campaign",       "STRING"),
            _f("fulfillment_created_at",  "TIMESTAMP"),
            _f("tracking_numbers",        "STRING"),
            _f("transaction_gateways",    "STRING"),
        ],
        "partition_field": "order_created_at",
        "cluster_fields":  ["customer_id"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    "raw_shopify_line_items": {
        "schema": [
            _f("fetched_at",            "TIMESTAMP", required=True),
            _f("line_item_id",          "STRING",    required=True),
            _f("order_id",              "STRING",    required=True),
            _f("product_id",            "STRING"),
            _f("product_title",         "STRING"),
            _f("product_type",          "STRING"),
            _f("product_tags",          "STRING"),
            _f("variant_id",            "STRING"),
            _f("variant_title",         "STRING"),
            _f("variant_price",         "FLOAT64"),
            _f("sku",                   "STRING"),
            _f("quantity",              "INT64"),
            _f("discounted_unit_price", "FLOAT64"),
            _f("total_discount",        "FLOAT64"),
        ],
        "partition_field": "fetched_at",
        "cluster_fields":  ["order_id"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    "raw_ga4_events": {
        "schema": [
            _f("fetched_at",      "TIMESTAMP", required=True),
            _f("user_pseudo_id",  "STRING"),
            _f("session_id",      "INT64"),
            _f("device_category", "STRING"),
            _f("source",          "STRING"),
            _f("medium",          "STRING"),
            _f("user_id",         "STRING"),
            _f("funnel_depth",    "INT64"),
            _f("funnel_score",    "FLOAT64"),
            _f("event_count",     "INT64"),
            _f("unique_events",   "INT64"),
            _f("reached_checkout","BOOL"),
            _f("converted",       "BOOL"),
        ],
        "partition_field": "fetched_at",
        "cluster_fields":  ["user_pseudo_id", "session_id"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    "raw_ga4_pages": {
        "schema": [
            _f("fetched_at",                  "TIMESTAMP", required=True),
            _f("page_path",                   "STRING",    required=True),
            _f("page_title",                  "STRING"),
            _f("device_category",             "STRING",    required=True),
            _f("sessions",                    "INT64"),
            _f("engaged_sessions",            "INT64"),
            _f("bounce_rate",                 "FLOAT64"),
            _f("avg_engagement_time_seconds", "FLOAT64"),
        ],
        "partition_field": "fetched_at",
        "cluster_fields":  ["device_category"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    "raw_ga4_session_paths": {
        "schema": [
            _f("fetched_at",          "TIMESTAMP", required=True),
            _f("user_pseudo_id",      "STRING"),
            _f("session_id",          "INT64"),
            _f("raw_page_path_json",  "STRING"),
        ],
        "partition_field": "fetched_at",
        "cluster_fields":  ["user_pseudo_id", "session_id"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    # ── Layer 2: Staging ──────────────────────────────────────────────────────

    "stg_customer_profiles": {
        "schema": [
            _f("customer_id",                "STRING"),
            _f("email",                      "STRING"),
            _f("first_name",                 "STRING"),
            _f("last_name",                  "STRING"),
            _f("country_code",               "STRING"),
            _f("city",                       "STRING"),
            _f("tags",                       "STRING"),
            _f("email_marketing_subscribed", "BOOL"),
            _f("verified_email",             "BOOL"),
            _f("number_of_orders",           "INT64"),
            _f("total_spent",                "FLOAT64"),
            _f("avg_order_value",            "FLOAT64"),
            _f("total_discounts_used",       "FLOAT64"),
            _f("last_order_at",              "TIMESTAMP"),
            _f("days_since_last_order",      "INT64"),
            _f("first_order_at",             "TIMESTAMP"),
            _f("customer_age_days",          "INT64"),
            _f("orders_per_month",           "FLOAT64"),
            _f("cohort_month",               "STRING"),
            _f("is_returning_customer",      "BOOL"),
            _f("has_used_discount",          "BOOL"),
            _f("updated_at",                 "TIMESTAMP"),
        ],
        "partition_field": None,
        "cluster_fields":  ["customer_id"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    "stg_order_attribution": {
        "schema": [
            _f("order_id",               "STRING"),
            _f("customer_id",            "STRING"),
            _f("guest_email",            "STRING"),
            _f("order_created_at",       "TIMESTAMP"),
            _f("customer_order_index",   "INT64"),
            _f("total_price",            "FLOAT64"),
            _f("total_discounts",        "FLOAT64"),
            _f("financial_status",       "STRING"),
            _f("return_status",          "STRING"),
            _f("acquisition_channel",    "STRING"),
            _f("acquisition_channel_type","STRING"),
            _f("social_platform",        "STRING"),
            _f("first_utm_source",       "STRING"),
            _f("first_utm_medium",       "STRING"),
            _f("first_utm_campaign",     "STRING"),
            _f("last_utm_source",        "STRING"),
            _f("last_utm_medium",        "STRING"),
            _f("last_utm_campaign",      "STRING"),
            _f("discount_codes_raw",     "STRING"),
            _f("has_discount",           "BOOL"),
            _f("referrer_url",           "STRING"),
            _f("landing_page_url",       "STRING"),
            _f("journey_moments_count",  "INT64"),
            _f("fulfillment_created_at", "TIMESTAMP"),
            _f("fulfillment_days",       "INT64"),
            _f("transaction_gateways",   "STRING"),
            _f("updated_at",             "TIMESTAMP"),
        ],
        "partition_field": "order_created_at",
        "cluster_fields":  ["customer_id", "social_platform"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    "stg_discount_code_usage": {
        "schema": [
            _f("order_id",                 "STRING"),
            _f("customer_id",              "STRING"),
            _f("order_created_at",         "TIMESTAMP"),
            _f("discount_code",            "STRING"),
            _f("discount_code_normalised", "STRING"),
            _f("total_price",              "FLOAT64"),
            _f("total_discounts",          "FLOAT64"),
            _f("social_platform",          "STRING"),
            _f("acquisition_channel_type", "STRING"),
        ],
        "partition_field": None,
        "cluster_fields":  ["discount_code"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    # Manually populated — never truncated by the pipeline.
    "stg_influencer_deals": {
        "schema": [
            _f("discount_code",       "STRING"),
            _f("influencer_handle",   "STRING"),
            _f("platform",            "STRING"),
            _f("campaign_name",       "STRING"),
            _f("campaign_start_date", "DATE"),
            _f("campaign_end_date",   "DATE"),
            _f("deal_type",           "STRING"),
            _f("notes",               "STRING"),
        ],
        "partition_field": None,
        "cluster_fields":  ["discount_code"],
        "write":           None,   # never written by pipeline; create-only
    },

    "stg_session_features": {
        "schema": [
            _f("user_pseudo_id",   "STRING"),
            _f("session_id",       "INT64"),
            _f("user_id",          "STRING"),
            _f("device_category",  "STRING"),
            _f("source",           "STRING"),
            _f("medium",           "STRING"),
            _f("funnel_depth",     "INT64"),
            _f("funnel_score",     "FLOAT64"),
            _f("event_count",      "INT64"),
            _f("unique_events",    "INT64"),
            _f("reached_checkout", "BOOL"),
            _f("converted",        "BOOL"),
            _f("session_path",     "STRING"),
            _f("has_ga4_path",     "BOOL"),
            _f("engagement_ratio", "FLOAT64"),
            _f("avg_bounce_rate",  "FLOAT64"),
            _f("avg_engagement_s", "FLOAT64"),
            _f("fetched_at",       "TIMESTAMP"),
        ],
        "partition_field": "fetched_at",
        "cluster_fields":  ["user_pseudo_id", "session_id"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    # ── Layer 3: Feature table ────────────────────────────────────────────────

    "feat_customer_segments": {
        "schema": [
            _f("customer_id",              "STRING"),
            _f("email",                    "STRING"),
            _f("is_guest",                 "BOOL"),
            _f("recency_days",             "INT64"),
            _f("frequency",                "INT64"),
            _f("monetary",                 "FLOAT64"),
            _f("rfm_r_score",              "INT64"),
            _f("rfm_f_score",              "INT64"),
            _f("rfm_m_score",              "INT64"),
            _f("rfm_total_score",          "INT64"),
            _f("rfm_segment",              "STRING"),
            _f("avg_funnel_depth",         "FLOAT64"),
            _f("avg_funnel_score",         "FLOAT64"),
            _f("sessions_total",           "INT64"),
            _f("sessions_converted",       "INT64"),
            _f("conversion_rate",          "FLOAT64"),
            _f("avg_event_count",          "FLOAT64"),
            _f("avg_engagement_s",         "FLOAT64"),
            _f("primary_device",           "STRING"),
            _f("acquisition_channel",      "STRING"),
            _f("acquisition_channel_type", "STRING"),
            _f("social_platform",          "STRING"),
            _f("first_utm_source",         "STRING"),
            _f("first_utm_campaign",       "STRING"),
            _f("has_used_discount",        "BOOL"),
            _f("discount_order_share",     "FLOAT64"),
            _f("top_discount_code",        "STRING"),
            _f("linked_influencer_handle", "STRING"),
            _f("linked_influencer_platform","STRING"),
            _f("behaviour_segment",        "STRING"),
            _f("channel_segment",          "STRING"),
            _f("combined_segment",         "STRING"),
            _f("pipeline_run_at",          "TIMESTAMP"),
            _f("rfm_calculated_at",        "TIMESTAMP"),
        ],
        "partition_field": None,
        "cluster_fields":  ["behaviour_segment"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    # ── Pipeline audit log ────────────────────────────────────────────────────

    "pipeline_runs": {
        "schema": [
            _f("started_at",     "TIMESTAMP"),
            _f("finished_at",    "TIMESTAMP"),
            _f("status",         "STRING"),
            _f("shopify_rows",   "INT64"),
            _f("ga4_event_rows", "INT64"),
            _f("feature_rows",   "INT64"),
            _f("notes",          "STRING"),
        ],
        "partition_field": "started_at",
        "cluster_fields":  None,
        "write":           bigquery.WriteDisposition.WRITE_APPEND,
    },

    # ── Channel CLV forecast ──────────────────────────────────────────────────

    "feat_channel_clv_forecast": {
        "schema": [
            _f("run_at",               "TIMESTAMP", required=True),
            _f("channel_name",         "STRING",    required=True),
            _f("rf_tier",              "STRING",    required=True),
            _f("customer_count",       "INT64"),
            _f("clv_2w",               "FLOAT64"),
            _f("clv_1m",               "FLOAT64"),
            _f("clv_3m",               "FLOAT64"),
            _f("clv_3m_low",           "FLOAT64"),
            _f("clv_3m_high",          "FLOAT64"),
            _f("confidence_label",     "STRING"),
            _f("clv_range_low",        "FLOAT64"),
            _f("clv_range_high",       "FLOAT64"),
            _f("tw_ltv_benchmark",     "FLOAT64"),
            _f("tw_vs_model_delta_pct","FLOAT64"),
            _f("tw_fetch_status",      "STRING"),
        ],
        "partition_field": "run_at",
        "cluster_fields":  ["channel_name"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },

    # ── Customer CLV scores (one row per customer, WRITE_TRUNCATE) ────────────

    "feat_customer_clv": {
        "schema": [
            _f("customer_id",               "STRING",  required=True),
            _f("email",                     "STRING"),
            _f("recency_days",              "INT64"),
            _f("frequency",                 "INT64"),
            _f("monetary",                  "FLOAT64"),
            _f("avg_order_value",           "FLOAT64"),
            _f("discount_ratio",            "FLOAT64"),
            _f("has_returned",              "BOOL"),
            _f("tenure",                    "INT64"),
            _f("acquisition_channel",       "STRING"),
            _f("first_order_date",          "DATE"),
            _f("total_opens",               "INT64"),
            _f("total_clicks",              "INT64"),
            _f("total_bounces",             "INT64"),
            _f("total_unsubscribes",        "INT64"),
            _f("total_spam_complaints",     "INT64"),
            _f("click_to_open_rate",        "FLOAT64"),
            _f("days_since_last_open",      "INT64"),
            _f("campaign_count",            "INT64"),
            _f("clv_bgnbd_2w",              "FLOAT64"),
            _f("clv_bgnbd_1m",              "FLOAT64"),
            _f("clv_bgnbd_12m",             "FLOAT64"),
            _f("p_alive",                   "FLOAT64"),
            _f("predicted_revenue_12m_rf",  "FLOAT64"),
            _f("predicted_revenue_12m_xgb", "FLOAT64"),
            _f("predicted_clv_tier",        "STRING"),
        ],
        "partition_field": None,
        "cluster_fields":  ["acquisition_channel"],
        "write":           bigquery.WriteDisposition.WRITE_TRUNCATE,
    },
}


# ── BQ class ───────────────────────────────────────────────────────────────────

class BQ:
    """Manages all BigQuery reads and writes across the three schema layers."""

    def __init__(
        self,
        credentials_path: str,
        gcp_project: str,
        bq_dataset: str,
        bq_location: str = "europe-west1",
    ):
        self.project  = gcp_project
        self.dataset  = bq_dataset
        self.location = bq_location
        self._client  = self._make_client(credentials_path)

    def _make_client(self, credentials_path: str | None) -> bigquery.Client:
        if credentials_path:
            credentials = service_account.Credentials.from_service_account_file(
                credentials_path,
                scopes=[
                    "https://www.googleapis.com/auth/bigquery",
                    "https://www.googleapis.com/auth/cloud-platform",
                ],
            )
            return bigquery.Client(
                project=self.project,
                credentials=credentials,
                location=self.location,
            )
        # No credentials_path → use Application Default Credentials (Cloud Run)
        return bigquery.Client(project=self.project, location=self.location)

    def _ref(self, table_name: str) -> str:
        return f"{self.project}.{self.dataset}.{table_name}"

    # ── Table creation ────────────────────────────────────────────────────────

    def ensure_tables(self) -> None:
        """Create all tables with correct schema, partitioning, and clustering.
        If a table already exists but has outdated clustering fields, it is
        dropped and recreated automatically."""
        from google.api_core.exceptions import NotFound
        for name, cfg in _TABLES.items():
            ref = self._ref(name)
            want_cluster = cfg["cluster_fields"] or []

            # Check whether the existing table has the right clustering
            try:
                existing = self._client.get_table(ref)
                existing_cluster = list(existing.clustering_fields or [])
                if existing_cluster != want_cluster:
                    print(f"  [ensure_tables] {name}: clustering mismatch "
                          f"({existing_cluster} → {want_cluster}), recreating table…")
                    self._client.delete_table(ref)
                    raise NotFound("deleted for recreation")
                continue  # table is fine
            except NotFound:
                pass  # table doesn't exist (or was just deleted) — create it

            table = bigquery.Table(ref, schema=cfg["schema"])
            if cfg["partition_field"]:
                table.time_partitioning = bigquery.TimePartitioning(
                    type_=bigquery.TimePartitioningType.DAY,
                    field=cfg["partition_field"],
                )
            if want_cluster:
                table.clustering_fields = want_cluster
            self._client.create_table(table)

    # ── Internal write helper ─────────────────────────────────────────────────

    def _write(self, table_name: str, df: pd.DataFrame) -> None:
        """Coerce dtypes to match the BQ schema, then load the DataFrame."""
        cfg    = _TABLES[table_name]
        schema = cfg["schema"]
        df     = _coerce(df, schema)
        # Keep only columns present in both the schema and the DataFrame
        df_cols = set(df.columns)
        schema  = [f for f in schema if f.name in df_cols]
        df      = df[[f.name for f in schema]]

        job_config = bigquery.LoadJobConfig(
            schema=schema,
            write_disposition=cfg["write"],
        )
        job = self._client.load_table_from_dataframe(
            df, self._ref(table_name), job_config=job_config
        )
        job.result()

    def _upsert(self, table_name: str, df: pd.DataFrame, keys: list) -> None:
        """Insert new rows into table_name, skipping rows whose key already exists.

        Uses a temp table + MERGE so no duplicates are ever written.
        Existing rows are left unchanged (INSERT-only, no updates).
        """
        import uuid

        cfg    = _TABLES[table_name]
        schema = cfg["schema"]
        df     = _coerce(df, schema)
        df_cols = set(df.columns)
        schema  = [f for f in schema if f.name in df_cols]
        df      = df[[f.name for f in schema]]

        # 1. Write incoming batch to a throw-away temp table
        temp_name = f"{table_name}_tmp_{uuid.uuid4().hex[:8]}"
        temp_ref  = self._ref(temp_name)
        job_config = bigquery.LoadJobConfig(
            schema=schema,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        job = self._client.load_table_from_dataframe(df, temp_ref, job_config=job_config)
        job.result()

        # 2. MERGE: only insert rows whose key is not yet in the main table
        main_ref      = self._ref(table_name)
        key_condition = " AND ".join(f"T.{k} = S.{k}" for k in keys)
        cols          = [f.name for f in schema]
        insert_cols   = ", ".join(cols)
        insert_vals   = ", ".join(f"S.{c}" for c in cols)

        merge_sql = f"""
        MERGE `{main_ref}` T
        USING `{temp_ref}` S
        ON {key_condition}
        WHEN NOT MATCHED THEN
            INSERT ({insert_cols})
            VALUES ({insert_vals})
        """
        self._client.query(merge_sql).result()

        # 3. Drop the temp table
        self._client.delete_table(temp_ref)

    # ── Layer 1: Raw writes ───────────────────────────────────────────────────

    def write_raw_shopify(
        self,
        df_customers: pd.DataFrame,
        df_orders: pd.DataFrame,
        df_line_items: pd.DataFrame,
        fetched_at: str,
    ) -> None:
        ts = pd.Timestamp(fetched_at, tz="UTC")

        df_c = _pick(df_customers, [f.name for f in _TABLES["raw_shopify_customers"]["schema"]])
        df_c["fetched_at"] = ts
        self._write("raw_shopify_customers", df_c)

        df_o = _pick(df_orders, [f.name for f in _TABLES["raw_shopify_orders"]["schema"]])
        df_o["fetched_at"] = ts
        self._write("raw_shopify_orders", df_o)

        df_li = _pick(df_line_items, [f.name for f in _TABLES["raw_shopify_line_items"]["schema"]])
        df_li["fetched_at"] = ts
        self._write("raw_shopify_line_items", df_li)

    def write_raw_ga4(
        self,
        df_events: pd.DataFrame,
        df_pages: pd.DataFrame,
        df_paths: pd.DataFrame,
        fetched_at: str,
    ) -> None:
        ts = pd.Timestamp(fetched_at, tz="UTC")

        # Archive: insert new sessions only, keep historical rows intact
        df_ev = _pick(df_events, [f.name for f in _TABLES["raw_ga4_events"]["schema"]])
        df_ev["fetched_at"] = ts
        self._upsert("raw_ga4_events", df_ev, ["user_pseudo_id", "session_id"])

        # Snapshot: page traffic aggregates are replaced each run (no session-level key)
        df_pg = _pick(df_pages, [f.name for f in _TABLES["raw_ga4_pages"]["schema"]])
        df_pg["fetched_at"] = ts
        self._write("raw_ga4_pages", df_pg)

        if df_paths is not None and not df_paths.empty:
            # Archive: insert new session paths only, keep historical rows intact
            df_pt = _pick(df_paths, [f.name for f in _TABLES["raw_ga4_session_paths"]["schema"]])
            df_pt["fetched_at"] = ts
            self._upsert("raw_ga4_session_paths", df_pt, ["user_pseudo_id", "session_id"])

    # ── Layer 2: Staging writes ───────────────────────────────────────────────

    def write_staging(
        self,
        df_orders: pd.DataFrame,
        df_customers: pd.DataFrame,
        df_sessions: pd.DataFrame,
        fetched_at: str,
    ) -> None:
        ts  = pd.Timestamp(fetched_at, tz="UTC")
        now = datetime.now(timezone.utc)

        stg_orders    = self._build_order_attribution(df_orders, now)
        stg_customers = self._build_customer_profiles(df_customers, df_orders, now)
        stg_codes     = self._build_discount_code_usage(stg_orders)

        self._write("stg_order_attribution",   stg_orders)
        self._write("stg_customer_profiles",   stg_customers)
        self._write("stg_discount_code_usage", stg_codes)

        if df_sessions is not None and not df_sessions.empty:
            df_sess = df_sessions.copy()
            df_sess["fetched_at"] = ts
            self._write("stg_session_features", df_sess)

    def _build_order_attribution(self, df: pd.DataFrame, now: datetime) -> pd.DataFrame:
        df = df.copy()
        channels = df.apply(
            lambda r: _classify_channel(
                r.get("first_utm_source"), r.get("first_utm_medium"), r.get("source_name")
            ),
            axis=1, result_type="expand",
        )
        df["acquisition_channel"]      = channels[0]
        df["acquisition_channel_type"] = channels[1]
        df["social_platform"] = df.apply(
            lambda r: _platform_name(r.get("first_utm_source"), r.get("first_utm_medium")), axis=1
        )
        df["has_discount"]       = (df["discount_codes"].fillna("").str.strip() != "")
        df["discount_codes_raw"] = df["discount_codes"]
        df["updated_at"]         = now

        if "fulfillment_created_at" in df.columns and "order_created_at" in df.columns:
            ord_dt = pd.to_datetime(df["order_created_at"],       utc=True, errors="coerce")
            ful_dt = pd.to_datetime(df["fulfillment_created_at"], utc=True, errors="coerce")
            df["fulfillment_days"] = (ful_dt - ord_dt).dt.days

        return _pick(df, [f.name for f in _TABLES["stg_order_attribution"]["schema"]])

    def _build_customer_profiles(
        self, df_customers: pd.DataFrame, df_orders: pd.DataFrame, now: datetime
    ) -> pd.DataFrame:
        df_c = df_customers.copy()
        df_o = df_orders.copy()
        df_o["order_created_at"] = pd.to_datetime(df_o["order_created_at"], utc=True, errors="coerce")

        last_order = (
            df_o.groupby("customer_id")["order_created_at"]
            .max().reset_index().rename(columns={"order_created_at": "last_order_at"})
        )
        total_disc = (
            df_o.groupby("customer_id")["total_discounts"]
            .sum().reset_index().rename(columns={"total_discounts": "total_discounts_used"})
        )
        has_disc = (
            df_o.groupby("customer_id")
            .apply(
                lambda g: (g["discount_codes"].fillna("").str.strip() != "").any(),
                include_groups=False,
            )
            .reset_index().rename(columns={0: "has_used_discount"})
        )

        df_c = df_c.merge(last_order, on="customer_id", how="left")
        df_c = df_c.merge(total_disc, on="customer_id", how="left")
        df_c = df_c.merge(has_disc,   on="customer_id", how="left")

        now_ts = pd.Timestamp.now(tz="UTC")
        df_c["created_at"]    = pd.to_datetime(df_c["created_at"],        utc=True, errors="coerce")
        df_c["last_order_at"] = pd.to_datetime(df_c.get("last_order_at"), utc=True, errors="coerce")

        df_c["days_since_last_order"]      = (now_ts - df_c["last_order_at"]).dt.days
        df_c["customer_age_days"]          = (now_ts - df_c["created_at"]).dt.days
        df_c["orders_per_month"]           = df_c["number_of_orders"] / (df_c["customer_age_days"].replace(0, pd.NA) / 30)
        df_c["avg_order_value"]            = df_c["total_spent"] / df_c["number_of_orders"].replace(0, pd.NA)
        df_c["is_returning_customer"]      = df_c["number_of_orders"] > 1
        df_c["cohort_month"]               = df_c["created_at"].dt.to_period("M").astype(str)
        df_c["email_marketing_subscribed"] = df_c["email_marketing_state"] == "SUBSCRIBED"
        df_c["first_order_at"]             = df_c["created_at"]
        df_c["updated_at"]                 = now_ts

        return _pick(df_c, [f.name for f in _TABLES["stg_customer_profiles"]["schema"]])

    def _build_discount_code_usage(self, df_orders: pd.DataFrame) -> pd.DataFrame:
        cols = [f.name for f in _TABLES["stg_discount_code_usage"]["schema"]]
        mask = df_orders["discount_codes_raw"].apply(
            lambda v: bool(isinstance(v, str) and v.strip())
        )
        if not mask.any():
            return pd.DataFrame(columns=cols)

        keep = ["order_id", "customer_id", "order_created_at",
                "total_price", "total_discounts", "social_platform",
                "acquisition_channel_type", "discount_codes_raw"]
        df = df_orders.loc[mask, [c for c in keep if c in df_orders.columns]].copy()

        df["discount_code"] = df["discount_codes_raw"].str.split(",")
        df = df.explode("discount_code")
        df["discount_code"] = df["discount_code"].str.strip()
        df = df[df["discount_code"] != ""].copy()

        df["discount_code"]            = df["discount_code"].str.upper()
        df["discount_code_normalised"] = df["discount_code"].apply(_normalise_code)

        return _pick(df, cols)

    # ── Layer 3: Feature table ────────────────────────────────────────────────

    def write_features(self, feature_table: pd.DataFrame, run_at: str) -> None:
        ft = feature_table.copy()
        ft["pipeline_run_at"] = pd.Timestamp(run_at, tz="UTC")
        self._write("feat_customer_segments", ft)

    # ── Pipeline audit log ────────────────────────────────────────────────────

    def write_channel_forecast(self, df_forecast: pd.DataFrame, run_at: str) -> None:
        """Write channel CLV forecast to feat_channel_clv_forecast (WRITE_TRUNCATE)."""
        if df_forecast is None or df_forecast.empty:
            print("Channel forecast is empty — skipping BQ write.")
            return
        df = df_forecast.copy()
        df["run_at"] = pd.Timestamp(run_at, tz="UTC")
        schema_cols = [f.name for f in _TABLES["feat_channel_clv_forecast"]["schema"]]
        cols_present = [c for c in schema_cols if c in df.columns]
        self._write("feat_channel_clv_forecast", df[cols_present])

    def write_customer_clv(self, df: pd.DataFrame) -> None:
        """Write enriched customer CLV table (WRITE_TRUNCATE)."""
        if df is None or df.empty:
            print("Customer CLV DataFrame is empty — skipping BQ write.")
            return
        self._write("feat_customer_clv", df)
        print(f"feat_customer_clv written: {len(df):,} rows")

    def log_run(
        self,
        started_at: str,
        finished_at: str,
        status: str,
        shopify_rows: int = 0,
        ga4_event_rows: int = 0,
        feature_rows: int = 0,
        notes: str = "",
    ) -> None:
        df = pd.DataFrame([{
            "started_at":     pd.Timestamp(started_at,  tz="UTC"),
            "finished_at":    pd.Timestamp(finished_at, tz="UTC"),
            "status":         status,
            "shopify_rows":   shopify_rows,
            "ga4_event_rows": ga4_event_rows,
            "feature_rows":   feature_rows,
            "notes":          notes,
        }])
        self._write("pipeline_runs", df)

    def recent_runs(self, n: int = 10) -> pd.DataFrame:
        return self._client.query(
            f"SELECT * FROM `{self._ref('pipeline_runs')}` "
            f"ORDER BY started_at DESC LIMIT {n}"
        ).to_dataframe()

    def days_since_last_run(self, fallback_days: int = 30, min_days: int = 3) -> int:
        """
        Return how many GA4 days to fetch based on when the last successful run finished.
        - First ever run → fallback_days (full historical load)
        - Subsequent runs → days since last success + 1 overlap day, min min_days
        """
        try:
            df = self._client.query(
                f"SELECT TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(finished_at), DAY) AS days "
                f"FROM `{self._ref('pipeline_runs')}` WHERE status = 'success'"
            ).to_dataframe()
            days = df["days"].iloc[0]
            if pd.isna(days):
                return fallback_days   # no successful run yet
            return max(min_days, int(days) + 1)  # +1 day overlap to avoid gaps
        except Exception:
            return fallback_days       # table doesn't exist yet or query failed


# ── Private helpers ────────────────────────────────────────────────────────────

def _pick(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Select existing columns; replace empty strings with None."""
    df = df[[c for c in cols if c in df.columns]].copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].replace("", None)
    return df


def _coerce(df: pd.DataFrame, schema: list[bigquery.SchemaField]) -> pd.DataFrame:
    """Cast DataFrame columns to the types BQ expects before load_table_from_dataframe."""
    df = df.copy()
    type_map = {f.name: f.field_type for f in schema}
    for col in df.columns:
        bq_type = type_map.get(col)
        if bq_type == "BOOL":
            df[col] = df[col].fillna(False).astype(bool)
        elif bq_type == "TIMESTAMP":
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
        elif bq_type == "DATE":
            df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
        elif bq_type == "INT64":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        elif bq_type == "FLOAT64":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
