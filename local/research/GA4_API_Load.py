import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


# ── Cell 1: Imports ────────────────────────────────────────────────────────
@app.cell
def _():
    import re
    from pathlib import Path
    import pandas as pd
    from google.cloud import bigquery
    from google.oauth2 import service_account
    return Path, bigquery, pd, re, service_account


# ── Cell 2: Credentials & global variables ────────────────────────────────
@app.cell
def _(Path, re):
    WEB_PIXEL_RE = re.compile(
        r"https://moodiesundies\.com/web-pixels[^/]+/custom/web-pixel-[^/]+/sandbox/modern"
    )
    ORIGIN_RE = re.compile(r"https?://moodiesundies\.com")

    _API_KEYS_DIR    = Path(__file__).resolve().parents[2] / "data" / "API_keys"
    CREDENTIALS_PATH = str(_API_KEYS_DIR / "moodies-475114-b7890036b01f.json")
    GCP_PROJECT      = "moodies-475114"
    BQ_DATASET       = "analytics_293136481"
    BQ_LOCATION      = "europe-west1"

    FUNNEL_QUERY = """
SELECT
    user_pseudo_id,
    (SELECT value.int_value FROM UNNEST(event_params)
     WHERE key = 'ga_session_id')                          AS session_id,
    device.category                                         AS device_category,
    traffic_source.source                                   AS source,
    traffic_source.medium                                   AS medium,
    ANY_VALUE(
        CASE WHEN user_id IS NOT NULL AND user_id != ''
             THEN user_id END
    )                                                       AS user_id,
    MAX(CASE event_name
        WHEN 'page_view'      THEN 0
        WHEN 'view_item'      THEN 1
        WHEN 'add_to_cart'    THEN 2
        WHEN 'begin_checkout' THEN 3
        WHEN 'purchase'       THEN 4
        ELSE 0 END)                                         AS funnel_depth,
    ROUND(MAX(CASE event_name
        WHEN 'page_view'      THEN 0
        WHEN 'view_item'      THEN 1
        WHEN 'add_to_cart'    THEN 2
        WHEN 'begin_checkout' THEN 3
        WHEN 'purchase'       THEN 4
        ELSE 0 END) / 4.0, 4)                              AS funnel_score,
    COUNT(*)                                                AS event_count,
    COUNT(DISTINCT event_name)                              AS unique_events,
    LOGICAL_OR(event_name = 'begin_checkout')               AS reached_checkout,
    LOGICAL_OR(event_name = 'purchase')                     AS converted
FROM `{gcp_project}.{bq_dataset}.events_*`
WHERE
    _TABLE_SUFFIX BETWEEN
        FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
        AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
GROUP BY user_pseudo_id, session_id, device_category, source, medium
"""

    USER_PATH_QUERY = """
WITH base AS (
    SELECT
        user_pseudo_id,
        (SELECT value.int_value FROM UNNEST(event_params)
         WHERE key = 'ga_session_id')                              AS session_id,
        PARSE_DATE('%Y%m%d', _TABLE_SUFFIX)                        AS session_date,
        TIMESTAMP_MICROS(event_timestamp)                           AS event_timestamp,
        event_name,
        (SELECT value.string_value FROM UNNEST(event_params)
         WHERE key = 'page_location')                              AS page_path,
        (SELECT value.string_value FROM UNNEST(event_params)
         WHERE key = 'page_title')                                 AS page_title
    FROM `{gcp_project}.{bq_dataset}.events_*`
    WHERE
        _TABLE_SUFFIX BETWEEN
            FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
            AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
        AND user_pseudo_id IS NOT NULL
        AND (SELECT value.int_value FROM UNNEST(event_params)
             WHERE key = 'ga_session_id') IS NOT NULL
)

SELECT
    user_pseudo_id,
    session_id,
    session_date,
    event_timestamp,
    event_name,
    page_path,
    page_title,
    TIMESTAMP_DIFF(
        event_timestamp,
        LAG(event_timestamp) OVER (
            PARTITION BY user_pseudo_id, session_id
            ORDER BY event_timestamp
        ),
        SECOND
    )                                                               AS seconds_since_last_event
FROM base
ORDER BY user_pseudo_id, session_id, event_timestamp
"""

    COUPLING_QUERY = """
SELECT
    user_pseudo_id,
    (SELECT value.int_value FROM UNNEST(event_params)
     WHERE key = 'ga_session_id')          AS session_id,
    ecommerce.transaction_id               AS transaction_id,
    TIMESTAMP_MICROS(event_timestamp)      AS purchase_timestamp
FROM `{gcp_project}.{bq_dataset}.events_*`
WHERE
    _TABLE_SUFFIX BETWEEN
        FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
        AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
    AND event_name = 'purchase'
    AND ecommerce.transaction_id IS NOT NULL
ORDER BY purchase_timestamp
"""

    return (
        BQ_DATASET, BQ_LOCATION, COUPLING_QUERY, CREDENTIALS_PATH,
        FUNNEL_QUERY, GCP_PROJECT, ORIGIN_RE, USER_PATH_QUERY, WEB_PIXEL_RE,
    )


# ── Cell 3: Functions ──────────────────────────────────────────────────────
@app.cell
def _(
    BQ_DATASET, BQ_LOCATION, COUPLING_QUERY, CREDENTIALS_PATH,
    FUNNEL_QUERY, GCP_PROJECT, ORIGIN_RE, USER_PATH_QUERY, WEB_PIXEL_RE,
    bigquery, pd, service_account,
):
    def make_bq_client(credentials_path=None):
        if credentials_path:
            credentials = service_account.Credentials.from_service_account_file(
                credentials_path,
                scopes=[
                    "https://www.googleapis.com/auth/bigquery",
                    "https://www.googleapis.com/auth/cloud-platform",
                ],
            )
            return bigquery.Client(
                project=GCP_PROJECT,
                credentials=credentials,
                location=BQ_LOCATION,
            )
        return bigquery.Client(project=GCP_PROJECT, location=BQ_LOCATION)

    def load_funnel_events(bq_client, num_of_days=30):
        query = FUNNEL_QUERY.format(
            gcp_project=GCP_PROJECT,
            bq_dataset=BQ_DATASET,
            num_of_days=num_of_days,
        )
        return bq_client.query(query).result()

    def load_user_paths(bq_client, num_of_days=30):
        query = USER_PATH_QUERY.format(
            gcp_project=GCP_PROJECT,
            bq_dataset=BQ_DATASET,
            num_of_days=num_of_days,
        )
        return bq_client.query(query).result()

    def load_coupling(bq_client, num_of_days=30):
        query = COUPLING_QUERY.format(
            gcp_project=GCP_PROJECT,
            bq_dataset=BQ_DATASET,
            num_of_days=num_of_days,
        )
        return bq_client.query(query).result()

    def funnel_events_to_df(rows):
        df = rows.to_dataframe()
        for col in ["device_category", "source", "medium"]:
            if col in df.columns:
                df[col] = df[col].astype("category")
        if "funnel_depth" in df.columns:
            df["funnel_depth"] = df["funnel_depth"].astype("Int8")
        if "funnel_score" in df.columns:
            df["funnel_score"] = df["funnel_score"].astype("float32")
        if "event_count" in df.columns:
            df["event_count"] = df["event_count"].astype("Int32")
        if "unique_events" in df.columns:
            df["unique_events"] = df["unique_events"].astype("Int16")
        return df

    def user_paths_to_df(rows):
        df = rows.to_dataframe()
        df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True)
        df["event_name"] = df["event_name"].astype("category")
        df["page_path"] = (
            df["page_path"]
            .str.replace(WEB_PIXEL_RE, "", regex=True)
            .str.replace(ORIGIN_RE, "", regex=True)
        )
        return df

    def coupling_to_df(rows):
        df = rows.to_dataframe()
        df["purchase_timestamp"] = pd.to_datetime(df["purchase_timestamp"], utc=True)
        has_ids    = df["user_pseudo_id"].notna() & df["session_id"].notna()
        valid_txns = set(df.loc[has_ids, "transaction_id"])
        df = df[~df["transaction_id"].isin(valid_txns) | has_ids]
        return df

    def run_ga4_pipeline(num_of_days=30):
        """Run all three GA4 queries and return (df_funnel, df_user_paths, df_coupling)."""
        print("Connecting to BigQuery...")
        bq_client = make_bq_client(CREDENTIALS_PATH)

        print(f"Loading funnel events (last {num_of_days} days)...")
        df_funnel = funnel_events_to_df(load_funnel_events(bq_client, num_of_days))

        print(f"Loading user paths (last {num_of_days} days)...")
        df_user_paths = user_paths_to_df(load_user_paths(bq_client, num_of_days))

        print(f"Loading coupling table (last {num_of_days} days)...")
        df_coupling = coupling_to_df(load_coupling(bq_client, num_of_days))

        print("Done.")
        return df_funnel, df_user_paths, df_coupling

    return (
        coupling_to_df, funnel_events_to_df, load_coupling,
        load_funnel_events, load_user_paths, make_bq_client,
        run_ga4_pipeline, user_paths_to_df,
    )


# ── Cell 4: Main ───────────────────────────────────────────────────────────
@app.cell
def _(run_ga4_pipeline):
    df_funnel, df_user_paths, df_coupling = run_ga4_pipeline(num_of_days=90)
    return df_coupling, df_funnel, df_user_paths


@app.cell
def _(df_funnel):
    df_funnel[df_funnel["user_pseudo_id"].isna()]
    return


@app.cell
def _(df_user_paths):
    df_user_paths
    return


@app.cell
def _(df_coupling):
    df_coupling
    return


@app.cell
def _():
    return


# ── Module-level setup (importable from feature_enrichment.py) ────────────────
import re as _re_ml
from pathlib import Path as _Path_ml
import pandas as _pd_ml
from google.cloud import bigquery as _bigquery_ml
from google.oauth2 import service_account as _sa_ml

_API_KEYS_DIR_ML  = _Path_ml(__file__).resolve().parents[2] / "data" / "API_keys"
_CREDENTIALS_PATH_ML = str(_API_KEYS_DIR_ML / "moodies-475114-b7890036b01f.json")
_GCP_PROJECT_ML   = "moodies-475114"
_BQ_DATASET_ML    = "analytics_293136481"
_BQ_LOCATION_ML   = "europe-west1"

_WEB_PIXEL_RE_ML  = _re_ml.compile(
    r"https://moodiesundies\.com/web-pixels[^/]+/custom/web-pixel-[^/]+/sandbox/modern"
)
_ORIGIN_RE_ML     = _re_ml.compile(r"https?://moodiesundies\.com")

_FUNNEL_QUERY_ML = """
SELECT
    user_pseudo_id,
    (SELECT value.int_value FROM UNNEST(event_params)
     WHERE key = 'ga_session_id')                          AS session_id,
    device.category                                         AS device_category,
    traffic_source.source                                   AS source,
    traffic_source.medium                                   AS medium,
    ANY_VALUE(
        CASE WHEN user_id IS NOT NULL AND user_id != ''
             THEN user_id END
    )                                                       AS user_id,
    MAX(CASE event_name
        WHEN 'page_view'      THEN 0
        WHEN 'view_item'      THEN 1
        WHEN 'add_to_cart'    THEN 2
        WHEN 'begin_checkout' THEN 3
        WHEN 'purchase'       THEN 4
        ELSE 0 END)                                         AS funnel_depth,
    ROUND(MAX(CASE event_name
        WHEN 'page_view'      THEN 0
        WHEN 'view_item'      THEN 1
        WHEN 'add_to_cart'    THEN 2
        WHEN 'begin_checkout' THEN 3
        WHEN 'purchase'       THEN 4
        ELSE 0 END) / 4.0, 4)                              AS funnel_score,
    COUNT(*)                                                AS event_count,
    COUNT(DISTINCT event_name)                              AS unique_events,
    LOGICAL_OR(event_name = 'begin_checkout')               AS reached_checkout,
    LOGICAL_OR(event_name = 'purchase')                     AS converted
FROM `{gcp_project}.{bq_dataset}.events_*`
WHERE
    _TABLE_SUFFIX BETWEEN
        FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
        AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
GROUP BY user_pseudo_id, session_id, device_category, source, medium
"""

_USER_PATH_QUERY_ML = """
WITH base AS (
    SELECT
        user_pseudo_id,
        (SELECT value.int_value FROM UNNEST(event_params)
         WHERE key = 'ga_session_id')                              AS session_id,
        PARSE_DATE('%Y%m%d', _TABLE_SUFFIX)                        AS session_date,
        TIMESTAMP_MICROS(event_timestamp)                           AS event_timestamp,
        event_name,
        (SELECT value.string_value FROM UNNEST(event_params)
         WHERE key = 'page_location')                              AS page_path,
        (SELECT value.string_value FROM UNNEST(event_params)
         WHERE key = 'page_title')                                 AS page_title
    FROM `{gcp_project}.{bq_dataset}.events_*`
    WHERE
        _TABLE_SUFFIX BETWEEN
            FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
            AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
        AND user_pseudo_id IS NOT NULL
        AND (SELECT value.int_value FROM UNNEST(event_params)
             WHERE key = 'ga_session_id') IS NOT NULL
)

SELECT
    user_pseudo_id,
    session_id,
    session_date,
    event_timestamp,
    event_name,
    page_path,
    page_title,
    TIMESTAMP_DIFF(
        event_timestamp,
        LAG(event_timestamp) OVER (
            PARTITION BY user_pseudo_id, session_id
            ORDER BY event_timestamp
        ),
        SECOND
    )                                                               AS seconds_since_last_event
FROM base
ORDER BY user_pseudo_id, session_id, event_timestamp
"""

_COUPLING_QUERY_ML = """
SELECT
    user_pseudo_id,
    (SELECT value.int_value FROM UNNEST(event_params)
     WHERE key = 'ga_session_id')          AS session_id,
    ecommerce.transaction_id               AS transaction_id,
    TIMESTAMP_MICROS(event_timestamp)      AS purchase_timestamp
FROM `{gcp_project}.{bq_dataset}.events_*`
WHERE
    _TABLE_SUFFIX BETWEEN
        FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
        AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
    AND event_name = 'purchase'
    AND ecommerce.transaction_id IS NOT NULL
ORDER BY purchase_timestamp
"""


def make_bq_client(credentials_path=None):
    _path = credentials_path or _CREDENTIALS_PATH_ML
    _creds = _sa_ml.Credentials.from_service_account_file(
        _path,
        scopes=[
            "https://www.googleapis.com/auth/bigquery",
            "https://www.googleapis.com/auth/cloud-platform",
        ],
    )
    return _bigquery_ml.Client(
        project=_GCP_PROJECT_ML,
        credentials=_creds,
        location=_BQ_LOCATION_ML,
    )


def load_funnel_events(bq_client, num_of_days=30):
    query = _FUNNEL_QUERY_ML.format(
        gcp_project=_GCP_PROJECT_ML,
        bq_dataset=_BQ_DATASET_ML,
        num_of_days=num_of_days,
    )
    return bq_client.query(query).result()


def load_user_paths(bq_client, num_of_days=30):
    query = _USER_PATH_QUERY_ML.format(
        gcp_project=_GCP_PROJECT_ML,
        bq_dataset=_BQ_DATASET_ML,
        num_of_days=num_of_days,
    )
    return bq_client.query(query).result()


def load_coupling(bq_client, num_of_days=30):
    query = _COUPLING_QUERY_ML.format(
        gcp_project=_GCP_PROJECT_ML,
        bq_dataset=_BQ_DATASET_ML,
        num_of_days=num_of_days,
    )
    return bq_client.query(query).result()


def funnel_events_to_df(rows):
    df = rows.to_dataframe()
    for col in ["device_category", "source", "medium"]:
        if col in df.columns:
            df[col] = df[col].astype("category")
    if "funnel_depth" in df.columns:
        df["funnel_depth"] = df["funnel_depth"].astype("Int8")
    if "funnel_score" in df.columns:
        df["funnel_score"] = df["funnel_score"].astype("float32")
    if "event_count" in df.columns:
        df["event_count"] = df["event_count"].astype("Int32")
    if "unique_events" in df.columns:
        df["unique_events"] = df["unique_events"].astype("Int16")
    return df


def user_paths_to_df(rows):
    df = rows.to_dataframe()
    df["event_timestamp"] = _pd_ml.to_datetime(df["event_timestamp"], utc=True)
    df["event_name"] = df["event_name"].astype("category")
    df["page_path"] = (
        df["page_path"]
        .str.replace(_WEB_PIXEL_RE_ML, "", regex=True)
        .str.replace(_ORIGIN_RE_ML, "", regex=True)
    )
    return df


def coupling_to_df(rows):
    df = rows.to_dataframe()
    df["purchase_timestamp"] = _pd_ml.to_datetime(df["purchase_timestamp"], utc=True)
    has_ids    = df["user_pseudo_id"].notna() & df["session_id"].notna()
    valid_txns = set(df.loc[has_ids, "transaction_id"])
    df = df[~df["transaction_id"].isin(valid_txns) | has_ids]
    return df


if __name__ == "__main__":
    app.run()
