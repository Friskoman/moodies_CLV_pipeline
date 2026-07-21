import pandas as pd
from google.cloud import bigquery
from google.oauth2 import service_account


class GA4Client:
    """
    Wraps all GA4 data access via the BigQuery GA4 export.

    All methods query the `events_*` tables directly — no GA4 Reporting API
    is used, so there is no sampling, no rate limits, and no dependency on
    the google-analytics-data SDK.

      - fetch_funnel_events  → raw funnel events per session
      - fetch_page_traffic   → page-level metrics aggregated from raw events
      - fetch_session_paths  → page_view sequence per session
    """

    def __init__(
        self,
        credentials_path: str,
        property_id: str,        # kept for interface compatibility, not used
        gcp_project: str,
        bq_dataset: str,
        bq_location: str = "europe-west1",
        bq_client: bigquery.Client = None,
    ):
        self.credentials_path = credentials_path
        self.property_id      = property_id
        self.gcp_project      = gcp_project
        self.bq_dataset       = bq_dataset
        self.bq_location      = bq_location
        self._bq = bq_client if bq_client is not None else self._make_bq_client()

    # ── Client factory ────────────────────────────────────────────────────────

    def _make_bq_client(self) -> bigquery.Client:
        if self.credentials_path:
            credentials = service_account.Credentials.from_service_account_file(
                self.credentials_path,
                scopes=[
                    "https://www.googleapis.com/auth/bigquery",
                    "https://www.googleapis.com/auth/cloud-platform",
                ],
            )
            return bigquery.Client(
                project=self.gcp_project,
                credentials=credentials,
                location=self.bq_location,
            )
        # No credentials_path → use Application Default Credentials (Cloud Run)
        return bigquery.Client(project=self.gcp_project, location=self.bq_location)

    # ── BigQuery fetchers ─────────────────────────────────────────────────────

    def fetch_funnel_events(self, num_of_days: int = 30) -> pd.DataFrame:
        """
        Aggregate funnel events to one row per session in BigQuery.
        Avoids pulling millions of raw event rows into memory.
        """
        query = f"""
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
        FROM `{self.gcp_project}.{self.bq_dataset}.events_*`
        WHERE
            _TABLE_SUFFIX BETWEEN
                FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
                AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
            AND event_name IN ('page_view', 'view_item', 'add_to_cart', 'begin_checkout', 'purchase')
        GROUP BY user_pseudo_id, session_id, device_category, source, medium
        """
        return self._bq.query(query).to_dataframe()

    def fetch_page_traffic(self, num_of_days: int = 30) -> pd.DataFrame:
        """
        Aggregate page-level traffic metrics directly from the GA4 BigQuery export.

        Replaces the GA4 Reporting API call — produces the same columns
        (page_path, page_title, device_category, sessions, engaged_sessions,
        bounce_rate, avg_engagement_time_seconds) with unsampled, raw-event data.

        A session is considered "engaged" when engaged_session_event = 1 is set
        by GA4 (same definition the Reporting API uses).
        A session "bounced" when it is NOT engaged (bounce_rate = 1 - engagement_rate).
        """
        query = f"""
        WITH session_base AS (
            SELECT
                (SELECT value.string_value FROM UNNEST(event_params)
                 WHERE key = 'page_location')                              AS page_path,
                (SELECT value.string_value FROM UNNEST(event_params)
                 WHERE key = 'page_title')                                 AS page_title,
                device.category                                            AS device_category,
                CONCAT(user_pseudo_id, CAST(
                    (SELECT value.int_value FROM UNNEST(event_params)
                     WHERE key = 'ga_session_id') AS STRING
                ))                                                         AS session_key,
                -- GA4 sets engaged_session_event param to 1 on qualifying events
                MAX(CAST(
                    (SELECT value.int_value FROM UNNEST(event_params)
                     WHERE key = 'engaged_session_event') AS INT64
                ))                                                         AS is_engaged,
                -- sum of engagement_time_msec (in ms) → convert to seconds per session
                SUM(
                    (SELECT value.int_value FROM UNNEST(event_params)
                     WHERE key = 'engagement_time_msec')
                ) / 1000.0                                                 AS engagement_seconds
            FROM `{self.gcp_project}.{self.bq_dataset}.events_*`
            WHERE
                _TABLE_SUFFIX BETWEEN
                    FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
                    AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
                AND event_name = 'page_view'
            GROUP BY page_path, page_title, device_category, session_key
        )

        SELECT
            page_path,
            page_title,
            device_category,
            COUNT(*)                                    AS sessions,
            SUM(is_engaged)                             AS engaged_sessions,
            1.0 - SAFE_DIVIDE(SUM(is_engaged), COUNT(*)) AS bounce_rate,
            AVG(engagement_seconds)                     AS avg_engagement_time_seconds
        FROM session_base
        GROUP BY page_path, page_title, device_category
        ORDER BY sessions DESC
        """
        df = self._bq.query(query).to_dataframe()
        # Ensure correct dtypes (BQ can return int64 / float64 as objects)
        df["sessions"]                    = df["sessions"].astype(int)
        df["engaged_sessions"]            = df["engaged_sessions"].fillna(0).astype(int)
        df["bounce_rate"]                 = df["bounce_rate"].astype(float)
        df["avg_engagement_time_seconds"] = df["avg_engagement_time_seconds"].astype(float)
        return df

    def fetch_session_paths(self, num_of_days: int = 30) -> pd.DataFrame:
        """
        Aggregate page_view sequences to one row per session in BigQuery.
        Returns user_pseudo_id, session_id, raw_page_path_json (JSON array of URLs in visit order).
        """
        query = f"""
        SELECT
            user_pseudo_id,
            session_id,
            TO_JSON_STRING(
                ARRAY_AGG(page_path IGNORE NULLS ORDER BY event_timestamp)
            ) AS raw_page_path_json
        FROM (
            SELECT
                user_pseudo_id,
                (SELECT value.int_value FROM UNNEST(event_params)
                 WHERE key = 'ga_session_id')                          AS session_id,
                TIMESTAMP_MICROS(event_timestamp)                       AS event_timestamp,
                (SELECT value.string_value FROM UNNEST(event_params)
                 WHERE key = 'page_location')                           AS page_path
            FROM `{self.gcp_project}.{self.bq_dataset}.events_*`
            WHERE
                _TABLE_SUFFIX BETWEEN
                    FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {num_of_days} DAY))
                    AND FORMAT_DATE('%Y%m%d', CURRENT_DATE())
                AND event_name = 'page_view'
        )
        GROUP BY user_pseudo_id, session_id
        """
        return self._bq.query(query).to_dataframe()
