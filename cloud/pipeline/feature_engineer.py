import json
import warnings
from urllib.parse import urlparse

import pandas as pd

import sys as _sys
import os as _os
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
from shared.rfm_features import build_rfm_features

# ── Constants ──────────────────────────────────────────────────────────────────

FUNNEL_STEPS = ["page_view", "view_item", "add_to_cart", "begin_checkout", "purchase"]
FUNNEL_SCORE = {step: i for i, step in enumerate(FUNNEL_STEPS)}


def _label_page(url: str) -> str:
    """Convert a raw URL or path to a concise readable page label."""
    if not url or pd.isna(url):
        return "unknown"
    try:
        path = urlparse(str(url)).path.rstrip("/") or "/"
    except Exception:
        path = str(url)
    if path in ("", "/"):
        return "landing_page"
    parts = [p for p in path.split("/") if p]
    if not parts:
        return "landing_page"
    first = parts[0]
    slug  = parts[1] if len(parts) > 1 else ""
    if first == "cart":
        return "shopping_cart"
    if first == "checkout":
        return "checkout"
    if first == "search":
        return "search"
    if first == "products":
        return f"product_page_{slug}" if slug else "product_page"
    if first == "collections":
        return f"collection_{slug}" if slug else "collections"
    if first in ("account", "pages", "blogs"):
        return f"{first}_{slug}" if slug else first
    return f"{first}_{slug}" if slug else first


class FeatureEngineer:
    """
    Builds the ML feature table from raw GA4 funnel events, page metrics,
    and Shopify orders/customers. All persistence is handled by bq.py.

    GA4 ↔ Shopify linking: matches GA4 `user_id` (set when a customer is logged in)
    to Shopify customer `email`. Sessions without a match keep NaN Shopify columns.
    """

    # ── Feature builders ──────────────────────────────────────────────────────

    def build_funnel_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Funnel features are pre-aggregated to session level in BigQuery.
        Returns the DataFrame as-is.
        """
        return df

    def build_session_paths(
        self,
        df_paths: pd.DataFrame,
        df_funnel: pd.DataFrame,
        df_orders: pd.DataFrame = None,
        df_line_items: pd.DataFrame = None,
    ) -> pd.DataFrame:
        """
        Build an ordered page path list per (user_pseudo_id, session_id).

        df_paths contains pre-aggregated session paths from BigQuery:
          user_pseudo_id, session_id, raw_page_path_json (JSON array of URLs).
        Converted sessions with no page_view data get a synthetic path.

        Returns DataFrame with columns:
          user_pseudo_id, session_id, session_path (JSON string), has_ga4_path
        """
        rows = []

        # ── Real paths from pre-aggregated BQ data ────────────────────
        if df_paths is not None and not df_paths.empty:
            def _parse_and_label(json_str):
                try:
                    urls = json.loads(json_str or "[]")
                except (ValueError, TypeError):
                    urls = []
                return json.dumps([_label_page(u) for u in urls])

            real = df_paths[["user_pseudo_id", "session_id", "raw_page_path_json"]].copy()
            real["session_path"] = real["raw_page_path_json"].apply(_parse_and_label)
            real["has_ga4_path"] = True
            rows = real[["user_pseudo_id", "session_id", "session_path", "has_ga4_path"]].to_dict("records")
            del real

        seen = {(r["user_pseudo_id"], r["session_id"]) for r in rows}

        # ── Synthetic paths for buyers without page_view records ──────
        if df_funnel is not None:
            converted = df_funnel[df_funnel["converted"] == True]

            # Build email → order_id and order_id → [product titles] lookups
            email_to_order: dict = {}
            products_by_order: dict = {}

            if df_orders is not None and not df_orders.empty:
                if "guest_email" in df_orders.columns:
                    email_to_order = (
                        df_orders[df_orders["guest_email"].notna()]
                        .drop_duplicates("guest_email")
                        .set_index("guest_email")["order_id"]
                        .to_dict()
                    )
                if df_line_items is not None and not df_line_items.empty:
                    products_by_order = (
                        df_line_items.groupby("order_id")["product_title"]
                        .apply(lambda x: x.dropna().tolist())
                        .to_dict()
                    )

            # Filter to converted sessions not already covered by real paths
            missing = converted[
                ~converted.apply(lambda r: (r["user_pseudo_id"], r["session_id"]) in seen, axis=1)
            ]

            def _synthetic_path(row):
                bought = []
                user_id = row.get("user_id")
                if user_id and user_id in email_to_order:
                    order_id = email_to_order[user_id]
                    bought = [f"bought {n}" for n in products_by_order.get(order_id, [])]
                path = ["landing_page", "..."] + (bought or ["bought product"]) + ["shopping_cart"]
                return json.dumps(path)

            if not missing.empty:
                synth = missing[["user_pseudo_id", "session_id"]].copy()
                synth["session_path"] = missing.apply(_synthetic_path, axis=1)
                synth["has_ga4_path"] = False
                rows.extend(synth.to_dict("records"))

        path_df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["user_pseudo_id", "session_id", "session_path", "has_ga4_path"]
        )
        return path_df

    def build_page_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Per device_category: session-weighted engagement_ratio,
        avg_bounce_rate, avg_engagement_s.
        """
        df = df.copy()
        df["engagement_ratio"] = df["engaged_sessions"] / df["sessions"].replace(0, float("nan"))
        agg = (
            df.groupby("device_category")
            .apply(lambda g: pd.Series({
                "engagement_ratio" : (g["engagement_ratio"] * g["sessions"]).sum() / g["sessions"].sum(),
                "avg_bounce_rate"  : (g["bounce_rate"] * g["sessions"]).sum() / g["sessions"].sum(),
                "avg_engagement_s" : (g["avg_engagement_time_seconds"] * g["sessions"]).sum() / g["sessions"].sum(),
            }), include_groups=False)
            .reset_index()
        )
        return agg

    def build_shopify_features(self, df_orders: pd.DataFrame, df_customers: pd.DataFrame) -> pd.DataFrame:
        """
        Enrich orders with customer-level signals.
        Guest orders (customer_id = NULL) get NaN — do NOT fill with 0,
        as that would make guests look like €0 spenders (Tier 1 vs Tier 2 split).
        """
        cust = df_customers[[
            "customer_id", "email", "number_of_orders", "total_spent",
            "email_marketing_state", "country_code", "created_at",
        ]].copy()

        cust["avg_order_value"]      = cust["total_spent"] / cust["number_of_orders"].replace(0, float("nan"))
        cust["is_returning"]         = cust["number_of_orders"] > 1
        cust["marketing_subscribed"] = cust["email_marketing_state"] == "SUBSCRIBED"
        cust["created_at"]           = pd.to_datetime(cust["created_at"], utc=True)
        now = pd.Timestamp.now(tz="UTC")
        cust["days_since_first_order"] = (now - cust["created_at"]).dt.days

        orders = df_orders.copy()
        orders["discount_user"] = orders["discount_codes"].fillna("").str.strip() != ""

        merged = orders.merge(
            cust[[
                "customer_id", "number_of_orders", "total_spent",
                "avg_order_value", "is_returning", "marketing_subscribed",
                "days_since_first_order",
            ]],
            on="customer_id",
            how="left",
        )

        return merged

    def assemble_feature_table(
        self,
        funnel_df: pd.DataFrame,
        page_df: pd.DataFrame,
        df_customers: pd.DataFrame = None,
        path_df: pd.DataFrame = None,
    ) -> pd.DataFrame:
        """
        Join funnel → page → Shopify customer (via email) → session paths
        into one flat feature row per session.

        GA4 sessions are linked to Shopify customers via `user_id` (GA4) = `email` (Shopify).
        NaNs from unmatched sessions: page cols → device median; customer cols → NaN (expected for guests).
        """
        df = funnel_df.copy()
        df["device_lower"] = df["device_category"].str.lower()

        # Join 1: page engagement signals per device
        page_df = page_df.copy()
        page_df["device_lower"] = page_df["device_category"].str.lower()
        df = df.merge(
            page_df[["device_lower", "engagement_ratio", "avg_bounce_rate", "avg_engagement_s"]],
            on="device_lower",
            how="left",
        )

        # Join 2: Shopify customer signals via GA4 user_id ↔ Shopify email
        if df_customers is not None and not df_customers.empty and "user_id" in df.columns:
            cust = df_customers.copy()
            cust["avg_order_value"]      = cust["total_spent"] / cust["number_of_orders"].replace(0, float("nan"))
            cust["is_returning"]         = cust["number_of_orders"] > 1
            cust["marketing_subscribed"] = cust["email_marketing_state"] == "SUBSCRIBED"
            cust["created_at"]           = pd.to_datetime(cust["created_at"], utc=True)
            now = pd.Timestamp.now(tz="UTC")
            cust["days_since_first_order"] = (now - cust["created_at"]).dt.days

            cust_link = cust[[
                "email", "customer_id", "number_of_orders", "total_spent",
                "avg_order_value", "is_returning", "marketing_subscribed",
                "days_since_first_order",
            ]].rename(columns={"email": "user_id"})
            # Drop rows with null email — pandas merge treats NaN==NaN as a match,
            # which causes a cross-join between all unmatched sessions and null-email customers.
            cust_link = cust_link.dropna(subset=["user_id"])

            df = df.merge(cust_link, on="user_id", how="left")

        # Join 3: session paths
        if path_df is not None and not path_df.empty:
            df = df.merge(
                path_df[["user_pseudo_id", "session_id", "session_path", "has_ga4_path"]],
                on=["user_pseudo_id", "session_id"],
                how="left",
            )
            df["has_ga4_path"] = df["has_ga4_path"].fillna(False).infer_objects(copy=False)

        df = df.drop(columns=["device_lower"], errors="ignore")

        # Fill NaNs: page signals → device median (customer NaNs stay as-is)
        for col in ["engagement_ratio", "avg_bounce_rate", "avg_engagement_s"]:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)

        return df

    def assign_segment_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Assign behavioural segment labels based on funnel_depth.
        Swappable: replace with model.predict(df) once trained.
        """
        def _label(row):
            if row["converted"]          : return "Buyer"
            if row["reached_checkout"]   : return "Checkout Abandoner"
            if row["funnel_depth"] >= 2  : return "Cart Creator"
            if row["funnel_depth"] == 1  : return "Product Viewer"
            if row["event_count"] > 1    : return "Category Browser"
            return "Landing-Only"

        df = df.copy()
        df["behaviour_segment"] = df.apply(_label, axis=1)
        return df

    def build_customer_rfm(
        self,
        df_orders: pd.DataFrame,
        df_customers: pd.DataFrame,
    ) -> pd.DataFrame:
        """Customer-level RFM via canonical ``shared.rfm_features.build_rfm_features``."""
        rfm = build_rfm_features(df_orders, df_customers)
        rfm["discount_ratio"] = rfm["discount_rate"]
        rfm["tenure"] = rfm["customer_age_days"].astype(int)
        rfm["first_order_date"] = pd.to_datetime(rfm["first_order_date"], utc=True).dt.date
        return rfm

    def build_klaviyo_features(self, klaviyo_df: pd.DataFrame) -> pd.DataFrame:
        """
        Accept the pre-aggregated per-email engagement DataFrame from
        KlaviyoClient.fetch_email_engagement() and pass it through unchanged.
        Exists as a named step to keep pipeline orchestration symmetric.
        Returns an empty DataFrame if input is empty.
        """
        if klaviyo_df is None or klaviyo_df.empty:
            return pd.DataFrame()
        return klaviyo_df.copy()

    def enrich_customer_features(
        self,
        rfm_df: pd.DataFrame,
        klaviyo_df: pd.DataFrame,
        clv_dfs: dict,
    ) -> pd.DataFrame:
        """
        Join Klaviyo email engagement and GCS CLV scores onto the customer RFM table.

        klaviyo_df: output of KlaviyoClient.fetch_email_engagement() — per-email.
        clv_dfs: dict with keys 'clv_scores.parquet', 'ml_clv_rf.parquet',
                 'ml_clv_xgboost.parquet' — each a DataFrame with customer_id index.
                 Empty dict is valid — CLV columns will be NaN.

        Customers absent from Klaviyo → 0 for integer count cols,
        NaN for click_to_open_rate and days_since_last_open.
        Customers absent from CLV parquets → NaN for all CLV columns.
        """
        df = rfm_df.copy()

        # ── Join Klaviyo ──────────────────────────────────────────────────────
        klav_cols = [
            "total_opens", "total_clicks", "total_bounces",
            "total_unsubscribes", "total_spam_complaints",
            "click_to_open_rate", "days_since_last_open", "campaign_count",
        ]
        int_klav_cols = [
            "total_opens", "total_clicks", "total_bounces",
            "total_unsubscribes", "total_spam_complaints", "campaign_count",
        ]

        if klaviyo_df is not None and not klaviyo_df.empty and "email" in klaviyo_df.columns:
            df = df.merge(klaviyo_df[["email"] + klav_cols], on="email", how="left")
        else:
            for col in klav_cols:
                df[col] = float("nan")

        for col in int_klav_cols:
            df[col] = df[col].fillna(0).astype(int)

        # ── Join BG/NBD CLV scores ────────────────────────────────────────────
        clv_bgnbd_cols = {
            "clv_bgnbd_2w":  "clv_2w",
            "clv_bgnbd_1m":  "clv_1m",
            "clv_bgnbd_12m": "clv_12m",
            "p_alive":       "p_alive",
        }
        for out_col in clv_bgnbd_cols:
            df[out_col] = float("nan")

        clv_parquet = clv_dfs.get("clv_scores.parquet")
        if clv_parquet is not None and not clv_parquet.empty:
            clv = clv_parquet.copy()
            if clv.index.name == "customer_id":
                clv = clv.reset_index()
            # Strip GIDs if present
            clv["customer_id"] = clv["customer_id"].astype(str).str.split("/").str[-1]
            for out_col, src_col in clv_bgnbd_cols.items():
                if src_col in clv.columns:
                    df = df.merge(
                        clv[["customer_id", src_col]].rename(columns={src_col: out_col + "_clv"}),
                        on="customer_id", how="left",
                    )
                    df[out_col] = df[out_col + "_clv"]
                    df = df.drop(columns=[out_col + "_clv"])

        # ── Join RF CLV predictions ───────────────────────────────────────────
        df["predicted_revenue_12m_rf"] = float("nan")
        df["predicted_clv_tier"]        = None

        rf_parquet = clv_dfs.get("ml_clv_rf.parquet")
        if rf_parquet is not None and not rf_parquet.empty:
            rf = rf_parquet.copy()
            if rf.index.name == "customer_id":
                rf = rf.reset_index()
            rf["customer_id"] = rf["customer_id"].astype(str)
            cols_rf = ["customer_id"]
            if "predicted_revenue_12m" in rf.columns:
                cols_rf.append("predicted_revenue_12m")
            if "predicted_clv_tier" in rf.columns:
                cols_rf.append("predicted_clv_tier")
            rf_rename = rf[cols_rf].rename(columns={"predicted_revenue_12m": "predicted_revenue_12m_rf_new"})
            df = df.merge(rf_rename, on="customer_id", how="left")
            if "predicted_revenue_12m_rf_new" in df.columns:
                df["predicted_revenue_12m_rf"] = df["predicted_revenue_12m_rf_new"]
                df = df.drop(columns=["predicted_revenue_12m_rf_new"])
            if "predicted_clv_tier_y" in df.columns:
                df["predicted_clv_tier"] = df["predicted_clv_tier_y"]
                df = df.drop(columns=["predicted_clv_tier_y", "predicted_clv_tier_x"], errors="ignore")
            elif "predicted_clv_tier" not in df.columns:
                df["predicted_clv_tier"] = None

        # ── Join XGBoost CLV predictions ──────────────────────────────────────
        df["predicted_revenue_12m_xgb"] = float("nan")

        xgb_parquet = clv_dfs.get("ml_clv_xgboost.parquet")
        if xgb_parquet is not None and not xgb_parquet.empty:
            xgb = xgb_parquet.copy()
            if xgb.index.name == "customer_id":
                xgb = xgb.reset_index()
            xgb["customer_id"] = xgb["customer_id"].astype(str)
            if "predicted_revenue_12m" in xgb.columns:
                df = df.merge(
                    xgb[["customer_id", "predicted_revenue_12m"]].rename(
                        columns={"predicted_revenue_12m": "predicted_revenue_12m_xgb_new"}
                    ),
                    on="customer_id", how="left",
                )
                df["predicted_revenue_12m_xgb"] = df["predicted_revenue_12m_xgb_new"]
                df = df.drop(columns=["predicted_revenue_12m_xgb_new"])

        return df

    def check_feature_quality(self, df: pd.DataFrame) -> None:
        """
        Report missing values per column.
        NaN in Tier 2 Shopify columns is expected and correct — not a data quality issue.
        """
        missing = df.isnull().sum().sort_values(ascending=False)
        missing = missing[missing > 0]

        if missing.empty:
            return

