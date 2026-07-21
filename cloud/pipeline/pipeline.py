import os
from datetime import datetime, timezone

import pandas as pd


def _mem(label: str, df: pd.DataFrame = None) -> None:
    """Print current process RSS memory and optional DataFrame size."""
    rss_mb = 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    rss_mb = int(line.split()[1]) / 1024
                    break
    except OSError:
        pass  # not on Linux (local dev)
    df_info = ""
    if df is not None:
        mb = df.memory_usage(deep=True).sum() / 1024 / 1024
        df_info = f" | df={mb:.1f}MB rows={len(df):,}"
    print(f"[MEM] {label}: process={rss_mb:.0f}MB{df_info}")

from bq import BQ
from config import Config
from feature_engineer import FeatureEngineer
from ga4_client import GA4Client
from shopify_client import ShopifyClient


class Pipeline:
    """
    Orchestrates Shopify + GA4 data pulls (in parallel), feature engineering,
    and BigQuery persistence across all three schema layers.

    GA4 data is fetched exclusively from the BigQuery GA4 export — no GA4
    Reporting API calls are made anywhere in this pipeline.
    """

    def __init__(self, config: Config):
        self.cfg     = config
        self.bq      = BQ(
            credentials_path = config.CREDENTIALS_PATH,
            gcp_project      = config.GCP_PROJECT_ID,
            bq_dataset       = config.BQ_DATASET,
            bq_location      = config.BQ_LOCATION,
        )
        self.shopify = ShopifyClient(
            shop_domain  = config.SHOP_DOMAIN,
            access_token = config.ACCESS_TOKEN,
            api_version  = config.API_VERSION,
        )
        self.ga4 = GA4Client(
            credentials_path = config.CREDENTIALS_PATH,
            property_id      = config.GA4_PROPERTY_ID,
            gcp_project      = config.GCP_PROJECT_ID,
            bq_dataset       = config.GA4_BQ_DATASET,
            bq_location      = config.BQ_LOCATION,
        )
        self.fe = FeatureEngineer()

    # ── Pull: Shopify ─────────────────────────────────────────────────────────

    def pull_shopify(self) -> dict:
        cfg = self.cfg
        _mem("shopify: start")
        print("Start shopify data load")
        if cfg.SHOPIFY_MODE == "skip":
            df_customers  = pd.read_parquet(f"{cfg.SAVE_PATH}/customers.parquet")
            df_orders     = pd.read_parquet(f"{cfg.SAVE_PATH}/orders.parquet")
            df_line_items = pd.read_parquet(f"{cfg.SAVE_PATH}/line_items.parquet")
        else:
            df_customers, df_orders, df_line_items = self.shopify.bulk_run(
                poll_interval=cfg.POLL_INTERVAL
            )
            if cfg.SHOPIFY_MODE in ("start", "resume"):
                os.makedirs(cfg.SAVE_PATH, exist_ok=True)
                df_customers.to_parquet(f"{cfg.SAVE_PATH}/customers.parquet",   index=False)
                df_orders.to_parquet(f"{cfg.SAVE_PATH}/orders.parquet",         index=False)
                df_line_items.to_parquet(f"{cfg.SAVE_PATH}/line_items.parquet", index=False)

        _mem("shopify: bulk done", df_customers)
        _mem("shopify: orders",    df_orders)
        _mem("shopify: line_items",df_line_items)

        if cfg.FETCH_JOURNEY:
            utm_df, fulfillment_df = self.shopify.fetch_journey_and_fulfillment(
                max_customers=cfg.MAX_ROWS
            )
            df_orders = self.shopify.merge_enrichment(
                df_orders, utm_df=utm_df, fulfillment_df=fulfillment_df
            )

        fetched_at = datetime.now(timezone.utc).isoformat()
        self.bq.write_raw_shopify(df_customers, df_orders, df_line_items, fetched_at)
        _mem("shopify: after BQ write")
        print("shopify data load succesfull")

        # Raw tables are now in BQ. Trim line_items to only the 2 columns needed
        # downstream (product_title for session paths) — drops all financial columns.
        return {
            "customers" : df_customers,
            "orders"    : df_orders,
            "line_items": df_line_items[["order_id", "product_title"]].copy(),
        }

    # ── Pull: GA4 ─────────────────────────────────────────────────────────────

    def pull_ga4(self) -> dict:
        """
        Fetch funnel events and page metrics from BigQuery.
        Both calls query the raw GA4 events_* export — no Reporting API used.
        """
        cfg = self.cfg
        _mem("ga4: start")
        print("Start GA4 data load")

        print("GA4: fetching funnel events...")
        df_events = self.ga4.fetch_funnel_events(num_of_days=cfg.GA4_NUM_DAYS)
        _mem("ga4: after funnel_events", df_events)

        print("GA4: fetching page traffic...")
        df_pages = self.ga4.fetch_page_traffic(num_of_days=cfg.GA4_NUM_DAYS)
        _mem("ga4: after page_traffic", df_pages)

        print("GA4: fetching session paths...")
        df_paths = self.ga4.fetch_session_paths(num_of_days=cfg.GA4_NUM_DAYS)
        _mem("ga4: after session_paths", df_paths)

        fetched_at = datetime.now(timezone.utc).isoformat()
        self.bq.write_raw_ga4(df_events, df_pages, df_paths, fetched_at)
        _mem("ga4: after BQ write")

        print("GA4 data load succesfull")
        return {"events": df_events, "pages": df_pages, "paths": df_paths}

    # ── Pull: Klaviyo ─────────────────────────────────────────────────────────

    def pull_klaviyo(self) -> pd.DataFrame:
        """
        Fetch per-email engagement from Klaviyo.
        Returns an empty DataFrame (not None) when the API key is absent —
        enrich_customer_features() treats empty Klaviyo data as zero engagement.
        """
        api_key = self.cfg.KLAVIYO_PRIVATE_KEY
        if not api_key:
            # Local dev fallback: try JSON key file
            try:
                import sys as _sys2, os as _os2
                _mp = _os2.path.dirname(_os2.path.abspath(__file__))
                if _mp not in _sys2.path:
                    _sys2.path.insert(0, _mp)
                from klaviyo_client import KlaviyoClient
                client = KlaviyoClient.from_local_key()
                print("Klaviyo: using local JSON key file")
            except Exception as exc:
                print(f"WARNING: Klaviyo skipped — no key available ({exc})")
                return pd.DataFrame()
        else:
            import sys as _sys3, os as _os3
            _mp3 = _os3.path.dirname(_os3.path.abspath(__file__))
            if _mp3 not in _sys3.path:
                _sys3.path.insert(0, _mp3)
            from klaviyo_client import KlaviyoClient
            client = KlaviyoClient(api_key=api_key)

        try:
            from datetime import timedelta
            since = (datetime.now(timezone.utc) - timedelta(days=self.cfg.KLAVIYO_SINCE_DAYS)).strftime("%Y-%m-%d")
            df = client.fetch_email_engagement(since_date=since)
            print(f"Klaviyo pull complete: {len(df):,} emails with engagement data")
            return df
        except Exception as exc:
            import traceback
            print(f"WARNING: Klaviyo pull failed — {exc}")
            traceback.print_exc()
            return pd.DataFrame()

    # ── Load CLV scores ───────────────────────────────────────────────────────

    def load_clv_scores_from_gcs(self) -> dict:
        """
        Download pre-trained CLV score parquets from GCS to /tmp/.
        Falls back to SAVE_PATH (local parquet cache) when GCS_BUCKET is empty.
        Returns dict: {filename: DataFrame} for 3 CLV parquets.
        Returns {} if files are absent — enrich_customer_features() handles gracefully.
        """
        from pathlib import Path as _Path

        filenames = ["clv_scores.parquet", "ml_clv_rf.parquet", "ml_clv_xgboost.parquet", "ml_feature_matrix.parquet"]
        result    = {}

        bucket = self.cfg.GCS_BUCKET
        if bucket:
            try:
                from google.cloud import storage as _gcs
                prefix    = self.cfg.GCS_CLV_SCORES_PREFIX
                save_path = _Path(self.cfg.SAVE_PATH)
                save_path.mkdir(parents=True, exist_ok=True)
                gcs_client = _gcs.Client()
                bkt        = gcs_client.bucket(bucket)
                for fname in filenames:
                    blob       = bkt.blob(f"{prefix}{fname}")
                    local_path = save_path / fname
                    blob.download_to_filename(str(local_path))
                    result[fname] = pd.read_parquet(local_path)
                    print(f"GCS CLV: loaded {fname} ({len(result[fname]):,} rows)")
            except Exception as exc:
                import traceback
                print(f"WARNING: GCS CLV load failed — {exc}")
                traceback.print_exc()
                return {}
        else:
            save_path = _Path(self.cfg.SAVE_PATH)
            for fname in filenames:
                local_path = save_path / fname
                if local_path.exists():
                    result[fname] = pd.read_parquet(local_path)
                    print(f"Local CLV: loaded {fname} ({len(result[fname]):,} rows)")
                else:
                    print(f"Local CLV: {fname} not found at {local_path} — skipping")

        return result

    # ── Load CLV model bundles (pickles) ──────────────────────────────────────

    def load_model_bundles(self) -> dict:
        """Download the pickled CLV inference bundles from GCS to SAVE_PATH.

        Bundles: clv_bgnbd_bundle.pkl, ml_clv_rf_bundle.pkl,
        ml_clv_xgboost_bundle.pkl, inference_encoders.pkl.
        Falls back to SAVE_PATH (local pickles) when GCS_BUCKET is empty.
        Returns {} when nothing is available — inference is then skipped.
        """
        from pathlib import Path as _Path
        from shared.clv_inference import (
            BGNBD_BUNDLE, RF_BUNDLE, XGB_BUNDLE, ENCODERS_BUNDLE, load_bundles,
        )

        filenames = [BGNBD_BUNDLE, RF_BUNDLE, XGB_BUNDLE, ENCODERS_BUNDLE]
        save_path = _Path(self.cfg.SAVE_PATH)
        save_path.mkdir(parents=True, exist_ok=True)

        bucket = self.cfg.GCS_BUCKET
        if bucket:
            try:
                from google.cloud import storage as _gcs
                prefix     = self.cfg.GCS_MODELS_PREFIX
                gcs_client = _gcs.Client()
                bkt        = gcs_client.bucket(bucket)
                for fname in filenames:
                    blob = bkt.blob(f"{prefix}{fname}")
                    if not blob.exists():
                        print(f"GCS models: {fname} absent — skipping")
                        continue
                    blob.download_to_filename(str(save_path / fname))
                    print(f"GCS models: downloaded {fname}")
            except Exception as exc:
                import traceback
                print(f"WARNING: GCS model bundle load failed — {exc}")
                traceback.print_exc()

        bundles = load_bundles(save_path)
        print(f"Model bundles loaded: {sorted(bundles)}")
        return bundles

    # ── CLV inference on fresh data ───────────────────────────────────────────

    def run_inference(self, raw_results: dict, bundles: dict, klaviyo_df) -> dict:
        """Score customers with the pickled models on freshly pulled data.

        Produces in-memory frames keyed by the legacy score-parquet names and
        registers them in the shared source registry so the channel forecast can
        read them without any parquet. Returns the same dict for the customer-CLV
        enrichment step. Returns {} when bundles or Shopify data are missing.
        """
        if not bundles:
            print("CLV inference skipped — no model bundles available")
            return {}

        shopify = raw_results.get("shopify")
        if shopify is None:
            print("CLV inference skipped — Shopify data missing")
            return {}

        from pathlib import Path as _Path
        from shared import sources as _sources
        from shared.clv_inference import run_clv_inference

        df_orders    = shopify.get("orders")
        df_customers = shopify.get("customers")
        # line_items was trimmed in build_features — read product_type from BQ
        # (raw_shopify_line_items, written earlier this run) / cache locally.
        try:
            df_line_items = _sources.read(_Path(self.cfg.SAVE_PATH), "line_items.parquet")
        except Exception as exc:
            print(f"WARNING: line_items unavailable for inference ({exc}) — "
                  "first_product_type will be missing")
            df_line_items = None

        clv_dfs = run_clv_inference(
            df_orders, df_customers, df_line_items, bundles, df_klaviyo=klaviyo_df,
        )

        # Register for the channel forecast (reads via shared.sources).
        for name, frame in clv_dfs.items():
            _sources.set_frame(name, frame)

        print(f"CLV inference complete — produced {sorted(clv_dfs)}")
        return clv_dfs

    # ── Feature engineering ───────────────────────────────────────────────────

    def build_features(self, raw_results: dict) -> pd.DataFrame:
        shopify_raw = raw_results.get("shopify")
        ga4_raw     = raw_results.get("ga4")
        run_at      = datetime.now(timezone.utc).isoformat()
        print("Start BigQuery data load")

        if ga4_raw is None:
            raise RuntimeError("GA4 pull failed — cannot build features.")

        _mem("features: start")

        # Step 1: build funnel features, then free the raw event rows
        funnel_features = self.fe.build_funnel_features(ga4_raw["events"])
        del ga4_raw["events"]
        _mem("features: after funnel_features", funnel_features)

        # Step 2: build page features, then free the raw page rows
        page_features = self.fe.build_page_features(ga4_raw["pages"])
        del ga4_raw["pages"]
        _mem("features: after page_features", page_features)

        # Step 3: extract what we need from Shopify
        df_customers  = None
        df_orders_ref = None
        if shopify_raw is not None:
            self.fe.build_shopify_features(shopify_raw["orders"], shopify_raw["customers"])
            df_customers  = shopify_raw["customers"]
            df_orders_ref = shopify_raw["orders"]
        _mem("features: after shopify_features")

        # Step 4: build session paths, then free paths + line items
        path_df = self.fe.build_session_paths(
            df_paths      = ga4_raw.get("paths"),
            df_funnel     = funnel_features,
            df_orders     = df_orders_ref,
            df_line_items = shopify_raw["line_items"] if shopify_raw else None,
        )
        if shopify_raw:
            del shopify_raw["line_items"]
        del ga4_raw  # frees "paths"
        _mem("features: after session_paths", path_df)

        # Step 5: assemble feature table, then free intermediates
        feature_table = self.fe.assemble_feature_table(
            funnel_features, page_features,
            df_customers=df_customers,
            path_df=path_df,
        )
        del funnel_features, page_features, path_df
        _mem("features: after assemble", feature_table)

        feature_table = self.fe.assign_segment_labels(feature_table)
        self.fe.check_feature_quality(feature_table)

        # Step 6: write staging (needs orders + customers), then free them
        if shopify_raw is not None:
            self.bq.write_staging(df_orders_ref, df_customers, feature_table, run_at)
            del df_orders_ref, df_customers, shopify_raw
        _mem("features: after staging write")

        # Step 7: write final feature table
        self.bq.write_features(feature_table, run_at)
        _mem("features: after feature write")
        print("BigQuery data import successful")

        return feature_table

    # ── Main entry ────────────────────────────────────────────────────────────

    def run(self) -> None:
        # Cloud pipeline is BigQuery-native: the dashboard build, new-customer
        # projector and channel forecast read from BigQuery and pass intermediates
        # in-memory — no parquet is read or written. Override with
        # DASH_SOURCE=parquet for local dev against the parquet cache.
        os.environ.setdefault("DASH_SOURCE", "bq")

        self.bq.ensure_tables()
        print("created tables")

        # Dynamically determine GA4 window: days since last successful run + 1 overlap.
        # First-ever run uses the config fallback (30 days for a full historical load).
        ga4_days = self.bq.days_since_last_run(
            fallback_days = self.cfg.GA4_NUM_DAYS,
            min_days      = 3,
        )
        self.cfg.GA4_NUM_DAYS = ga4_days
        print(f"GA4 window: {ga4_days} day(s)")

        started_at  = datetime.now(timezone.utc).isoformat()
        raw_results = {}
        errors      = {}

        for source, pull_fn in [("shopify", self.pull_shopify), ("ga4", self.pull_ga4)]:
            try:
                raw_results[source] = pull_fn()
            except Exception as exc:
                import traceback
                errors[source] = str(exc)
                print(f"ERROR [{source}]: {exc}")
                traceback.print_exc()

        finished_at   = datetime.now(timezone.utc).isoformat()
        status        = "success" if not errors else f"partial_failure: {list(errors.keys())}"
        feature_rows  = 0

        if "ga4" not in errors:
            ft = self.build_features(raw_results)
            feature_rows = len(ft) if ft is not None else 0

        # ── CLV scoring ───────────────────────────────────────────────────────
        # Cloud (DASH_SOURCE=bq): load pickled model bundles and run inference on
        # the freshly pulled data — CLV predictions refresh every run, no parquet.
        # Local dev (DASH_SOURCE=parquet): reuse the precomputed score parquets.
        from shared import sources as _sources_clv
        _klaviyo_df = self.pull_klaviyo()
        if _sources_clv.use_bq():
            _bundles = self.load_model_bundles()
            _clv_dfs = self.run_inference(raw_results, _bundles, _klaviyo_df)
        else:
            _clv_dfs = self.load_clv_scores_from_gcs()

        # ── New-customer projections (feeds Groeiverwachting tab) ─────────────
        try:
            import sys as _sys_p, os as _os_p
            _repo_p = _os_p.path.dirname(_os_p.path.dirname(_os_p.path.abspath(__file__)))
            if _repo_p not in _sys_p.path:
                _sys_p.path.insert(0, _repo_p)
            from pathlib import Path as _Path_p
            from channel.new_customer_projector import project_new_customers as _project
            _project(cache_dir=_Path_p(self.cfg.SAVE_PATH))
        except Exception as _exc_p:
            import traceback as _tb_p
            print(f"WARNING: New-customer projection skipped — {_exc_p}")
            _tb_p.print_exc()

        # ── Channel CLV forecast ──────────────────────────────────────────────
        try:
            import sys as _sys, os as _os
            _repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
            if _repo_root not in _sys.path:
                _sys.path.insert(0, _repo_root)
            from pathlib import Path as _Path
            from channel.channel_forecast import ChannelForecastPipeline as _CFP
            _df_forecast = _CFP(cache_dir=_Path(self.cfg.SAVE_PATH), bq=self.bq).run()
            if _df_forecast is not None:
                self.bq.write_channel_forecast(_df_forecast, started_at)
                print(f"Channel forecast written to BQ: {len(_df_forecast)} rows")
            else:
                print("Channel forecast skipped (parquet cache absent or pipeline error)")
        except Exception as _exc:
            import traceback as _tb
            print(f"WARNING: Channel forecast skipped — {_exc}")
            _tb.print_exc()

        # ── Customer CLV enrichment ───────────────────────────────────────────
        try:
            _shopify = raw_results.get("shopify")
            if _shopify is not None:
                _rfm_df      = self.fe.build_customer_rfm(
                    _shopify["orders"], _shopify["customers"]
                )
                _klav_feat   = self.fe.build_klaviyo_features(_klaviyo_df)
                _enriched    = self.fe.enrich_customer_features(_rfm_df, _klav_feat, _clv_dfs)
                self.bq.write_customer_clv(_enriched)
                print(f"Customer CLV written to BQ: {len(_enriched):,} rows")
            else:
                print("Customer CLV skipped — Shopify pull failed")
        except Exception as _exc:
            import traceback as _tb
            print(f"WARNING: Customer CLV enrichment skipped — {_exc}")
            _tb.print_exc()

        # ── Dashboard dataset (channel x segment x month → BigQuery) ────────
        try:
            import sys as _sys_d, os as _os_d
            from pathlib import Path as _Path_d
            _repo_d = _os_d.path.dirname(_os_d.path.dirname(_os_d.path.abspath(__file__)))
            if _repo_d not in _sys_d.path:
                _sys_d.path.insert(0, _repo_d)
            from dashboard.build_all import run as _dash_run
            _dash_run(write_bq=True, cache_dir=_Path_d(self.cfg.SAVE_PATH))
            print("Dashboard table refreshed (dash_channel_segment_monthly)")
        except Exception as _exc:
            import traceback as _tb
            print(f"WARNING: Dashboard build skipped — {_exc}")
            _tb.print_exc()

        shopify_data   = raw_results.get("shopify")
        ga4_data       = raw_results.get("ga4")
        # Use .get() — build_features deletes keys from these dicts during processing
        shopify_rows   = len(shopify_data.get("customers", [])) if shopify_data else 0
        ga4_event_rows = len(ga4_data.get("events", []))        if ga4_data    else 0

        self.bq.log_run(
            started_at, finished_at, status,
            shopify_rows   = shopify_rows,
            ga4_event_rows = ga4_event_rows,
            feature_rows   = feature_rows,
            notes          = "; ".join(f"{k}: {v}" for k, v in errors.items()) or "all OK",
        )

        if errors:
            raise RuntimeError(f"Pipeline failed: {errors}")
        print("pipeline executeded succesfull")

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def recent_runs(self, n: int = 10) -> pd.DataFrame:
        return self.bq.recent_runs(n)


if __name__ == "__main__":
    Pipeline(Config()).run()
