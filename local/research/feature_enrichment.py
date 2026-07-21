import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    import pandas as pd
    import numpy as np
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))

    _IMPORT_ERR = (
        "This function is defined inside a Marimo cell in its source file and cannot be "
        "imported directly. Set DATA_SOURCE = 'parquet' to read from the local cache, or "
        "open the relevant loader notebook in Marimo and run it there first."
    )

    try:
        from Klaviyo_API_load import run_klaviyo_pipeline
    except ImportError:
        def run_klaviyo_pipeline(*args, **kwargs):
            raise RuntimeError(_IMPORT_ERR)

    try:
        from GA4_API_Load import (
            make_bq_client, load_funnel_events, load_user_paths, load_coupling,
            funnel_events_to_df, user_paths_to_df, coupling_to_df,
        )
        from ga4_identity import (
            attach_customer_to_sessions,
            build_ga4_identity_bridge,
            map_coupling_transactions,
            print_bridge_diagnostics,
        )
    except ImportError:
        def make_bq_client(*a, **kw):    raise RuntimeError(_IMPORT_ERR)
        def load_funnel_events(*a, **kw): raise RuntimeError(_IMPORT_ERR)
        def load_user_paths(*a, **kw):   raise RuntimeError(_IMPORT_ERR)
        def load_coupling(*a, **kw):     raise RuntimeError(_IMPORT_ERR)
        def funnel_events_to_df(*a, **kw): raise RuntimeError(_IMPORT_ERR)
        def user_paths_to_df(*a, **kw):  raise RuntimeError(_IMPORT_ERR)
        def coupling_to_df(*a, **kw):    raise RuntimeError(_IMPORT_ERR)
        def attach_customer_to_sessions(*a, **kw): raise RuntimeError(_IMPORT_ERR)
        def build_ga4_identity_bridge(*a, **kw): raise RuntimeError(_IMPORT_ERR)
        def map_coupling_transactions(*a, **kw): raise RuntimeError(_IMPORT_ERR)
        def print_bridge_diagnostics(*a, **kw): raise RuntimeError(_IMPORT_ERR)
    return (
        attach_customer_to_sessions,
        build_ga4_identity_bridge,
        coupling_to_df,
        funnel_events_to_df,
        load_coupling,
        load_funnel_events,
        load_user_paths,
        make_bq_client,
        np,
        pd,
        print_bridge_diagnostics,
        run_klaviyo_pipeline,
        user_paths_to_df,
    )


@app.cell
def _():
    from pathlib import Path as _Path
    # ── Toggle here ───────────────────────────────────────────────────────────
    # "parquet"  → load from local data/temp_data/*.parquet  (fast, no API)
    # "api"      → call Klaviyo + GA4 APIs, refresh local parquets
    # "bigquery" → read from BigQuery tables  (Cloud Run deployment)
    DATA_SOURCE = "api"

    _API_KEYS_DIR  = _Path(__file__).resolve().parents[2] / "data" / "API_keys"
    CACHE_DIR      = _Path(__file__).resolve().parents[2] / "data" / "temp_data"
    CREDENTIALS_PATH = str(_API_KEYS_DIR / "moodies-475114-b7890036b01f.json")
    BQ_PROJECT     = "moodies-475114"
    BQ_LOCATION    = "europe-west1"
    BQ_ENRICHED_TABLE = "Moodies.feat_enriched"
    GA4_NUM_DAYS   = 365  # research notebook: wider window for training data; prod pipeline uses 30 days
    return (
        BQ_ENRICHED_TABLE,
        BQ_LOCATION,
        BQ_PROJECT,
        CACHE_DIR,
        CREDENTIALS_PATH,
        DATA_SOURCE,
        GA4_NUM_DAYS,
    )


@app.cell
def _(BQ_LOCATION, BQ_PROJECT, CACHE_DIR, CREDENTIALS_PATH, DATA_SOURCE, pd):
    if DATA_SOURCE in ("parquet", "api"):
        # RFM table always comes from feature_store.py's parquet output.
        # DATA_SOURCE only affects how Klaviyo / GA4 data is loaded (cells below).
        df_rfm = pd.read_parquet(CACHE_DIR / "rfm_features.parquet")
    elif DATA_SOURCE == "bigquery":
        from google.cloud import bigquery as _bq
        from google.oauth2 import service_account as _sa
        _creds = _sa.Credentials.from_service_account_file(CREDENTIALS_PATH)
        _client = _bq.Client(project=BQ_PROJECT, credentials=_creds, location=BQ_LOCATION)
        df_rfm = _client.query("SELECT * FROM Moodies.stg_customer_profiles").to_dataframe()
    else:
        raise ValueError(f"Unknown DATA_SOURCE: {DATA_SOURCE!r}")

    print(f"RFM table loaded: {len(df_rfm):,} rows × {len(df_rfm.columns)} columns")
    print(f"Columns: {list(df_rfm.columns)}")
    return (df_rfm,)


@app.cell
def _(
    BQ_LOCATION,
    BQ_PROJECT,
    CACHE_DIR,
    CREDENTIALS_PATH,
    DATA_SOURCE,
    np,
    pd,
    run_klaviyo_pipeline,
):
    if DATA_SOURCE == "parquet":
        df_klav = pd.read_parquet(CACHE_DIR / "klaviyo_features.parquet")
    elif DATA_SOURCE == "api":
        _, _, df_merged = run_klaviyo_pipeline(full_reload=False)

        # Select and rename raw count columns
        _count_cols = ["email", "opens", "clicks", "bounces", "unsubscribes", "spam_complaints"]
        _available  = [c for c in _count_cols if c in df_merged.columns]
        _raw = df_merged[_available].copy()

        # Fill NaN counts with 0 (left-join artefact for non-engaged profiles)
        for _c in ["opens", "clicks", "bounces", "unsubscribes", "spam_complaints"]:
            if _c in _raw.columns:
                _raw[_c] = _raw[_c].fillna(0).astype(int)

        df_klav = pd.DataFrame()
        df_klav["email"]              = _raw["email"]
        df_klav["klav_opens"]         = _raw.get("opens",          0)
        df_klav["klav_clicks"]        = _raw.get("clicks",         0)
        df_klav["klav_bounced"]       = _raw.get("bounces",        0) > 0
        df_klav["klav_unsubscribed"]  = _raw.get("unsubscribes",   0) > 0
        df_klav["klav_spam"]          = _raw.get("spam_complaints",0) > 0
        df_klav["klav_click_to_open_rate"] = (
            df_klav["klav_clicks"] /
            df_klav["klav_opens"].replace(0, np.nan)
        ).fillna(0.0).clip(0.0, 1.0)

        df_klav = df_klav.dropna(subset=["email"])
        df_klav.to_parquet(CACHE_DIR / "klaviyo_features.parquet", index=False)
        print(f"Klaviyo features saved -> klaviyo_features.parquet")

    elif DATA_SOURCE == "bigquery":
        from google.cloud import bigquery as _bq
        from google.oauth2 import service_account as _sa
        _creds  = _sa.Credentials.from_service_account_file(CREDENTIALS_PATH)
        _client = _bq.Client(project=BQ_PROJECT, credentials=_creds, location=BQ_LOCATION)
        df_klav = _client.query("SELECT * FROM Moodies.feat_klaviyo").to_dataframe()

    print(f"Klaviyo features: {len(df_klav):,} rows  |  columns: {list(df_klav.columns)}")
    return (df_klav,)


@app.cell
def _(df_klav):
    print("=== Klaviyo Feature Validation ===\n")

    # [1] Shape
    print(f"[1] Shape: {len(df_klav):,} rows x {len(df_klav.columns)} columns")

    # [2] Null coverage
    print(f"\n[2] Null coverage:")
    for _col in df_klav.columns:
        _pct_null = df_klav[_col].isna().mean() * 100
        _flag = "  HIGH NULL" if _pct_null > 80 else ""
        print(f"    {_col:<35}: {100-_pct_null:.1f}% non-null{_flag}")

    # [3] Value ranges
    print(f"\n[3] Value range checks:")
    _checks = {
        "klav_opens >= 0"              : (df_klav["klav_opens"] >= 0).all(),
        "klav_clicks >= 0"             : (df_klav["klav_clicks"] >= 0).all(),
        "klav_click_to_open_rate in [0,1]": (
            df_klav["klav_click_to_open_rate"].between(0.0, 1.0)
        ).all(),
        "klav_bounced is bool"         : df_klav["klav_bounced"].dtype == bool,
        "klav_unsubscribed is bool"    : df_klav["klav_unsubscribed"].dtype == bool,
        "klav_spam is bool"            : df_klav["klav_spam"].dtype == bool,
    }
    for _label, _ok in _checks.items():
        print(f"    {_label:<45}: {'PASS' if _ok else 'PROBLEM'}")

    # [4] Engagement distribution
    print(f"\n[4] Engagement summary:")
    print(f"    Opens  - mean: {df_klav['klav_opens'].mean():.1f}  max: {df_klav['klav_opens'].max()}")
    print(f"    Clicks - mean: {df_klav['klav_clicks'].mean():.1f}  max: {df_klav['klav_clicks'].max()}")
    print(f"    Bounced: {df_klav['klav_bounced'].mean()*100:.1f}%  |  "
          f"Unsubscribed: {df_klav['klav_unsubscribed'].mean()*100:.1f}%  |  "
          f"Spam: {df_klav['klav_spam'].mean()*100:.1f}%")
    return


@app.cell
def _(
    CACHE_DIR,
    CREDENTIALS_PATH,
    DATA_SOURCE,
    GA4_NUM_DAYS,
    attach_customer_to_sessions,
    build_ga4_identity_bridge,
    coupling_to_df,
    funnel_events_to_df,
    load_coupling,
    load_funnel_events,
    load_user_paths,
    make_bq_client,
    pd,
    print_bridge_diagnostics,
    user_paths_to_df,
):
    if DATA_SOURCE == "parquet":
        df_ga4 = pd.read_parquet(CACHE_DIR / "ga4_features.parquet")
    else:
        _bq_client = make_bq_client(CREDENTIALS_PATH)

        df_orders_raw = pd.read_parquet(CACHE_DIR / "orders.parquet")
        df_customers_raw = pd.read_parquet(CACHE_DIR / "customers.parquet")
        if df_customers_raw["customer_id"].astype(str).str.contains("/").any():
            df_customers_raw["customer_id"] = (
                df_customers_raw["customer_id"].astype(str).str.split("/").str[-1]
            )

        _df_coupling = coupling_to_df(load_coupling(_bq_client, GA4_NUM_DAYS))
        _df_funnel = funnel_events_to_df(load_funnel_events(_bq_client, GA4_NUM_DAYS))

        # user_pseudo_id → customer_id: all sessions on browsers that purchased or logged in
        _pseudo_bridge, _bridge_diag = build_ga4_identity_bridge(
            _df_coupling, _df_funnel, df_orders_raw, df_customers_raw,
        )
        _df_funnel_c = attach_customer_to_sessions(_df_funnel, _pseudo_bridge)
        print_bridge_diagnostics(_bridge_diag, _df_funnel_c)

        _ga4_funnel = _df_funnel_c.groupby("customer_id").agg(
            avg_funnel_depth      = ("funnel_depth",      "mean"),
            ga4_conversion_rate   = ("converted",         "mean"),
            ga4_checkout_rate     = ("reached_checkout",  "mean"),
            avg_events_per_session= ("event_count",       "mean"),
            ga4_session_count     = ("session_id",        "count"),
        ).reset_index()

        # ── Path features (same pseudo_id bridge — includes browse-only sessions) ──
        _df_paths = user_paths_to_df(load_user_paths(_bq_client, GA4_NUM_DAYS))
        _df_paths_c = attach_customer_to_sessions(_df_paths, _pseudo_bridge)

        _df_paths_c["is_page_view"]        = _df_paths_c["event_name"] == "page_view"
        _df_paths_c["is_product_page"]     = _df_paths_c["page_path"].str.contains("/products/", na=False)
        _df_paths_c["is_add_to_cart"]      = _df_paths_c["event_name"] == "add_to_cart"
        _df_paths_c["is_view_item"]        = _df_paths_c["event_name"] == "view_item"
        _df_paths_c["is_view_item_list"]   = _df_paths_c["event_name"] == "view_item_list"
        _df_paths_c["is_remove_from_cart"] = _df_paths_c["event_name"] == "remove_from_cart"
        _df_paths_c["is_select_item"]      = _df_paths_c["event_name"] == "select_item"
        _df_paths_c["is_search_event"]     = (
            (_df_paths_c["event_name"] == "search") |
            _df_paths_c["page_path"].str.contains("search", na=False)
        )
        _df_paths_c["time_s"] = _df_paths_c["seconds_since_last_event"].fillna(0)

        _session_agg = _df_paths_c.groupby(["customer_id", "session_id"]).agg(
            n_pages                = ("is_page_view",          "sum"),
            time_on_site           = ("time_s",                "sum"),
            saw_product            = ("is_product_page",       "any"),
            fired_add_to_cart      = ("is_add_to_cart",        "any"),
            fired_view_item        = ("is_view_item",           "any"),
            fired_view_item_list   = ("is_view_item_list",      "any"),
            fired_remove_from_cart = ("is_remove_from_cart",    "any"),
            fired_select_item      = ("is_select_item",         "any"),
            fired_search           = ("is_search_event",        "any"),
        ).reset_index()

        _ga4_paths = _session_agg.groupby("customer_id").agg(
            avg_pages_per_session    = ("n_pages",                "mean"),
            avg_time_on_site_seconds = ("time_on_site",           "mean"),
            product_page_ratio       = ("saw_product",            "mean"),
            add_to_cart_rate         = ("fired_add_to_cart",      "mean"),
            view_item_rate           = ("fired_view_item",         "mean"),
            view_item_list_rate      = ("fired_view_item_list",    "mean"),
            remove_from_cart_rate    = ("fired_remove_from_cart",  "mean"),
            select_item_rate         = ("fired_select_item",       "mean"),
            search_rate              = ("fired_search",            "mean"),
        ).reset_index()

        # ── Combine funnel + path ────────────────────────────────────────────
        df_ga4 = _ga4_funnel.merge(_ga4_paths, on="customer_id", how="outer")

        if DATA_SOURCE == "api":
            df_ga4.to_parquet(CACHE_DIR / "ga4_features.parquet", index=False)
            print(f"GA4 features saved -> ga4_features.parquet")
        elif DATA_SOURCE == "bigquery":
            from google.cloud import bigquery as _bq_mod
            _job = _bq_client.load_table_from_dataframe(
                df_ga4,
                "Moodies.feat_ga4",
                job_config=_bq_mod.LoadJobConfig(write_disposition="WRITE_TRUNCATE"),
            )
            _job.result()

    print(f"GA4 features: {len(df_ga4):,} rows  |  columns: {list(df_ga4.columns)}")
    return (df_ga4,)


@app.cell
def _(df_ga4, df_rfm):
    _total_customers = len(df_rfm)
    _coverage_pct    = len(df_ga4) / _total_customers * 100

    print("=== GA4 Feature Validation ===\n")

    # [1] Coverage
    print(f"[1] Coverage: {len(df_ga4):,} customers with GA4 data "
          f"({_coverage_pct:.1f}% of {_total_customers:,} total)")
    if _coverage_pct > 15:
        print("    WARNING Coverage >15% -- check coupling join logic for duplicates")
    else:
        print("    Expected: ~1.5-6% of all purchasers (GA4 cookie rarely links to Shopify)")
        print("    ~5% of customers with a purchase in the GA4 lookback window is typical")

    # [2] Null coverage
    print(f"\n[2] Null coverage:")
    for _col in df_ga4.columns:
        _pct = df_ga4[_col].isna().mean() * 100
        print(f"    {_col:<35}: {100-_pct:.1f}% non-null")

    # [3] Value range checks
    print(f"\n[3] Value range checks:")
    _checks = {
        "avg_funnel_depth in [0,4]"         : df_ga4["avg_funnel_depth"].between(0, 4).all(),
        "ga4_conversion_rate in [0,1]"      : df_ga4["ga4_conversion_rate"].between(0, 1).all(),
        "ga4_checkout_rate in [0,1]"        : df_ga4["ga4_checkout_rate"].between(0, 1).all(),
        "avg_events_per_session >= 0"       : (df_ga4["avg_events_per_session"] >= 0).all(),
        "ga4_session_count >= 1"            : (df_ga4["ga4_session_count"] >= 1).all(),
        "avg_pages_per_session >= 0"        : (df_ga4["avg_pages_per_session"] >= 0).all(),
        "avg_time_on_site_seconds >= 0"     : (df_ga4["avg_time_on_site_seconds"] >= 0).all(),
        "product_page_ratio in [0,1]"       : df_ga4["product_page_ratio"].between(0, 1).all(),
        "add_to_cart_rate in [0,1]"         : df_ga4["add_to_cart_rate"].between(0, 1).all(),
        "view_item_rate in [0,1]"           : df_ga4["view_item_rate"].between(0, 1).all(),
        "view_item_list_rate in [0,1]"      : df_ga4["view_item_list_rate"].between(0, 1).all(),
        "remove_from_cart_rate in [0,1]"    : df_ga4["remove_from_cart_rate"].between(0, 1).all(),
        "select_item_rate in [0,1]"         : df_ga4["select_item_rate"].between(0, 1).all(),
        "search_rate in [0,1]"              : df_ga4["search_rate"].between(0, 1).all(),
    }
    for _label, _ok in _checks.items():
        print(f"    {_label:<45}: {'PASS' if _ok else 'PROBLEM'}")
    return


@app.cell
def _(df_ga4, df_klav, df_rfm):
    # Klaviyo join: via email (exclude NO_EMAIL placeholder)
    _rfm_emails = df_rfm[df_rfm["email"] != "NO_EMAIL"][["customer_id", "email"]]
    _klav_mapped = _rfm_emails.merge(df_klav, on="email", how="left").drop(columns=["email"])

    # GA4 join: via customer_id
    df_enriched = (
        df_rfm
        .merge(_klav_mapped, on="customer_id", how="left")
        .merge(df_ga4,       on="customer_id", how="left")
    )

    print("=== Enriched table assembled ===")
    print(f"  Rows    : {len(df_enriched):,}")
    print(f"  Columns : {len(df_enriched.columns)}")
    print(f"  Klaviyo coverage : {df_enriched['klav_opens'].notna().mean()*100:.1f}%")
    print(f"  GA4 coverage     : {df_enriched['avg_funnel_depth'].notna().mean()*100:.1f}%")
    return (df_enriched,)


@app.cell
def _(df_enriched):
    # ── Vanderveld (2016) visitor-type classification ─────────────────────────
    # Priority order: highest funnel stage reached wins.
    # Customers with no GA4 data at all receive "Unknown".
    #
    # Tune these thresholds to split categories more aggressively.
    _CART_CREATOR_MIN     = 0.0   # any session with add_to_cart qualifies
    _PRODUCT_VIEWER_MIN   = 0.0   # any session with view_item qualifies
    _CATEGORY_BROWSER_MIN = 0.0   # any session with view_item_list qualifies

    _GA4_COLS = [
        "ga4_conversion_rate", "ga4_checkout_rate", "add_to_cart_rate",
        "view_item_rate", "view_item_list_rate", "avg_funnel_depth",
    ]

    _df = df_enriched.copy()

    # Customers with zero GA4 coverage get "Unknown"
    _has_ga4 = _df[_GA4_COLS].notna().any(axis=1)

    _df["vanderveld_type"] = "Unknown"

    # Apply rules bottom-up (lowest priority first, higher priority overwrites)
    _eligible = _df.index[_has_ga4]

    # 6. Bouncer — has GA4 data but no meaningful interaction
    _df.loc[_eligible, "vanderveld_type"] = "Bouncer"

    # 5. Category Browser — browsed a collection page
    _mask = _has_ga4 & _df["view_item_list_rate"].fillna(0).gt(_CATEGORY_BROWSER_MIN)
    _df.loc[_mask, "vanderveld_type"] = "Category Browser"

    # 4. Product Viewer — viewed a product detail page
    _mask = _has_ga4 & _df["view_item_rate"].fillna(0).gt(_PRODUCT_VIEWER_MIN)
    _df.loc[_mask, "vanderveld_type"] = "Product Viewer"

    # 3. Cart Creator — added to cart but never reached checkout
    _mask = (
        _has_ga4
        & _df["add_to_cart_rate"].fillna(0).gt(_CART_CREATOR_MIN)
        & _df["ga4_checkout_rate"].fillna(0).eq(0)
    )
    _df.loc[_mask, "vanderveld_type"] = "Cart Creator"

    # 2. Checkout Abandoner — reached checkout but did not purchase
    _mask = (
        _has_ga4
        & _df["ga4_checkout_rate"].fillna(0).gt(0)
        & _df["ga4_conversion_rate"].fillna(0).eq(0)
    )
    _df.loc[_mask, "vanderveld_type"] = "Checkout Abandoner"

    # 1. Buyer — completed at least one purchase
    _mask = _has_ga4 & _df["ga4_conversion_rate"].fillna(0).gt(0)
    _df.loc[_mask, "vanderveld_type"] = "Buyer"

    df_enriched_classified = _df

    # ── Distribution report ───────────────────────────────────────────────────
    print("=== Vanderveld Classification Distribution ===\n")
    _counts = df_enriched_classified["vanderveld_type"].value_counts()
    _total  = len(df_enriched_classified)
    for _label, _n in _counts.items():
        print(f"  {_label:<22} {_n:>7,}  ({_n / _total:.1%})")
    print(f"\n  Total customers: {_total:,}")
    print(f"  With GA4 data  : {_has_ga4.sum():,}  ({_has_ga4.mean():.1%})")
    print(f"  Without GA4    : {(~_has_ga4).sum():,}  ({(~_has_ga4).mean():.1%})")
    return (df_enriched_classified,)


@app.cell
def _(CACHE_DIR, DATA_SOURCE, df_enriched_classified, pd):
    # ── Vanderveld ordinal mapping ────────────────────────────────────────────
    _VANDERVELD_ORDER = {
        "Unknown"            : -1,
        "Bouncer"            :  0,
        "Category Browser"   :  1,
        "Product Viewer"     :  2,
        "Cart Creator"       :  3,
        "Checkout Abandoner" :  4,
        "Buyer"              :  5,
    }

    # ── Columns to label-encode (low-cardinality categoricals) ───────────────
    _CAT_COLS = [
        "email_marketing_state",
        "acquisition_channel",
        "first_product_type",
        "country_code",
    ]

    # ── Boolean columns → int ─────────────────────────────────────────────────
    _BOOL_COLS = ["has_returned", "klav_bounced", "klav_unsubscribed", "klav_spam"]

    _df = df_enriched_classified.copy()

    # Set customer_id as index (preserves it without treating it as a feature)
    _df = _df.set_index("customer_id")

    # Drop email (string identifier, not a learnable feature)
    _df = _df.drop(columns=["email"], errors="ignore")

    # Convert first_order_date → integer (days since 2020-01-01)
    _epoch = pd.Timestamp("2020-01-01", tz="UTC")
    if "first_order_date" in _df.columns:
        _df["first_order_date"] = (
            pd.to_datetime(_df["first_order_date"], utc=True)
            .sub(_epoch)
            .dt.days
            .astype("int64")
        )

    # Boolean columns: fill NaN with 0, then cast to int
    for _col in _BOOL_COLS:
        if _col in _df.columns:
            _df[_col] = _df[_col].fillna(False).astype(int)

    # has_used_search may still exist in parquet cache — encode it if present
    if "has_used_search" in _df.columns:
        _df["has_used_search"] = _df["has_used_search"].fillna(False).astype(int)

    # Vanderveld type → ordinal int
    _df["vanderveld_type"] = (
        _df["vanderveld_type"].map(_VANDERVELD_ORDER).fillna(-1).astype(int)
    )

    # NF-04: map raw Shopify source_name to clean marketing channel labels
    # This lookup must run before the label-encoding loop below.
    SOURCE_NAME_TO_CHANNEL = {
        "web":                 "Unknown/Direct",
        "Matrixify App":       "Import/Migration",
        "251087257601":        "Unknown/Direct",
        "shopify_draft_order": "Draft Order",
    }

    if "acquisition_channel" in _df.columns:
        _df["acquisition_channel"] = _df["acquisition_channel"].map(SOURCE_NAME_TO_CHANNEL).fillna("Unknown/Direct")

    if __debug__:
        assert SOURCE_NAME_TO_CHANNEL["web"] == "Unknown/Direct"
        assert SOURCE_NAME_TO_CHANNEL["Matrixify App"] == "Import/Migration"
        assert SOURCE_NAME_TO_CHANNEL["251087257601"] == "Unknown/Direct"
        assert SOURCE_NAME_TO_CHANNEL["shopify_draft_order"] == "Draft Order"
        assert set(SOURCE_NAME_TO_CHANNEL.keys()) == {"web", "Matrixify App", "251087257601", "shopify_draft_order"}

    # Low-cardinality categoricals → label codes (-1 = NaN/unseen)
    # Capture the exact category ordering so the cloud can reproduce identical
    # int codes at inference time (train/serve parity — see shared/clv_inference.py).
    _cat_categories = {}
    for _col in _CAT_COLS:
        if _col in _df.columns:
            _cat = pd.Categorical(_df[_col].fillna("__missing__"))
            _cat_categories[_col] = list(_cat.categories)
            _df[_col] = _cat.codes

    # Fill remaining NaNs with column median (covers sparse GA4 + Klaviyo columns)
    # Exclude days_to_second_purchase — NaN means one-time buyer, not missing data.
    # It is filled with -1 separately below so the sentinel is preserved.
    _numeric_cols = _df.select_dtypes(include="number").columns.difference(
        ["days_to_second_purchase"]
    )
    _df[_numeric_cols] = _df[_numeric_cols].fillna(_df[_numeric_cols].median())

    # One-time buyers (frequency == 1) have no second purchase: use -1 as sentinel.
    _df["days_to_second_purchase"] = _df["days_to_second_purchase"].fillna(-1)

    df_model = _df

    # ── Validation report ────────────────────────────────────────────────────
    print("=== df_model Validation ===\n")
    print(f"[1] Shape: {df_model.shape[0]:,} rows x {df_model.shape[1]} columns")

    _remaining_nan = df_model.isna().sum()
    _nan_cols = _remaining_nan[_remaining_nan > 0]
    if _nan_cols.empty:
        print("[2] NaN check: PASS — no NaN values remain")
    else:
        print("[2] NaN check: PROBLEM — columns with NaN:")
        for _c, _n in _nan_cols.items():
            print(f"    {_c}: {_n} NaNs")

    _non_numeric = [c for c in df_model.columns if not pd.api.types.is_numeric_dtype(df_model[c])]
    if not _non_numeric:
        print("[3] Dtype check: PASS — all columns are numeric")
    else:
        print(f"[3] Dtype check: PROBLEM — non-numeric columns: {_non_numeric}")

    print(f"\n[4] vanderveld_type value counts:")
    _rev_map = {v: k for k, v in _VANDERVELD_ORDER.items()}
    for _code, _n in df_model["vanderveld_type"].value_counts().sort_index().items():
        print(f"    {_code} ({_rev_map.get(_code, '?'):<22}): {_n:,}")

    if DATA_SOURCE in ("parquet", "api"):
        _out = CACHE_DIR / "model_features.parquet"
        df_model.to_parquet(_out)
        print(f"\nSaved -> {_out.name}  ({df_model.shape[0]:,} rows x {df_model.shape[1]} cols)")

        # ── Inference encoder codebook for BQ-native cloud scoring ─────────────
        # Persists the categorical orderings + column medians so the cloud builds
        # a byte-identical feature vector (see shared/clv_inference.py).
        import joblib as _joblib

        _numeric_cols_med = df_model.select_dtypes(include="number").columns
        _encoders = {
            "first_product_type_categories": _cat_categories.get("first_product_type"),
            "acquisition_channel_categories": _cat_categories.get("acquisition_channel"),
            "medians": df_model[_numeric_cols_med].median().to_dict(),
        }
        _joblib.dump(_encoders, CACHE_DIR / "inference_encoders.pkl")
        print(f"Saved -> inference_encoders.pkl  "
              f"(first_product_type: {len(_encoders['first_product_type_categories'] or [])} cats, "
              f"acquisition_channel: {len(_encoders['acquisition_channel_categories'] or [])} cats)")
    return


@app.cell
def _(df_enriched):
    print("=== Final Enriched Table -- Validation Report ===\n")

    # [1] Shape & uniqueness
    _n_dupes = len(df_enriched) - df_enriched["customer_id"].nunique()
    print(f"[1] Shape: {len(df_enriched):,} rows x {len(df_enriched.columns)} columns")
    print(f"    Duplicate customer_ids: {_n_dupes}  {'PASS' if _n_dupes == 0 else 'PROBLEM'}")

    # [2] Null% per column group
    _rfm_cols   = ["recency_days","frequency","monetary","avg_order_value","discount_rate"]
    _klav_cols  = ["klav_opens","klav_clicks","klav_click_to_open_rate",
                   "klav_bounced","klav_unsubscribed","klav_spam"]
    _ga4_cols   = ["avg_funnel_depth","ga4_conversion_rate","ga4_checkout_rate",
                   "avg_events_per_session","ga4_session_count",
                   "avg_pages_per_session","avg_time_on_site_seconds",
                   "product_page_ratio","add_to_cart_rate","view_item_rate",
                   "view_item_list_rate","remove_from_cart_rate",
                   "select_item_rate","search_rate"]

    print("\n[2] Coverage by feature group:")
    for _group, _cols in [("RFM", _rfm_cols), ("Klaviyo", _klav_cols), ("GA4", _ga4_cols)]:
        _pcts = [df_enriched[c].notna().mean()*100 for c in _cols if c in df_enriched.columns]
        _avg  = sum(_pcts) / len(_pcts) if _pcts else 0
        print(f"    {_group:<10}: avg {_avg:.1f}% non-null")

    # [3] RFM checks (must all pass -- full coverage expected)
    print("\n[3] RFM integrity checks:")
    _checks = {
        "recency_days >= 0"    : (df_enriched["recency_days"] >= 0).all(),
        "frequency >= 1"       : (df_enriched["frequency"] >= 1).all(),
        "monetary >= 0"        : (df_enriched["monetary"] >= 0).all(),
        "customer_id numeric"  : df_enriched["customer_id"].str.isnumeric().all(),
    }
    for _label, _ok in _checks.items():
        print(f"    {_label:<35}: {'PASS' if _ok else 'PROBLEM'}")
    print()
    return


@app.cell
def _(
    BQ_ENRICHED_TABLE,
    BQ_LOCATION,
    BQ_PROJECT,
    CACHE_DIR,
    CREDENTIALS_PATH,
    DATA_SOURCE,
    df_enriched,
):
    if DATA_SOURCE in ("parquet", "api"):
        _out = CACHE_DIR / "enriched.parquet"
        df_enriched.to_parquet(_out, index=False)
        print(f"Saved enriched table -> {_out.name}")
        print(f"   {len(df_enriched):,} rows x {len(df_enriched.columns)} columns")
    elif DATA_SOURCE == "bigquery":
        from google.cloud import bigquery as _bq
        from google.oauth2 import service_account as _sa
        _creds  = _sa.Credentials.from_service_account_file(CREDENTIALS_PATH)
        _client = _bq.Client(project=BQ_PROJECT, credentials=_creds, location=BQ_LOCATION)
        _job = _client.load_table_from_dataframe(
            df_enriched, BQ_ENRICHED_TABLE,
            job_config=_bq.LoadJobConfig(write_disposition="WRITE_TRUNCATE"),
        )
        _job.result()
        print(f"Written to BigQuery: {BQ_ENRICHED_TABLE}")
    return


if __name__ == "__main__":
    app.run()
