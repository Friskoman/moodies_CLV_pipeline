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

    try:
        from Shopify_API_load import run_shopify_pipeline
    except ImportError:
        def run_shopify_pipeline():
            raise RuntimeError(
                "run_shopify_pipeline() is defined inside a Marimo cell in Shopify_API_load.py "
                "and cannot be imported directly. Set USE_CACHE = True to read from the local "
                "parquet cache, or open Shopify_API_load.py in Marimo and run it there first."
            )
    return np, pd, run_shopify_pipeline


@app.cell
def _(pd):
    TODAY = pd.Timestamp.now(tz="UTC").normalize()
    EPOCH = pd.Timestamp(0, tz="UTC")  # sentinel Main.py uses to mark non-cancelled orders
    return EPOCH, TODAY


@app.cell
def _():
    # ── Toggle here ───────────────────────────────────────────────────────────
    # True  → load from local Parquet files (fast, no API call)
    # False → call Shopify API and overwrite the local cache with fresh data
    USE_CACHE = False
    return (USE_CACHE,)


@app.cell
def _(USE_CACHE, pd, run_shopify_pipeline):
    from pathlib import Path as _Path

    _CACHE_DIR = _Path(__file__).resolve().parents[2] / "data" / "temp_data"

    if USE_CACHE and (_CACHE_DIR / "customers.parquet").exists():
        print("=== Loading Shopify data from local cache ===")
        df_customers_raw  = pd.read_parquet(_CACHE_DIR / "customers.parquet")
        df_orders_raw     = pd.read_parquet(_CACHE_DIR / "orders.parquet")
        df_line_items_raw = pd.read_parquet(_CACHE_DIR / "line_items.parquet")
    else:
        print("=== Loading Shopify data from API ===")
        df_customers_raw, df_orders_raw, df_line_items_raw = run_shopify_pipeline()
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df_customers_raw.to_parquet(_CACHE_DIR / "customers.parquet", index=False)
        df_orders_raw.to_parquet(_CACHE_DIR / "orders.parquet", index=False)
        df_line_items_raw.to_parquet(_CACHE_DIR / "line_items.parquet", index=False)
        print(f"  Cache saved → {_CACHE_DIR}")

    print(f"  customers : {len(df_customers_raw):,} rows")
    print(f"  orders    : {len(df_orders_raw):,} rows")
    print(f"  line items: {len(df_line_items_raw):,} rows")
    return df_customers_raw, df_line_items_raw, df_orders_raw


@app.cell
def _(df_customers_raw, df_line_items_raw, df_orders_raw, np, pd):
    df_orders     = df_orders_raw.copy()
    df_customers  = df_customers_raw.copy()
    df_line_items = df_line_items_raw.copy()

    # Orders
    df_orders["order_cancelled_at"] = pd.to_datetime(
        df_orders["order_cancelled_at"].fillna(pd.Timestamp(0)), utc=True
    )
    df_orders["cancel_reason"].fillna("NO_RETURN", inplace=True)
    df_orders.dropna(subset=["customer_id"], inplace=True)
    df_orders.dropna(subset=["shipping_country"], inplace=True)

    # Line items — fill missing product fields using known SKU mappings
    known_line_items = df_line_items.dropna(subset=["sku", "product_id"])
    df_line_items["product_tags"] = df_line_items["product_tags"].replace("", np.nan)
    for col in ["product_id", "product_title", "product_type", "product_tags"]:
        col_mapping = known_line_items.dropna(subset=[col]).drop_duplicates("sku").set_index("sku")[col]
        df_line_items[col] = (
            df_line_items[col]
            .fillna(df_line_items["sku"].map(col_mapping))
            .infer_objects(copy=False)
        )
    df_line_items.drop(
        index=df_line_items[
            df_line_items["product_id"].isna() & (df_line_items["discounted_unit_price"] < 0.0)
        ].index, inplace=True
    )
    df_line_items.dropna(subset=["sku", "product_id"], inplace=True)

    # Customers — drop customers with no email and no orders
    customers_no_email    = df_customers[df_customers["email"].isna()]["customer_id"]
    customers_with_orders = df_orders[df_orders["customer_id"].isin(customers_no_email)]["customer_id"]
    df_customers["phone"].fillna("no_phone", inplace=True)
    df_customers["sms_marketing_state"].fillna("NOT_SUBSCRIBED", inplace=True)
    df_customers["email"].fillna("NO_EMAIL", inplace=True)
    df_customers["email_marketing_state"].fillna("NOT_SUBSCRIBED", inplace=True)
    df_customers.drop(
        index=df_customers[
            df_customers["customer_id"].isin(customers_no_email) &
            ~df_customers["customer_id"].isin(customers_with_orders)
        ].index, inplace=True
    )

    # Strip Shopify GID prefixes — "gid://shopify/Customer/12345" → "12345"
    for df_target, id_col in [
        (df_orders,     "customer_id"),
        (df_orders,     "order_id"),
        (df_line_items, "order_id"),
        (df_line_items, "line_item_id"),
        (df_line_items, "product_id"),
        (df_customers,  "customer_id"),
    ]:
        df_target[id_col] = df_target[id_col].str.split("/").str[-1]
    return df_customers, df_line_items, df_orders


@app.cell
def _(EPOCH, TODAY, pd):
    def build_rfm_features(df_orders, df_customers, df_line_items):
        """One row per customer — RFM signals computed from active (non-cancelled) Shopify orders."""
        active_orders = df_orders[df_orders["order_cancelled_at"] == EPOCH].copy()

        def aggregate_customer_orders(group):
            group           = group.sort_values("order_created_at")
            total_price     = group["total_price"].sum()
            total_refunded  = group["total_refunded"].fillna(0).sum()
            total_discounts = group["total_discounts"].fillna(0).sum()
            frequency       = len(group)
            monetary        = max(0.0, total_price - total_refunded)
            return pd.Series({
                "recency_days"        : (TODAY - group["order_created_at"].max()).days,
                "frequency"           : frequency,
                "monetary"            : round(monetary, 2),
                "avg_order_value"     : round(monetary / frequency, 2) if frequency else 0.0,
                "discount_rate"       : round(total_discounts / total_price, 4) if total_price else 0.0,
                "has_returned"        : (group["return_status"] != "NO_RETURN").any(),
                "first_order_date"    : group["order_created_at"].min(),
                "last_order_date"     : group["order_created_at"].max(),
                "acquisition_channel" : group["source_name"].iloc[0],
            })

        df_rfm = active_orders.groupby("customer_id").apply(
            aggregate_customer_orders, include_groups=False
        ).reset_index()

        # Days between first and second purchase (NaN for one-time buyers)
        # cumcount gives a reliable rank without the nth() index-type issue in newer pandas
        orders_sorted = active_orders.sort_values(["customer_id", "order_created_at"]).copy()
        orders_sorted["order_rank"] = orders_sorted.groupby("customer_id").cumcount()
        first_order_dates  = orders_sorted[orders_sorted["order_rank"] == 0].set_index("customer_id")["order_created_at"]
        second_order_dates = orders_sorted[orders_sorted["order_rank"] == 1].set_index("customer_id")["order_created_at"]
        days_to_second = (second_order_dates - first_order_dates).dt.days.rename("days_to_second_purchase")
        df_rfm = df_rfm.join(days_to_second, on="customer_id")

        # Product type from the customer's earliest active order
        line_items_with_date = df_line_items.merge(
            active_orders[["order_id", "customer_id", "order_created_at"]],
            on="order_id",
            how="inner",
        )
        first_product_type = (
            line_items_with_date.sort_values("order_created_at")
            .groupby("customer_id")["product_type"]
            .first()
            .rename("first_product_type")
        )
        df_rfm = df_rfm.join(first_product_type, on="customer_id")

        # Customer-level fields
        customer_fields = df_customers[
            ["customer_id", "email_marketing_state",
             "country_code", "email", "number_of_orders", "total_spent"]
        ].copy()
        df_rfm = df_rfm.merge(customer_fields, on="customer_id", how="left")
        # Use first_order_date instead of Shopify created_at — account creation lags
        # actual first purchase for guest checkouts and migrated data
        df_rfm["customer_age_days"] = (TODAY - df_rfm["first_order_date"]).dt.days

        feature_cols = [
            "customer_id", "recency_days", "frequency", "monetary",
            "avg_order_value", "discount_rate", "has_returned",
            "days_to_second_purchase", "first_product_type", "acquisition_channel",
            "customer_age_days", "email_marketing_state", "country_code",
            "email", "first_order_date",
        ]
        cross_check_cols = ["number_of_orders", "total_spent"]
        return df_rfm[feature_cols + cross_check_cols]

    return (build_rfm_features,)


@app.cell
def _(EPOCH):
    def print_validation_report(df_rfm, df_orders, df_customers):
        """6-section QA report: shape, cross-table consistency, business logic, ID integrity, completeness, distributions."""
        separator = "=" * 60
        print(f"\n{separator}")
        print("  RFM Feature Table — Validation Report")
        print(f"{separator}\n")

        # [1] Shape & uniqueness
        n_rows   = len(df_rfm)
        n_unique = df_rfm["customer_id"].nunique()
        n_dupes  = n_rows - n_unique
        print("[1] Shape & uniqueness")
        print(f"    Rows        : {n_rows:,}")
        print(f"    Unique IDs  : {n_unique:,}")
        print(f"    Duplicates  : {n_dupes}  {'✓' if n_dupes == 0 else '✗ PROBLEM'}\n")

        # [2] Cross-table consistency — Shopify native values vs computed
        print("[2] Cross-table consistency  (Shopify native vs computed)")
        comparison = df_rfm[["customer_id", "frequency", "monetary", "number_of_orders", "total_spent"]].copy()
        comparison["freq_diff"]  = (comparison["frequency"] - comparison["number_of_orders"]).abs()
        comparison["money_diff"] = (comparison["monetary"]  - comparison["total_spent"]).abs()

        freq_exact    = (comparison["freq_diff"] == 0).mean() * 100
        freq_off_by_1 = (comparison["freq_diff"] == 1).mean() * 100
        freq_large    = (comparison["freq_diff"] >  1).mean() * 100
        mean_money_diff = comparison["money_diff"].mean()
        max_money_diff  = comparison["money_diff"].max()

        print(f"    frequency vs number_of_orders:")
        print(f"      exact match : {freq_exact:.1f}%")
        print(f"      off by 1    : {freq_off_by_1:.1f}%  (expected — cancelled orders excluded)")
        print(f"      diff > 1    : {freq_large:.1f}%  {'✓' if freq_large < 5 else '✗ INVESTIGATE'}")
        print(f"    monetary vs total_spent:")
        print(f"      mean abs diff : €{mean_money_diff:.2f}")
        print(f"      max  abs diff : €{max_money_diff:.2f}  {'✓' if max_money_diff < 50 else '⚠ check outliers'}\n")

        # [3] Business logic
        print("[3] Business logic checks")
        checks = {
            "recency_days >= 0"           : (df_rfm["recency_days"] >= 0).all(),
            "recency_days <= customer_age": (df_rfm["recency_days"] <= df_rfm["customer_age_days"]).all(),
            "monetary >= 0"               : (df_rfm["monetary"] >= 0).all(),
            "avg_order_value ≈ money/freq": (
                (df_rfm["avg_order_value"] - df_rfm["monetary"] / df_rfm["frequency"]).abs() < 0.02
            ).all(),
            "freq=1 → days_to_2nd is NaN" : df_rfm.loc[df_rfm["frequency"] == 1, "days_to_second_purchase"].isna().all(),
        }
        for check_label, check_passed in checks.items():
            print(f"    {check_label:<38}: {'✓' if check_passed else '✗ PROBLEM'}")
        print()

        # [4] Customer ID integrity — validates the GID split fix
        print("[4] Customer ID integrity")
        ids_are_numeric = df_rfm["customer_id"].str.isnumeric().all()
        print(f"    All customer_ids numeric : {'✓' if ids_are_numeric else '✗ PROBLEM — IDs mangled'}")

        active_orders      = df_orders[df_orders["order_cancelled_at"] == EPOCH]
        order_customer_ids = set(active_orders["customer_id"].dropna().unique())
        rfm_customer_ids   = set(df_rfm["customer_id"].unique())
        unmatched_ids      = order_customer_ids - rfm_customer_ids
        match_pct          = (1 - len(unmatched_ids) / max(len(order_customer_ids), 1)) * 100
        print(f"    Orders matched to table  : {match_pct:.1f}%  ({len(unmatched_ids)} unmatched)\n")

        # [5] Completeness
        print("[5] Completeness  (% non-null)")
        for col in ["first_product_type", "acquisition_channel", "country_code", "email_marketing_state"]:
            pct = df_rfm[col].notna().mean() * 100
            print(f"    {col:<30}: {pct:.1f}%")
        repeat_buyers = df_rfm[df_rfm["frequency"] > 1]
        if len(repeat_buyers):
            pct_2nd = repeat_buyers["days_to_second_purchase"].notna().mean() * 100
            print(f"    days_to_second_purchase        : {pct_2nd:.1f}%  (of {len(repeat_buyers):,} repeat buyers)")
        print()

        # [6] Distributions
        print("[6] Distributions")
        one_time_buyer_pct = (df_rfm["frequency"] == 1).mean() * 100
        print(f"    frequency  : mean={df_rfm['frequency'].mean():.2f}  "
              f"median={df_rfm['frequency'].median():.0f}  "
              f"max={df_rfm['frequency'].max():.0f}  "
              f"| one-time buyers: {one_time_buyer_pct:.1f}%")
        print(f"    monetary   : mean=€{df_rfm['monetary'].mean():.2f}  "
              f"median=€{df_rfm['monetary'].median():.2f}  "
              f"max=€{df_rfm['monetary'].max():.2f}")
        print(f"    recency    : mean={df_rfm['recency_days'].mean():.0f}d  "
              f"median={df_rfm['recency_days'].median():.0f}d  "
              f"max={df_rfm['recency_days'].max():.0f}d")
        print(f"\n{separator}\n")

    return (print_validation_report,)


@app.cell
def _(build_rfm_features, df_customers, df_line_items, df_orders):
    print("=== Building RFM feature table ===")
    df_rfm = build_rfm_features(df_orders, df_customers, df_line_items)
    print(f"  {len(df_rfm):,} customers  ×  {len(df_rfm.columns)} features")
    return (df_rfm,)


@app.cell
def _(df_line_items):
    df_line_items.info()
    return


@app.cell
def _(df_customers, df_orders, df_rfm, print_validation_report):
    print_validation_report(df_rfm, df_orders, df_customers)
    return


@app.cell
def _(df_rfm):
    df_rfm
    return


@app.cell
def _(df_rfm):
    df_rfm["recency_days"]
    return


@app.cell
def _(df_rfm):
    from pathlib import Path as _Path
    _CACHE_DIR = _Path(__file__).resolve().parents[2] / "data" / "temp_data"
    _out = _CACHE_DIR / "rfm_features.parquet"
    df_rfm.to_parquet(_out, index=False)
    print(f"Saved df_rfm → {_out.name}  ({len(df_rfm):,} rows × {len(df_rfm.columns)} cols)")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
