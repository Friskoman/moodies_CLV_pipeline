"""GA4 anonymous identity bridge: user_pseudo_id → Shopify customer_id.

The GA4 export uses ``user_pseudo_id`` (browser cookie), not Shopify IDs.
Previously only purchase *sessions* were bridged, so browse-then-buy visitors
lost all non-purchase sessions. This module:

1. Maps ``user_pseudo_id`` → ``customer_id`` from any purchase (order_id bridge).
2. Maps via order confirmation page URL embedded in ``page_location`` events.
3. Fills gaps via GA4 ``user_id`` (typically email) when the shopper was logged in.
4. Fills remaining gaps via Klaviyo email click timing (utm_source=klaviyo sessions).
5. Joins funnel + path events on ``user_pseudo_id`` only (all sessions for that browser).
"""
from __future__ import annotations

import pandas as pd


def strip_shopify_gid(series: pd.Series) -> pd.Series:
    """Strip ``gid://shopify/.../`` prefixes to numeric string IDs."""
    return series.astype(str).str.split("/").str[-1]


def build_order_lookups(df_orders: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Build order_id and order_name → customer_id lookups from orders.parquet."""
    orders = df_orders.copy()
    if orders["order_id"].astype(str).str.contains("/").any():
        orders["order_id"] = strip_shopify_gid(orders["order_id"])
        orders["customer_id"] = strip_shopify_gid(orders["customer_id"])

    order_id_to_cust = (
        orders.dropna(subset=["order_id", "customer_id"])
        .drop_duplicates("order_id")
        .set_index("order_id")["customer_id"]
    )
    order_name_to_cust = (
        orders.dropna(subset=["order_name", "customer_id"])
        .assign(order_name=lambda d: d["order_name"].astype(str).str.lstrip("#"))
        .drop_duplicates("order_name")
        .set_index("order_name")["customer_id"]
    )
    return order_id_to_cust, order_name_to_cust


def map_coupling_transactions(
    df_coupling: pd.DataFrame,
    order_id_to_cust: pd.Series,
    order_name_to_cust: pd.Series,
) -> pd.DataFrame:
    """Attach customer_id to purchase coupling rows via transaction_id."""
    out = df_coupling.copy()
    via_id = out["transaction_id"].astype(str).map(order_id_to_cust)
    via_name = out["transaction_id"].astype(str).str.lstrip("#").map(order_name_to_cust)
    out["customer_id"] = via_id.fillna(via_name)
    # Purchases without user_pseudo_id cannot be rolled up; including them in a
    # session-level merge falsely matches all NULL pseudo rows together (~200+ customers).
    out = out[out["user_pseudo_id"].notna()]
    return out


def _mode_customer_id(series: pd.Series) -> str:
    """Most frequent customer_id for a pseudo_id; ties → first mode value."""
    modes = series.mode()
    return str(modes.iloc[0]) if len(modes) else str(series.iloc[0])


def build_pseudo_bridge_from_purchases(df_coupling: pd.DataFrame) -> pd.DataFrame:
    """One row per user_pseudo_id that ever purchased (matched to Shopify)."""
    linked = df_coupling.dropna(subset=["customer_id", "user_pseudo_id"])
    if linked.empty:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])
    bridge = (
        linked.groupby("user_pseudo_id", as_index=False)["customer_id"]
        .agg(_mode_customer_id)
    )
    return bridge


def build_pseudo_bridge_from_page_location(
    df_funnel: pd.DataFrame,
    order_id_to_cust: pd.Series,
    order_name_to_cust: pd.Series,
) -> pd.DataFrame:
    """Map user_pseudo_id → customer_id via order ID embedded in page_location URLs.

    Handles Shopify confirmation URL patterns:
      /orders/<id>, /thank_you/orders/<id>, /checkouts/cn/<id>,
      and gid://shopify/Order/<id>.
    The extracted numeric ID is matched against both order_id and order_name lookups.
    """
    if "page_location" not in df_funnel.columns:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    out = df_funnel[df_funnel["user_pseudo_id"].notna()].copy()
    if out.empty:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    extracted = out["page_location"].astype(str).str.extract(
        r"(?:/orders/|/checkouts/(?:cn/)?|gid://shopify/Order/)(\d+)"
    )[0]

    via_id = extracted.map(order_id_to_cust)
    via_name = extracted.map(order_name_to_cust)
    out = out.copy()
    out["customer_id"] = via_id.combine_first(via_name)

    linked = out.dropna(subset=["customer_id"])
    if linked.empty:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    return (
        linked.groupby("user_pseudo_id", as_index=False)["customer_id"]
        .agg(_mode_customer_id)
    )


def build_pseudo_bridge_from_email(
    df_funnel: pd.DataFrame,
    df_customers: pd.DataFrame,
) -> pd.DataFrame:
    """Map user_pseudo_id → customer_id when GA4 user_id matches Shopify email."""
    if "user_id" not in df_funnel.columns or df_funnel["user_id"].notna().sum() == 0:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    cust = df_customers.dropna(subset=["email", "customer_id"]).copy()
    if cust["customer_id"].astype(str).str.contains("/").any():
        cust["customer_id"] = strip_shopify_gid(cust["customer_id"])
    cust["email_key"] = cust["email"].astype(str).str.lower().str.strip()
    cust = cust.drop_duplicates("email_key")

    funnel = df_funnel[
        df_funnel["user_id"].notna() & (df_funnel["user_id"].astype(str).str.len() > 0)
    ].copy()
    funnel["email_key"] = funnel["user_id"].astype(str).str.lower().str.strip()
    merged = funnel.merge(cust[["email_key", "customer_id"]], on="email_key", how="inner")
    if merged.empty:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    return (
        merged.groupby("user_pseudo_id", as_index=False)["customer_id"]
        .agg(_mode_customer_id)
    )


def build_pseudo_bridge_from_klaviyo_utm(
    df_funnel: pd.DataFrame,
    df_klaviyo: pd.DataFrame,
    df_customers: pd.DataFrame,
    window_minutes: int = 30,
    require_unique: bool = True,
) -> pd.DataFrame:
    """Map user_pseudo_id → customer_id when a GA4 session arrived via Klaviyo email click.

    Matches each utm_source=klaviyo session's start time against Klaviyo click
    events within ``window_minutes`` before the session start.  When
    ``require_unique`` is True (default) sessions with multiple distinct
    candidate customer_ids within the window are skipped.

    Args:
        df_funnel:       GA4 events; needs columns user_pseudo_id, event_timestamp
                         (microseconds since epoch), utm_source.
        df_klaviyo:      Klaviyo events; needs columns email, event_type, timestamp.
        df_customers:    Shopify customers; needs columns email, customer_id.
        window_minutes:  How many minutes before session start to search for clicks.
        require_unique:  Skip sessions with multiple matching customer_ids.
    """
    if df_klaviyo is None or df_klaviyo.empty:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])
    if "utm_source" not in df_funnel.columns:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    utm_sessions = df_funnel[
        df_funnel["utm_source"].astype(str).str.lower() == "klaviyo"
    ].copy()
    utm_sessions = utm_sessions[utm_sessions["user_pseudo_id"].notna()]
    if utm_sessions.empty or "event_timestamp" not in utm_sessions.columns:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    # earliest GA4 event in each session; event_timestamp is microseconds since epoch
    session_start = pd.to_datetime(
        utm_sessions.groupby("user_pseudo_id")["event_timestamp"].min(),
        unit="us",
        utc=True,
    )

    # build Klaviyo click list enriched with customer_id
    clicks = df_klaviyo[
        df_klaviyo["event_type"].astype(str).str.contains("click", case=False, na=False)
    ].copy()
    if clicks.empty:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    cust = df_customers.dropna(subset=["email", "customer_id"]).copy()
    if cust["customer_id"].astype(str).str.contains("/").any():
        cust["customer_id"] = strip_shopify_gid(cust["customer_id"])
    cust["email_key"] = cust["email"].astype(str).str.lower().str.strip()
    cust = cust.drop_duplicates("email_key")

    clicks["email_key"] = clicks["email"].astype(str).str.lower().str.strip()
    clicks = clicks.merge(cust[["email_key", "customer_id"]], on="email_key", how="inner")
    if clicks.empty:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])

    clicks["timestamp"] = pd.to_datetime(clicks["timestamp"], utc=True)

    td = pd.Timedelta(minutes=window_minutes)
    records = []
    for pseudo_id, session_ts in session_start.items():
        in_window = clicks[
            (clicks["timestamp"] >= session_ts - td)
            & (clicks["timestamp"] <= session_ts)
        ]
        if in_window.empty:
            continue
        unique_customers = in_window["customer_id"].unique()
        if require_unique and len(unique_customers) > 1:
            continue
        records.append({
            "user_pseudo_id": pseudo_id,
            "customer_id": _mode_customer_id(in_window["customer_id"]),
        })

    if not records:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])
    return pd.DataFrame(records)


def combine_pseudo_bridges(*bridges: pd.DataFrame) -> pd.DataFrame:
    """Merge any number of bridges; earlier bridges win when pseudo_ids overlap.

    Pass bridges in descending priority order:
      purchase, page_location, email, klaviyo_utm.
    Each subsequent bridge only fills gaps left by higher-priority ones.
    """
    non_empty = [b.drop_duplicates("user_pseudo_id") for b in bridges if not b.empty]
    if not non_empty:
        return pd.DataFrame(columns=["user_pseudo_id", "customer_id"])
    combined = non_empty[0].set_index("user_pseudo_id")["customer_id"]
    for bridge in non_empty[1:]:
        combined = combined.combine_first(
            bridge.set_index("user_pseudo_id")["customer_id"]
        )
    return combined.reset_index()


def attach_customer_to_sessions(
    df_events: pd.DataFrame,
    pseudo_bridge: pd.DataFrame,
) -> pd.DataFrame:
    """Join all GA4 sessions for bridged user_pseudo_ids (not only purchase sessions)."""
    if pseudo_bridge.empty:
        return df_events.iloc[0:0].copy()
    return df_events.merge(
        pseudo_bridge.drop_duplicates("user_pseudo_id"),
        on="user_pseudo_id",
        how="inner",
    )


def build_ga4_identity_bridge(
    df_coupling: pd.DataFrame,
    df_funnel: pd.DataFrame,
    df_orders: pd.DataFrame,
    df_customers: pd.DataFrame,
    df_klaviyo: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Full bridge pipeline. Returns (pseudo_bridge, diagnostics dict).

    Routes run in priority order; each fills only gaps left by earlier ones:
      1. Purchase transaction_id → order_id lookup
      2. Page-location URL → embedded order_id
      3. GA4 user_id (email) → Shopify customer email
      4. Klaviyo UTM click timing (only when df_klaviyo is provided)
    """
    order_id_to_cust, order_name_to_cust = build_order_lookups(df_orders)
    coupling_mapped = map_coupling_transactions(
        df_coupling, order_id_to_cust, order_name_to_cust
    )

    purchase_rows = coupling_mapped.dropna(subset=["customer_id"])
    purchase_bridge = build_pseudo_bridge_from_purchases(purchase_rows)

    page_location_bridge = build_pseudo_bridge_from_page_location(
        df_funnel, order_id_to_cust, order_name_to_cust
    )
    email_bridge = build_pseudo_bridge_from_email(df_funnel, df_customers)

    klaviyo_bridge: pd.DataFrame = pd.DataFrame(columns=["user_pseudo_id", "customer_id"])
    if df_klaviyo is not None:
        klaviyo_bridge = build_pseudo_bridge_from_klaviyo_utm(
            df_funnel, df_klaviyo, df_customers
        )

    pseudo_bridge = combine_pseudo_bridges(
        purchase_bridge, page_location_bridge, email_bridge, klaviyo_bridge
    )

    # net new pseudo_ids contributed by each route (not already covered by higher priority)
    via_purchase = set(purchase_bridge["user_pseudo_id"])
    via_purchase_or_loc = via_purchase | set(page_location_bridge["user_pseudo_id"])
    via_purchase_loc_email = via_purchase_or_loc | set(email_bridge["user_pseudo_id"])

    diag = {
        "coupling_rows": len(df_coupling),
        "coupling_matched_rows": len(purchase_rows),
        "coupling_unmatched": int(coupling_mapped["customer_id"].isna().sum()),
        "pseudo_ids_via_purchase": len(purchase_bridge),
        "pseudo_ids_via_page_location": len(
            set(page_location_bridge["user_pseudo_id"]) - via_purchase
        ),
        "pseudo_ids_via_email_only": len(
            set(email_bridge["user_pseudo_id"]) - via_purchase_or_loc
        ),
        "pseudo_ids_via_klaviyo_utm": len(
            set(klaviyo_bridge["user_pseudo_id"]) - via_purchase_loc_email
        ),
        "pseudo_ids_total": len(pseudo_bridge),
        "funnel_sessions": len(df_funnel),
    }
    return pseudo_bridge, diag


def print_bridge_diagnostics(diag: dict, df_funnel_attached: pd.DataFrame) -> None:
    """Log bridge stats after session attach."""
    print("=== GA4 identity bridge (user_pseudo_id → customer_id) ===")
    print(f"  Purchase coupling rows matched  : {diag['coupling_matched_rows']:,} / "
          f"{diag['coupling_rows']:,}")
    print(f"  Unmatched purchase events       : {diag['coupling_unmatched']:,}")
    print(f"  Distinct pseudo_ids (purchase)  : {diag['pseudo_ids_via_purchase']:,}")
    print(f"  Distinct pseudo_ids (page URL)  : {diag['pseudo_ids_via_page_location']:,}")
    print(f"  Distinct pseudo_ids (email only): {diag['pseudo_ids_via_email_only']:,}")
    print(f"  Distinct pseudo_ids (klaviyo)   : {diag['pseudo_ids_via_klaviyo_utm']:,}")
    print(f"  Distinct pseudo_ids (combined)  : {diag['pseudo_ids_total']:,}")
    print(f"  Funnel sessions (all GA4)       : {diag['funnel_sessions']:,}")
    print(f"  Funnel sessions attributed      : {len(df_funnel_attached):,} "
          f"({len(df_funnel_attached) / max(diag['funnel_sessions'], 1):.1%})")
