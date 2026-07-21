"""Tests for GA4 user_pseudo_id → customer_id identity bridge."""
import pandas as pd

from research.ga4_identity import (
    attach_customer_to_sessions,
    build_ga4_identity_bridge,
    build_order_lookups,
    build_pseudo_bridge_from_klaviyo_utm,
    build_pseudo_bridge_from_page_location,
    combine_pseudo_bridges,
    map_coupling_transactions,
)


def test_purchase_bridge_includes_non_purchase_sessions():
    """Browse session + purchase session on same pseudo_id → both attach."""
    coupling = pd.DataFrame({
        "user_pseudo_id": ["pseudo.A"],
        "session_id": [100],
        "transaction_id": ["ORDER1"],
    })
    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.A", "pseudo.A"],
        "session_id": [99, 100],
        "funnel_depth": [1, 4],
        "converted": [False, True],
        "reached_checkout": [False, True],
        "event_count": [5, 10],
    })
    orders = pd.DataFrame({
        "order_id": ["ORDER1"],
        "order_name": ["#1001"],
        "customer_id": ["CUST1"],
    })
    customers = pd.DataFrame({
        "customer_id": ["CUST1"],
        "email": ["buyer@example.com"],
    })

    bridge, diag = build_ga4_identity_bridge(coupling, funnel, orders, customers)
    attached = attach_customer_to_sessions(funnel, bridge)

    assert len(bridge) == 1
    assert bridge.iloc[0]["customer_id"] == "CUST1"
    assert len(attached) == 2
    assert set(attached["session_id"]) == {99, 100}
    assert diag["pseudo_ids_via_purchase"] == 1


def test_email_bridge_fills_when_no_purchase_on_pseudo():
    """Logged-in browser without purchase in window still links via email user_id."""
    coupling = pd.DataFrame(columns=["user_pseudo_id", "session_id", "transaction_id"])
    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.B"],
        "session_id": [1],
        "user_id": ["browser@example.com"],
        "funnel_depth": [2],
        "converted": [False],
        "reached_checkout": [False],
        "event_count": [3],
    })
    orders = pd.DataFrame(columns=["order_id", "order_name", "customer_id"])
    customers = pd.DataFrame({
        "customer_id": ["CUST2"],
        "email": ["browser@example.com"],
    })

    bridge, diag = build_ga4_identity_bridge(coupling, funnel, orders, customers)

    assert len(bridge) == 1
    assert bridge.iloc[0]["customer_id"] == "CUST2"
    assert diag["pseudo_ids_via_email_only"] == 1


def test_purchase_wins_over_email_conflict():
    purchase = pd.DataFrame({"user_pseudo_id": ["p1"], "customer_id": ["from_purchase"]})
    email = pd.DataFrame({"user_pseudo_id": ["p1"], "customer_id": ["from_email"]})
    combined = combine_pseudo_bridges(purchase, email)
    assert combined.iloc[0]["customer_id"] == "from_purchase"


def test_null_pseudo_id_rows_excluded_from_coupling_map():
    """Purchase rows without user_pseudo_id must not enter the bridge."""
    coupling = pd.DataFrame({
        "user_pseudo_id": [None, "pseudo.A"],
        "session_id": [pd.NA, 1],
        "transaction_id": ["ORDER1", "ORDER2"],
    })
    orders = pd.DataFrame({
        "order_id": ["ORDER1", "ORDER2"],
        "order_name": ["#1", "#2"],
        "customer_id": ["C1", "C2"],
    })
    id_map, _ = build_order_lookups(orders)
    mapped = map_coupling_transactions(coupling, id_map, _)
    assert len(mapped) == 1
    assert mapped.iloc[0]["user_pseudo_id"] == "pseudo.A"


def test_order_id_lookup_strips_gid():
    orders = pd.DataFrame({
        "order_id": ["gid://shopify/Order/99"],
        "order_name": ["#99"],
        "customer_id": ["gid://shopify/Customer/42"],
    })
    id_map, _ = build_order_lookups(orders)
    assert id_map["99"] == "42"


# ---------------------------------------------------------------------------
# Route 3 — build_pseudo_bridge_from_page_location
# ---------------------------------------------------------------------------

def test_page_location_orders_url_matches_order_id():
    """Standard /orders/<id> URL extracts order_id and resolves customer_id."""
    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.C"],
        "page_location": ["https://moodies.nl/orders/12345"],
        "event_name": ["page_view"],
    })
    orders = pd.DataFrame({
        "order_id": ["12345"],
        "order_name": ["#1001"],
        "customer_id": ["CUST3"],
    })
    id_map, name_map = build_order_lookups(orders)
    result = build_pseudo_bridge_from_page_location(funnel, id_map, name_map)

    assert len(result) == 1
    assert result.iloc[0]["user_pseudo_id"] == "pseudo.C"
    assert result.iloc[0]["customer_id"] == "CUST3"


def test_page_location_checkouts_url_matches():
    """/checkouts/cn/<id> URL also extracts the numeric ID correctly."""
    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.D"],
        "page_location": ["https://moodies.nl/checkouts/cn/99887766"],
        "event_name": ["page_view"],
    })
    orders = pd.DataFrame({
        "order_id": ["99887766"],
        "order_name": ["#2002"],
        "customer_id": ["CUST4"],
    })
    id_map, name_map = build_order_lookups(orders)
    result = build_pseudo_bridge_from_page_location(funnel, id_map, name_map)

    assert len(result) == 1
    assert result.iloc[0]["customer_id"] == "CUST4"


def test_page_location_no_match_returns_empty():
    """URL with no recognisable order pattern → empty DataFrame with correct columns."""
    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.E"],
        "page_location": ["https://moodies.nl/collections/all"],
        "event_name": ["page_view"],
    })
    orders = pd.DataFrame({
        "order_id": ["12345"],
        "order_name": ["#1001"],
        "customer_id": ["CUST3"],
    })
    id_map, name_map = build_order_lookups(orders)
    result = build_pseudo_bridge_from_page_location(funnel, id_map, name_map)

    assert result.empty
    assert list(result.columns) == ["user_pseudo_id", "customer_id"]


def test_page_location_empty_input_returns_empty():
    """Empty funnel DataFrame → empty result with correct columns."""
    funnel = pd.DataFrame(columns=["user_pseudo_id", "page_location", "event_name"])
    orders = pd.DataFrame(columns=["order_id", "order_name", "customer_id"])
    id_map, name_map = build_order_lookups(orders)
    result = build_pseudo_bridge_from_page_location(funnel, id_map, name_map)

    assert result.empty
    assert list(result.columns) == ["user_pseudo_id", "customer_id"]


def test_page_location_missing_column_returns_empty():
    """Funnel without page_location column → empty result, no KeyError."""
    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.F"],
        "event_name": ["session_start"],
    })
    id_map = pd.Series(dtype=str)
    name_map = pd.Series(dtype=str)
    result = build_pseudo_bridge_from_page_location(funnel, id_map, name_map)

    assert result.empty
    assert list(result.columns) == ["user_pseudo_id", "customer_id"]


# ---------------------------------------------------------------------------
# Route 4 — build_pseudo_bridge_from_klaviyo_utm
# ---------------------------------------------------------------------------

def _make_klaviyo_fixtures():
    """Shared fixtures for Route 4 tests."""
    base_ts = pd.Timestamp("2024-01-15 10:00:00", tz="UTC")
    session_ts_us = int(base_ts.timestamp() * 1e6)

    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.K"],
        "event_timestamp": [session_ts_us],
        "utm_source": ["klaviyo"],
    })
    # Klaviyo click 10 minutes before session start
    klaviyo = pd.DataFrame({
        "email": ["clicker@example.com"],
        "event_type": ["Clicked Email"],
        "timestamp": [base_ts - pd.Timedelta(minutes=10)],
    })
    customers = pd.DataFrame({
        "customer_id": ["CUST_K"],
        "email": ["clicker@example.com"],
    })
    return funnel, klaviyo, customers


def test_klaviyo_utm_matches_within_window():
    """Click 10 min before session (window=30) → customer_id linked."""
    funnel, klaviyo, customers = _make_klaviyo_fixtures()
    result = build_pseudo_bridge_from_klaviyo_utm(funnel, klaviyo, customers)

    assert len(result) == 1
    assert result.iloc[0]["user_pseudo_id"] == "pseudo.K"
    assert result.iloc[0]["customer_id"] == "CUST_K"


def test_klaviyo_utm_outside_window_no_match():
    """Click 60 min before session but window=30 → no match."""
    base_ts = pd.Timestamp("2024-01-15 10:00:00", tz="UTC")
    session_ts_us = int(base_ts.timestamp() * 1e6)

    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.L"],
        "event_timestamp": [session_ts_us],
        "utm_source": ["klaviyo"],
    })
    klaviyo = pd.DataFrame({
        "email": ["late@example.com"],
        "event_type": ["Clicked Email"],
        "timestamp": [base_ts - pd.Timedelta(minutes=60)],
    })
    customers = pd.DataFrame({
        "customer_id": ["CUST_L"],
        "email": ["late@example.com"],
    })
    result = build_pseudo_bridge_from_klaviyo_utm(funnel, klaviyo, customers, window_minutes=30)

    assert result.empty


def test_klaviyo_utm_require_unique_skips_ambiguous():
    """Two different customers clicked within window + require_unique=True → skipped."""
    base_ts = pd.Timestamp("2024-01-15 10:00:00", tz="UTC")
    session_ts_us = int(base_ts.timestamp() * 1e6)

    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.M"],
        "event_timestamp": [session_ts_us],
        "utm_source": ["klaviyo"],
    })
    klaviyo = pd.DataFrame({
        "email": ["a@example.com", "b@example.com"],
        "event_type": ["Clicked Email", "Clicked Email"],
        "timestamp": [
            base_ts - pd.Timedelta(minutes=5),
            base_ts - pd.Timedelta(minutes=10),
        ],
    })
    customers = pd.DataFrame({
        "customer_id": ["CUST_A", "CUST_B"],
        "email": ["a@example.com", "b@example.com"],
    })
    result = build_pseudo_bridge_from_klaviyo_utm(
        funnel, klaviyo, customers, require_unique=True
    )

    assert result.empty


def test_klaviyo_utm_require_unique_false_uses_mode():
    """Two customers in window + require_unique=False → mode customer_id used."""
    base_ts = pd.Timestamp("2024-01-15 10:00:00", tz="UTC")
    session_ts_us = int(base_ts.timestamp() * 1e6)

    funnel = pd.DataFrame({
        "user_pseudo_id": ["pseudo.N"],
        "event_timestamp": [session_ts_us],
        "utm_source": ["klaviyo"],
    })
    # CUST_A clicked twice, CUST_B once → mode is CUST_A
    klaviyo = pd.DataFrame({
        "email": ["a@example.com", "a@example.com", "b@example.com"],
        "event_type": ["Clicked Email", "Clicked Email", "Clicked Email"],
        "timestamp": [
            base_ts - pd.Timedelta(minutes=5),
            base_ts - pd.Timedelta(minutes=8),
            base_ts - pd.Timedelta(minutes=10),
        ],
    })
    customers = pd.DataFrame({
        "customer_id": ["CUST_A", "CUST_B"],
        "email": ["a@example.com", "b@example.com"],
    })
    result = build_pseudo_bridge_from_klaviyo_utm(
        funnel, klaviyo, customers, require_unique=False
    )

    assert len(result) == 1
    assert result.iloc[0]["customer_id"] == "CUST_A"


def test_klaviyo_utm_empty_klaviyo_returns_empty():
    """Empty df_klaviyo → empty result with correct columns."""
    funnel, _, customers = _make_klaviyo_fixtures()
    klaviyo_empty = pd.DataFrame(columns=["email", "event_type", "timestamp"])
    result = build_pseudo_bridge_from_klaviyo_utm(funnel, klaviyo_empty, customers)

    assert result.empty
    assert list(result.columns) == ["user_pseudo_id", "customer_id"]


def test_klaviyo_utm_no_utm_source_column_returns_empty():
    """Funnel without utm_source column → empty result, no KeyError."""
    funnel_no_utm = pd.DataFrame({
        "user_pseudo_id": ["pseudo.O"],
        "event_timestamp": [1700000000000000],
    })
    _, klaviyo, customers = _make_klaviyo_fixtures()
    result = build_pseudo_bridge_from_klaviyo_utm(funnel_no_utm, klaviyo, customers)

    assert result.empty
    assert list(result.columns) == ["user_pseudo_id", "customer_id"]


# ---------------------------------------------------------------------------
# combine_pseudo_bridges — variadic behaviour
# ---------------------------------------------------------------------------

def test_combine_bridges_variadic_priority_order():
    """Four bridges: earlier ones win on overlap; later ones fill gaps."""
    purchase = pd.DataFrame({"user_pseudo_id": ["p1"], "customer_id": ["from_purchase"]})
    page_loc = pd.DataFrame({"user_pseudo_id": ["p1", "p2"], "customer_id": ["WRONG", "from_page"]})
    email = pd.DataFrame({"user_pseudo_id": ["p2", "p3"], "customer_id": ["WRONG2", "from_email"]})
    klaviyo = pd.DataFrame({"user_pseudo_id": ["p3", "p4"], "customer_id": ["WRONG3", "from_klaviyo"]})

    combined = combine_pseudo_bridges(purchase, page_loc, email, klaviyo)

    by_pseudo = combined.set_index("user_pseudo_id")["customer_id"]
    assert by_pseudo["p1"] == "from_purchase"   # purchase beats page_loc
    assert by_pseudo["p2"] == "from_page"        # page_loc beats email
    assert by_pseudo["p3"] == "from_email"       # email beats klaviyo
    assert by_pseudo["p4"] == "from_klaviyo"     # klaviyo fills gap
    assert len(combined) == 4


def test_combine_bridges_all_empty_returns_empty():
    empty = pd.DataFrame(columns=["user_pseudo_id", "customer_id"])
    result = combine_pseudo_bridges(empty, empty, empty)

    assert result.empty
    assert list(result.columns) == ["user_pseudo_id", "customer_id"]


# ---------------------------------------------------------------------------
# build_ga4_identity_bridge — diagnostics include new routes
# ---------------------------------------------------------------------------

def test_identity_bridge_diag_includes_new_route_keys():
    """Diagnostics dict always contains page_location and klaviyo_utm keys."""
    coupling = pd.DataFrame(columns=["user_pseudo_id", "session_id", "transaction_id"])
    funnel = pd.DataFrame(columns=["user_pseudo_id", "page_location", "event_name"])
    orders = pd.DataFrame(columns=["order_id", "order_name", "customer_id"])
    customers = pd.DataFrame(columns=["customer_id", "email"])

    _, diag = build_ga4_identity_bridge(coupling, funnel, orders, customers)

    assert "pseudo_ids_via_page_location" in diag
    assert "pseudo_ids_via_klaviyo_utm" in diag
    assert diag["pseudo_ids_via_page_location"] == 0
    assert diag["pseudo_ids_via_klaviyo_utm"] == 0
