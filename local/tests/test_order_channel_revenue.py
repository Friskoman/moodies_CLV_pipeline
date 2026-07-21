"""Tests for dashboard.order_channel_revenue._join_and_map_channel."""
import pandas as pd
import pytest


def _write_orders(tmp_path):
    pd.DataFrame({
        "order_id": [
            "gid://shopify/Order/1001",
            "gid://shopify/Order/1002",
            "gid://shopify/Order/1003",
        ],
        "order_name": ["#1001", "#1002", "#1003"],
        "customer_id": [
            "gid://shopify/Customer/501",
            "gid://shopify/Customer/502",
            "gid://shopify/Customer/503",
        ],
        "order_created_at": pd.to_datetime(
            ["2026-05-01", "2026-05-15", "2026-06-01"], utc=True
        ),
        "total_price": [50.0, 80.0, 30.0],
        "total_refunded": [0.0, 10.0, 0.0],
        "order_cancelled_at": pd.Series(
            [pd.NaT, pd.NaT, pd.NaT], dtype="datetime64[ns, UTC]"
        ),
    }).to_parquet(tmp_path / "orders.parquet", index=False)


def _ga4_rows():
    return pd.DataFrame({
        "txn_id": ["1001", "1002"],
        "source": ["google", "facebook"],
        "medium": ["cpc", "paid"],
    })


def test_google_order_gets_google_ads_channel(tmp_path):
    from dashboard.order_channel_revenue import _join_and_map_channel
    _write_orders(tmp_path)
    result = _join_and_map_channel(_ga4_rows(), tmp_path)
    row = result[result["order_id"] == "1001"].iloc[0]
    assert row["channel"] == "Google Ads"
    assert row["revenue"] == pytest.approx(50.0)


def test_facebook_order_gets_meta_ads_channel(tmp_path):
    from dashboard.order_channel_revenue import _join_and_map_channel
    _write_orders(tmp_path)
    result = _join_and_map_channel(_ga4_rows(), tmp_path)
    row = result[result["order_id"] == "1002"].iloc[0]
    assert row["channel"] == "Meta Ads"


def test_revenue_is_net_of_refund(tmp_path):
    from dashboard.order_channel_revenue import _join_and_map_channel
    _write_orders(tmp_path)
    result = _join_and_map_channel(_ga4_rows(), tmp_path)
    row = result[result["order_id"] == "1002"].iloc[0]
    assert row["revenue"] == pytest.approx(70.0)  # 80 - 10


def test_unmatched_order_gets_niet_getrackt(tmp_path):
    from dashboard.order_channel_revenue import UNTRACKED_CHANNEL, _join_and_map_channel
    _write_orders(tmp_path)
    result = _join_and_map_channel(_ga4_rows(), tmp_path)
    row = result[result["order_id"] == "1003"].iloc[0]
    assert row["channel"] == UNTRACKED_CHANNEL
    assert row["ga4_matched"] == False  # noqa: E712


def test_matched_direct_stays_direct_onbekend(tmp_path):
    from dashboard.order_channel_revenue import UNTRACKED_CHANNEL, _join_and_map_channel
    _write_orders(tmp_path)
    ga4 = pd.DataFrame({
        "txn_id": ["1003"],
        "source": ["(direct)"],
        "medium": ["(none)"],
    })
    result = _join_and_map_channel(ga4, tmp_path)
    row = result[result["order_id"] == "1003"].iloc[0]
    assert row["channel"] == "Direct / Onbekend"
    assert row["ga4_matched"] == True  # noqa: E712
    assert row["channel"] != UNTRACKED_CHANNEL


def test_order_name_hash_prefix_fallback(tmp_path):
    """GA4 txn_id '#1003' with # prefix matches order_name '#1003' after stripping."""
    from dashboard.order_channel_revenue import _join_and_map_channel
    _write_orders(tmp_path)
    ga4 = pd.DataFrame({
        "txn_id": ["#1003"],
        "source": ["google"],
        "medium": ["cpc"],
    })
    result = _join_and_map_channel(ga4, tmp_path)
    row = result[result["order_id"] == "1003"].iloc[0]
    assert row["channel"] == "Google Ads"


def test_cancelled_orders_excluded(tmp_path):
    from dashboard.order_channel_revenue import _join_and_map_channel
    _write_orders(tmp_path)
    base = pd.read_parquet(tmp_path / "orders.parquet")
    cancelled = pd.DataFrame({
        "order_id": ["gid://shopify/Order/9999"],
        "order_name": ["#9999"],
        "customer_id": ["gid://shopify/Customer/999"],
        "order_created_at": pd.to_datetime(["2026-01-01"], utc=True),
        "total_price": [100.0],
        "total_refunded": [0.0],
        "order_cancelled_at": pd.to_datetime(["2026-01-15"], utc=True),
    })
    pd.concat([base, cancelled], ignore_index=True).to_parquet(
        tmp_path / "orders.parquet", index=False
    )
    ga4 = pd.DataFrame({"txn_id": ["9999"], "source": ["google"], "medium": ["cpc"]})
    result = _join_and_map_channel(ga4, tmp_path)
    assert "9999" not in result["order_id"].values


def test_output_columns(tmp_path):
    from dashboard.order_channel_revenue import _join_and_map_channel
    _write_orders(tmp_path)
    result = _join_and_map_channel(_ga4_rows(), tmp_path)
    assert set(result.columns) == {
        "order_id", "customer_id", "channel",
        "order_created_at", "revenue", "source", "medium", "ga4_matched",
    }


def test_nan_total_refunded_treated_as_zero(tmp_path):
    from dashboard.order_channel_revenue import _join_and_map_channel
    pd.DataFrame({
        "order_id": ["gid://shopify/Order/2001"],
        "order_name": ["#2001"],
        "customer_id": ["gid://shopify/Customer/601"],
        "order_created_at": pd.to_datetime(["2026-06-01"], utc=True),
        "total_price": [60.0],
        "total_refunded": pd.Series([float("nan")]),
        "order_cancelled_at": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]"),
    }).to_parquet(tmp_path / "orders.parquet", index=False)
    ga4 = pd.DataFrame({"txn_id": ["2001"], "source": ["google"], "medium": ["cpc"]})
    result = _join_and_map_channel(ga4, tmp_path)
    assert result.iloc[0]["revenue"] == pytest.approx(60.0)


def test_duplicate_ga4_txn_ids_first_occurrence_wins(tmp_path):
    from dashboard.order_channel_revenue import _join_and_map_channel
    _write_orders(tmp_path)  # use the existing helper — order 1001 is in there
    ga4 = pd.DataFrame({
        "txn_id": ["1001", "1001"],         # duplicate: google first, then facebook
        "source": ["google", "facebook"],
        "medium": ["cpc", "paid"],
    })
    result = _join_and_map_channel(ga4, tmp_path)
    row = result[result["order_id"] == "1001"].iloc[0]
    assert row["channel"] == "Google Ads"   # first occurrence wins


# ── Tests for order_channel_summary() ──────────────────────────────────────

def _write_order_channel_revenue(tmp_path):
    """Write a minimal order_channel_revenue.parquet for summary tests."""
    pd.DataFrame({
        "order_id": ["1001", "1002", "1003", "1004"],
        "customer_id": ["501", "502", "503", "504"],
        "channel": ["Google Ads", "Meta Ads", "Google Ads", "Niet getrackt"],
        "order_created_at": pd.to_datetime(
            ["2026-05-01", "2026-05-15", "2026-06-01", "2026-06-10"], utc=True
        ),
        "revenue": [50.0, 70.0, 30.0, 20.0],
        "source": ["google", "facebook", "google", None],
        "medium": ["cpc", "paid", "cpc", None],
        "ga4_matched": [True, True, True, False],
    }).to_parquet(tmp_path / "order_channel_revenue.parquet", index=False)


def _write_tw_report(tmp_path):
    """Write a minimal channel_completeness_report.parquet for summary tests."""
    pd.DataFrame({
        "metric": ["revenue", "revenue"],
        "channel": ["Google Ads", "Meta Ads"],
        "ga4_value": [17000.0, 1400.0],
        "tw_value": [24000.0, 18000.0],
        "coverage_pct": [70.8, 7.8],
        "run_at": pd.to_datetime(
            ["2026-06-01", "2026-06-01"], utc=True
        ),
    }).to_parquet(tmp_path / "channel_completeness_report.parquet", index=False)


def test_summary_lifetime_revenue(tmp_path):
    from dashboard.order_channel_revenue import order_channel_summary
    _write_order_channel_revenue(tmp_path)
    result = order_channel_summary(tmp_path)
    google = result[result["channel"] == "Google Ads"].iloc[0]
    assert google["lifetime_revenue"] == pytest.approx(80.0)  # 50 + 30


def test_summary_current_month_revenue(tmp_path):
    from dashboard.order_channel_revenue import order_channel_summary
    _write_order_channel_revenue(tmp_path)
    result = order_channel_summary(tmp_path)
    # Latest month is June 2026; only order 1003 (Google, €30) and 1004 (Niet getrackt, €20)
    google = result[result["channel"] == "Google Ads"].iloc[0]
    assert google["current_month_revenue"] == pytest.approx(30.0)
    untracked = result[result["channel"] == "Niet getrackt"].iloc[0]
    assert untracked["current_month_revenue"] == pytest.approx(20.0)


def test_summary_tw_revenue_joined(tmp_path):
    from dashboard.order_channel_revenue import order_channel_summary
    _write_order_channel_revenue(tmp_path)
    _write_tw_report(tmp_path)
    result = order_channel_summary(tmp_path)
    meta = result[result["channel"] == "Meta Ads"].iloc[0]
    assert meta["tw_revenue"] == pytest.approx(18000.0)
    assert meta["tw_coverage_pct"] == pytest.approx(7.8)


def test_summary_tw_nan_when_no_report(tmp_path):
    from dashboard.order_channel_revenue import order_channel_summary
    _write_order_channel_revenue(tmp_path)
    # No channel_completeness_report.parquet
    result = order_channel_summary(tmp_path)
    assert result["tw_revenue"].isna().all()


def test_summary_empty_when_no_parquet(tmp_path):
    from dashboard.order_channel_revenue import order_channel_summary
    # No order_channel_revenue.parquet at all
    result = order_channel_summary(tmp_path)
    assert result.empty
