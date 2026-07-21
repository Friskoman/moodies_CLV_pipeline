"""channel_revenue_compare.py — compare old vs new channel revenue approaches.

Prints a side-by-side table:
  channel | old_lifetime (cohort) | new_lifetime (order-level) | tw_revenue | ga4_vs_tw_pct

Usage:
    python -m dashboard.channel_revenue_compare
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    _root = Path(__file__).resolve().parents[1]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

import pandas as pd

from shared.paths import CACHE_DIR


def _load_old_cohort_totals() -> pd.Series:
    """Load current dash_channel_segment_monthly to get old channel_total_clv."""
    p = CACHE_DIR / "dash_channel_segment_monthly.parquet"
    if not p.exists():
        return pd.Series(dtype=float)
    df = pd.read_parquet(p)
    if "channel_total_clv" not in df.columns:
        return pd.Series(dtype=float)
    return (
        df.drop_duplicates("channel").set_index("channel")["channel_total_clv"]
    )


def run_compare() -> None:
    from dashboard.order_channel_revenue import order_channel_summary

    ch_sum = order_channel_summary(CACHE_DIR)
    old_totals = _load_old_cohort_totals()

    if ch_sum.empty:
        print("ERROR: order_channel_revenue.parquet not found.")
        print("Run: python -m dashboard.build_all --no-bq")
        return

    ch_sum = ch_sum.set_index("channel")
    all_channels = ch_sum.index.union(old_totals.index)

    rows = []
    for ch in sorted(all_channels):
        old_rev = old_totals.get(ch, float("nan"))
        new_rev = ch_sum.loc[ch, "lifetime_revenue"] if ch in ch_sum.index else float("nan")
        tw_rev = ch_sum.loc[ch, "tw_revenue"] if ch in ch_sum.index else float("nan")
        cov = ch_sum.loc[ch, "tw_coverage_pct"] if ch in ch_sum.index else float("nan")
        rows.append({
            "channel": ch,
            "old_lifetime": old_rev,
            "new_lifetime": new_rev,
            "tw_revenue": tw_rev,
            "ga4_vs_tw_pct": cov,
        })

    result = pd.DataFrame(rows)
    result["old_lifetime"] = result["old_lifetime"].map(
        lambda x: f"€{x:,.0f}" if pd.notna(x) else "—"
    )
    result["new_lifetime"] = result["new_lifetime"].map(
        lambda x: f"€{x:,.0f}" if pd.notna(x) else "—"
    )
    result["tw_revenue"] = result["tw_revenue"].map(
        lambda x: f"€{x:,.0f}" if pd.notna(x) else "—"
    )
    result["ga4_vs_tw_pct"] = result["ga4_vs_tw_pct"].map(
        lambda x: f"{x:.0f}%" if pd.notna(x) else "—"
    )

    print("\n=== Channel Revenue Comparison ===")
    print(result.to_string(index=False))
    print("\nKey: old_lifetime = first-touch cohort method (broken)")
    print("     new_lifetime = order-level GA4 attribution (this change)")
    print("     tw_revenue   = Triple Whale benchmark (most accurate for paid)")
    print("     ga4_vs_tw    = % of TW revenue that GA4 captures (same window)")


def main() -> None:
    run_compare()


if __name__ == "__main__":
    main()
