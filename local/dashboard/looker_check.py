"""Verify BigQuery dashboard tables before building Looker Studio report.

Run:
    python -m dashboard.looker_check
"""
from __future__ import annotations

from shared.paths import BQ_DASHBOARD_DATASET, GCP_PROJECT, bq_client, bq_table

DASH_TABLES = (
    "dash_overview_channels",
    "dash_ga4_tracking_monthly",
    "dash_clv_summary",
    "dash_channel_segment_monthly",
    "dash_order_channel_monthly",
    "dash_channel_segment_alltime",
    "channel_completeness_report",
)

MIN_ROWS = {
    "dash_clv_summary": 1,
    "dash_overview_channels": 1,
}


def check() -> int:
    client = bq_client()
    ok = True
    print(f"Project: {GCP_PROJECT}  Dataset: {BQ_DASHBOARD_DATASET}\n")

    for name in DASH_TABLES:
        tid = bq_table(name)
        try:
            t = client.get_table(tid)
        except Exception as exc:
            print(f"FAIL  {name}: not found ({exc})")
            ok = False
            continue
        min_r = MIN_ROWS.get(name, 0)
        if t.num_rows < min_r:
            status = "FAIL"
            ok = False
        else:
            status = "OK"
        print(f"{status:4}  {name}: {t.num_rows:,} rows  (modified {t.modified})")

    if ok:
        print("\nAll dashboard tables ready. Follow dashboard/LOOKER_SETUP.md to build the report.")
    else:
        print("\nFix missing tables: python -m dashboard.build_all")
    return 0 if ok else 1


def main() -> None:
    raise SystemExit(check())


if __name__ == "__main__":
    main()
