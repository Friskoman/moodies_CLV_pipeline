"""channel_validation.py — CLI for GA4 vs TW channel completeness.

Usage:
    python -m shared.channel_validation
    python -m research.channel_validation
    python -m shared.channel_validation --write-bq
    python -m shared.channel_validation --metric revenue

Does NOT modify the production pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    _root = Path(__file__).resolve().parents[1]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from shared.channel_completeness import (
    DEFAULT_VALIDATION_METRIC,
    REPORT_PARQUET,
    build_report,
    evaluate_warnings,
)


def run(metric: str = DEFAULT_VALIDATION_METRIC, write_bq: bool = False) -> int:
    report = build_report(metric=metric, save=True)
    print(report.summary_text())

    enriched = report.comparison
    tw_total = float(report.tw[metric].sum()) if metric in report.tw.columns else 0.0
    if tw_total <= 0:
        print("NOTE: Triple Whale unavailable — coverage warnings skipped")
    else:
        for msg in evaluate_warnings(enriched, report.coverage_pct):
            print(msg)

    if write_bq and not enriched.empty:
        from shared.channel_validation_bq import write_to_bq

        table_id = write_to_bq(enriched)
        print(f"Loaded {len(enriched)} rows -> {table_id}")

    if not enriched.empty:
        print(f"\nSaved {REPORT_PARQUET}")
    return 0


def main() -> None:
    metric = DEFAULT_VALIDATION_METRIC
    write_bq = "--write-bq" in sys.argv
    if "--metric" in sys.argv:
        metric = sys.argv[sys.argv.index("--metric") + 1]
    raise SystemExit(run(metric=metric, write_bq=write_bq))


if __name__ == "__main__":
    main()
