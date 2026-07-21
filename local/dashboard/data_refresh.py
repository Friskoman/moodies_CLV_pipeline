"""Rebuild the dashboard table when it is stale.

In moodies_CLV_pipeline the Shopify bulk pull and the RFM parquet build have
moved out of the local repo: source data lives in BigQuery (refreshed by the
cloud pipeline). This module only rebuilds the dashboard aggregation table from
that data — it no longer pulls Shopify locally.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from shared.paths import CACHE_DIR

STALE_DAYS = 7
DASH_FILE = CACHE_DIR / "dash_channel_segment_monthly.parquet"


def file_age_days(path: Path) -> float | None:
    if not path.exists():
        return None
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return (datetime.now(timezone.utc) - mtime).total_seconds() / 86400


def is_stale(path: Path, max_days: float = STALE_DAYS) -> bool:
    age = file_age_days(path)
    return age is None or age > max_days


def rebuild_dashboard(write_bq: bool = False) -> str:
    from dashboard.build_all import run

    run(write_bq=write_bq)
    return "Dashboard table rebuilt"


def ensure_fresh_data(
    *,
    max_age_days: float = STALE_DAYS,
    write_bq: bool = False,
    force: bool = False,
) -> list[str]:
    """Rebuild the dashboard table when it is older than ``max_age_days``.

    Source data comes from BigQuery (refreshed by the cloud pipeline); this only
    rebuilds the dashboard aggregation table.
    """
    log: list[str] = []

    dash_stale = not DASH_FILE.exists() or is_stale(DASH_FILE, max_age_days)
    if not force and not dash_stale:
        age = file_age_days(DASH_FILE) or 0
        log.append(f"Dashboard cache fresh ({age:.1f} days) — no rebuild needed")
        return log

    log.append(rebuild_dashboard(write_bq=write_bq))
    return log


def main() -> None:
    force = "--force" in sys.argv
    write_bq = "--bq" in sys.argv
    for line in ensure_fresh_data(force=force, write_bq=write_bq):
        print(line)


if __name__ == "__main__":
    main()
