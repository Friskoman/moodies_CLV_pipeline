"""build_all.py — one command to refresh the dashboard dataset."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    _root = Path(__file__).resolve().parents[1]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from dashboard.ga4_channel_attribution import build_customer_channels
from dashboard.order_channel_revenue import build_order_channel_revenue
from shared import sources
from shared.paths import CACHE_DIR as _SHARED_CACHE

CACHE_DIR = _SHARED_CACHE


def run(write_bq: bool = True, cache_dir: Path | None = None) -> None:
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    bq_mode = sources.use_bq()
    if bq_mode:
        print("[dash] DASH_SOURCE=bq — BigQuery-native build, no parquet touched")

    print("[1/4] GA4 channel attribution (current customers)…")
    channels = build_customer_channels(cache_dir=cache_dir)
    if channels is not None:
        try:
            sources.write(cache_dir, "customer_channel_ga4.parquet", channels)
        except Exception as _exc:
            print(f"  WARNING: cache write skipped — {_exc}")
        print(
            f"  {len(channels):,} customers attributed "
            f"across {channels['channel'].nunique()} channels"
        )
    elif sources.exists(cache_dir, "customer_channel_ga4.parquet"):
        print("  GA4 unavailable — using previously cached channel attribution")
    else:
        print("  WARNING: no GA4 attribution and no cache — dashboard may be incomplete")

    print("\n[2/4] Building order-level channel revenue…")
    ocr = build_order_channel_revenue(cache_dir=cache_dir)
    if ocr is not None:
        print(f"  {len(ocr):,} orders attributed — {ocr['channel'].nunique()} channels")
    elif sources.exists(cache_dir, "order_channel_revenue.parquet"):
        print("  GA4 unavailable — using previously cached order_channel_revenue")
    else:
        print("  WARNING: no order_channel_revenue — channel totals will use cohort fallback")

    print("\n[3/4] Building dash tables…")
    from datetime import datetime, timezone

    from dashboard.dash_tables import build_all_dash_tables, build_channel_segment_monthly

    run_at = datetime.now(timezone.utc)
    df = build_channel_segment_monthly(cache_dir=cache_dir)
    df["run_at"] = run_at
    try:
        sources.write(cache_dir, "dash_channel_segment_monthly.parquet", df)
    except Exception as _exc:
        print(f"  WARNING: cache write skipped — {_exc}")
    print(
        f"  dash_channel_segment_monthly: {df.shape[0]} rows "
        f"({df['channel'].nunique()} channels x {df['segment'].nunique()} segments)"
    )

    extra = build_all_dash_tables(df, cache_dir=cache_dir, run_at=run_at)
    for name, frame in extra.items():
        print(f"  {name}: {len(frame):,} rows")

    print("\n[3.5/4] TW channel validation…")
    try:
        from shared.channel_validation import run as run_tw_validation

        run_tw_validation(metric="revenue", write_bq=write_bq)
    except Exception as exc:  # noqa: BLE001
        print(f"  WARNING: TW validation skipped — {exc}")

    if write_bq:
        print("\n[4/4] Publishing all dash tables to BigQuery (one at a time)…")
        try:
            from dashboard.bq_writer import write_dataframes

            # Stream one table at a time: write → free — keeps peak memory low
            # (Cloud Run 1 GB). extra is consumed in place.
            all_frames = {"dash_channel_segment_monthly": df, **extra}
            for name in list(all_frames.keys()):
                frame = all_frames.pop(name)
                ids = write_dataframes({name: frame}, run_at=run_at)
                for tid in ids:
                    print(f"  -> {tid}")
                del frame
        except Exception as exc:  # noqa: BLE001
            print(f"  WARNING: BigQuery write skipped — {exc}")
    else:
        print("\n[4/4] BigQuery write skipped (--no-bq).")

    if bq_mode:
        sources.clear()  # release the in-memory source registry after the build


def main() -> None:
    run(write_bq="--no-bq" not in sys.argv)


if __name__ == "__main__":
    main()
