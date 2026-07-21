"""Write synthetic dashboard parquet for UI review when production cache is empty."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from shared.paths import CACHE_DIR

CHANNELS = ["Google Ads", "Meta Ads", "Organische zoekmachine", "E-mail (Klaviyo)", "Direct / Onbekend"]
SEGMENTS = ["VIP-klanten", "Hoogwaardig", "Gemiddeld", "Instappers", "Eenmalig / laag"]


def build_demo_dashboard_table() -> pd.DataFrame:
    """Minimal realistic dash_channel_segment_monthly for Streamlit demo."""
    rng = np.random.default_rng(42)
    now = pd.Timestamp("2026-06-30", tz="UTC")
    history = [now - pd.DateOffset(months=i) for i in range(2, -1, -1)]
    forecast = [now + pd.DateOffset(months=i) for i in range(1, 4)]

    channel_targets = {
        "Google Ads": (420_000, 890),
        "Meta Ads": (185_000, 410),
        "Organische zoekmachine": (310_000, 720),
        "E-mail (Klaviyo)": (95_000, 280),
        "Direct / Onbekend": (520_000, 1200),
    }
    seg_weights = np.array([0.08, 0.15, 0.25, 0.22, 0.30])

    rows: list[dict] = []
    for channel, (approx_total, n_cust) in channel_targets.items():
        # Simulate per-customer order totals so channel/segment sums have real cents
        order_sizes = rng.uniform(14.95, 287.40, size=n_cust)
        channel_total = float(order_sizes.sum() / order_sizes.sum() * approx_total * rng.uniform(0.996, 1.004))
        order_sizes = order_sizes / order_sizes.sum() * channel_total

        seg_counts = (seg_weights * n_cust).astype(int)
        seg_counts[-1] += n_cust - seg_counts.sum()
        cust_idx = 0
        seg_clv: list[float] = []
        for n_seg in seg_counts:
            seg_clv.append(float(order_sizes[cust_idx : cust_idx + n_seg].sum()))
            cust_idx += n_seg

        for seg, n_seg, seg_total in zip(SEGMENTS, seg_counts, seg_clv):
            base_spend = 35 + rng.uniform(5, 25) + SEGMENTS.index(seg) * 3
            monthly_active = np.maximum(1, (n_seg * rng.uniform(0.15, 0.35, size=3)).astype(int))

            for h_i, me in enumerate(history):
                spend = round(base_spend * (1 + 0.05 * h_i) * rng.uniform(0.9, 1.1), 2)
                n_act = int(monthly_active[h_i])
                rows.append({
                    "channel": channel, "segment": seg,
                    "month_date": me.date(), "month_label": me.strftime("%Y-%m"),
                    "horizon_index": h_i - 2, "is_forecast": False,
                    "avg_clv": spend, "avg_clv_actual": spend,
                    "avg_clv_forecast": None, "avg_clv_low": None, "avg_clv_high": None,
                    "n_month": n_act,
                    "segment_customer_count": int(n_seg),
                    "segment_total_clv": float(seg_total),
                    "channel_customer_count": n_cust,
                    "channel_total_clv": channel_total,
                })

            last_spend = rows[-1]["avg_clv"]
            last_n = rows[-1]["n_month"]
            sd = 4.0
            for f_i, me in enumerate([history[-1], *forecast]):
                is_fc = True
                half = 1.645 * sd * np.sqrt(max(f_i, 1))
                point = last_spend if f_i == 0 else round(last_spend * rng.uniform(0.95, 1.05), 2)
                rows.append({
                    "channel": channel, "segment": seg,
                    "month_date": me.date(), "month_label": me.strftime("%Y-%m"),
                    "horizon_index": f_i, "is_forecast": is_fc,
                    "avg_clv": point,
                    "avg_clv_actual": None if f_i > 0 else last_spend,
                    "avg_clv_forecast": point if f_i > 0 else None,
                    "avg_clv_low": round(point - half, 2),
                    "avg_clv_high": round(point + half, 2),
                    "n_month": last_n if f_i == 0 else max(1, int(last_n * rng.uniform(0.9, 1.1))),
                    "segment_customer_count": int(n_seg),
                    "segment_total_clv": float(seg_total),
                    "channel_customer_count": n_cust,
                    "channel_total_clv": channel_total,
                })

    df = pd.DataFrame(rows)
    df["run_at"] = datetime.now(timezone.utc)
    return df


def write_demo_parquet() -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = build_demo_dashboard_table()
    path = CACHE_DIR / "dash_channel_segment_monthly.parquet"
    df.to_parquet(path, index=False)
    print(f"Demo data written -> {path}  ({len(df)} rows)")
    return df


if __name__ == "__main__":
    write_demo_parquet()
