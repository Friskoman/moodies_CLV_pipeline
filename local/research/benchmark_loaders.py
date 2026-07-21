"""Load external retail datasets into a common schema for rich-data benchmarks."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmark"
GLOBO_REPO = "ajay-anil-kumar/Globo-Mart"

BEHAVIOR_FEATURES = [
    "ga4_session_count",
    "ga4_conversion_rate",
    "avg_pages_per_session",
    "avg_time_on_site_seconds",
    "view_item_rate",
    "add_to_cart_rate",
]


def _date_key_to_ts(series: pd.Series) -> pd.Series:
    s = series.dropna().astype(int).astype(str).str.zfill(8)
    return pd.to_datetime(s, format="%Y%m%d", utc=True)


def load_globo_mart_orders_web(
    years: tuple[int, ...] = (2022, 2023),
    max_rows_per_partition: int | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load Globo-Mart fact_sales + fact_web_analytics (partitioned months)."""
    from datasets import load_dataset

    sales_parts: list[pd.DataFrame] = []
    web_parts: list[pd.DataFrame] = []
    for year in years:
        for month in range(1, 13):
            pattern_s = f"globomart_dataset/fact_sales/year={year}/month={month}/*.parquet"
            pattern_w = f"globomart_dataset/fact_web_analytics/year={year}/month={month}/*.parquet"
            try:
                ds_s = load_dataset(GLOBO_REPO, data_files=pattern_s, split="train")
                ds_w = load_dataset(GLOBO_REPO, data_files=pattern_w, split="train")
            except Exception:
                continue
            df_s = ds_s.to_pandas()
            df_w = ds_w.to_pandas()
            if max_rows_per_partition:
                df_s = df_s.head(max_rows_per_partition)
                df_w = df_w.head(max_rows_per_partition)
            sales_parts.append(df_s)
            web_parts.append(df_w)

    if not sales_parts:
        raise FileNotFoundError(
            "No Globo-Mart partitions loaded. Check network / Hugging Face access."
        )

    sales_raw = pd.concat(sales_parts, ignore_index=True)
    web_raw = pd.concat(web_parts, ignore_index=True)

    sales_raw["order_created_at"] = _date_key_to_ts(sales_raw["date_key"])
    order = (
        sales_raw.groupby(["order_id", "customer_key", "order_created_at", "store_key"], as_index=False)
        .agg(
            revenue=("net_revenue", "sum"),
            gross=("gross_revenue", "sum"),
            discount_amount=("discount_amount", "sum"),
            quantity_sold=("quantity_sold", "sum"),
        )
    )
    orders = pd.DataFrame({
        "customer_id": order["customer_key"].astype(str),
        "order_created_at": order["order_created_at"],
        "revenue": order["revenue"].clip(lower=0),
        "total_price": order["gross"].clip(lower=0),
        "total_discounts": order["discount_amount"].fillna(0),
        "returned": False,
        "acquisition_channel": order["store_key"].astype(str),
    })
    channels = orders.groupby("customer_id")["acquisition_channel"].first()

    web_raw["customer_key"] = web_raw["customer_key"].astype("Int64")
    web = web_raw.dropna(subset=["customer_key"]).copy()
    web["customer_id"] = web["customer_key"].astype(int).astype(str)

    web["is_cart"] = web["action_type"].astype(str).str.contains("cart", case=False, na=False)
    web["is_view"] = web["action_type"].astype(str).str.contains("view", case=False, na=False)
    sess = web.groupby(["customer_id", "session_id"]).agg(
        pages=("pages_viewed", "max"),
        duration=("session_duration_seconds", "max"),
        converted=("was_conversion", "max"),
        had_cart=("is_cart", "any"),
        had_view=("is_view", "any"),
    ).reset_index()

    behavior = sess.groupby("customer_id").agg(
        ga4_session_count=("session_id", "nunique"),
        ga4_conversion_rate=("converted", "mean"),
        avg_pages_per_session=("pages", "mean"),
        avg_time_on_site_seconds=("duration", "mean"),
        view_item_rate=("had_view", "mean"),
        add_to_cart_rate=("had_cart", "mean"),
    )
    return orders, channels, behavior


def load_kaggle_behavior_csv(
    data_dir: Path | None = None,
    months: tuple[str, ...] | None = None,
    max_rows: int | None = 2_000_000,
    behavior_as_of: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Load Kaggle eCommerce behavior CSVs from data/benchmark/kaggle/.

    Download manually from:
    https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
    """
    root = data_dir or (BENCHMARK_DIR / "kaggle")
    if months is None:
        preferred = ("2019-Oct.csv", "2019-Nov.csv", "2019-Dec.csv")
        months = tuple(m for m in preferred if (root / m).exists())
        if not months:
            months = preferred
    paths = [root / m for m in months]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Kaggle CSVs not found. Place files under data/benchmark/kaggle/, e.g.\n"
            f"  Missing: {[p.name for p in missing]}\n"
            "  Dataset: mkechinov/ecommerce-behavior-data-from-multi-category-store"
        )

    def _read_paths(
        file_paths: list[Path],
        row_cap: int | None,
        *,
        purchases_only: bool = False,
    ) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        rows = 0
        for path in file_paths:
            for chunk in pd.read_csv(path, chunksize=250_000):
                if purchases_only:
                    chunk = chunk[chunk["event_type"] == "purchase"]
                if chunk.empty:
                    continue
                parts.append(chunk)
                rows += len(chunk)
                if row_cap and rows >= row_cap:
                    break
            if row_cap and rows >= row_cap:
                break
        if not parts:
            return pd.DataFrame()
        out = pd.concat(parts, ignore_index=True)
        return out.head(row_cap) if row_cap else out

    cal_paths = [p for p in paths if "Oct" in p.name or "Sep" in p.name]
    hold_paths = [p for p in paths if "Nov" in p.name or "Dec" in p.name]
    if not cal_paths:
        cal_paths = paths[:1]
    if not hold_paths:
        hold_paths = paths[1:] if len(paths) > 1 else []

    cal_cap = max_rows or 2_000_000
    ev_cal = _read_paths(cal_paths, cal_cap)
    ev_hold = _read_paths(hold_paths, None, purchases_only=True) if hold_paths else pd.DataFrame()
    ev = pd.concat([ev_cal, ev_hold], ignore_index=True).drop_duplicates()

    ev["event_time"] = pd.to_datetime(ev["event_time"], utc=True)
    ev["user_id"] = ev["user_id"].astype(str)
    ev["event_type"] = ev["event_type"].astype(str)

    purchases = ev[ev["event_type"] == "purchase"].copy()
    purchases["order_id"] = (
        purchases["user_id"] + "_" + purchases["user_session"].astype(str)
    )
    orders = (
        purchases.groupby(["order_id", "user_id", "event_time"], as_index=False)
        .agg(revenue=("price", "sum"))
    )
    orders = orders.rename(columns={"user_id": "customer_id", "event_time": "order_created_at"})
    orders["total_price"] = orders["revenue"]
    orders["total_discounts"] = 0.0
    orders["returned"] = False
    channels = pd.Series("web", index=orders["customer_id"].unique(), name="acquisition_channel")

    ev_beh = ev
    if behavior_as_of is not None:
        ev_beh = ev[ev["event_time"] <= behavior_as_of]

    sess = ev_beh.groupby(["user_id", "user_session"]).agg(
        pages=("event_type", "count"),
        converted=("event_type", lambda s: (s == "purchase").any()),
        had_cart=("event_type", lambda s: (s == "cart").any()),
        had_view=("event_type", lambda s: (s == "view").any()),
    ).reset_index()
    sess["customer_id"] = sess["user_id"].astype(str)
    behavior = sess.groupby("customer_id").agg(
        ga4_session_count=("user_session", "nunique"),
        ga4_conversion_rate=("converted", "mean"),
        avg_pages_per_session=("pages", "mean"),
        avg_time_on_site_seconds=("pages", lambda x: x.mean() * 30),
        view_item_rate=("had_view", "mean"),
        add_to_cart_rate=("had_cart", "mean"),
    )
    return orders, channels, behavior


def merge_behavior_into_features(
    feat: pd.DataFrame, behavior: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
    """Left-join behavior; return enriched features + coverage fraction."""
    beh = behavior[~behavior.index.duplicated(keep="first")]
    out = feat.join(beh, how="left")
    cov = out["ga4_session_count"].notna().mean()
    for col in BEHAVIOR_FEATURES:
        if col in out.columns:
            out[col] = out[col].fillna(0.0)
    return out, float(cov)
