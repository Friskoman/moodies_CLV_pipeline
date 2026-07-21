"""sources.py — pluggable data access for the cloud/local build.

Two backends, chosen at runtime by the ``DASH_SOURCE`` environment variable:

* ``DASH_SOURCE`` unset / ``"parquet"`` (default, LOCAL):
    reads parquet files from the cache dir exactly as before — research
    notebooks and the Streamlit dashboard keep working unchanged.

* ``DASH_SOURCE=bq`` (CLOUD):
    reads live from BigQuery (``moodies-475114.Moodies``); NO parquet is ever
    read or written. Intermediate build artifacts (e.g. order_channel_revenue)
    are passed between build steps through an in-memory registry.

Call sites use two helpers instead of touching parquet directly:

    df = sources.read(cache_dir, "orders.parquet")
    sources.write(cache_dir, "order_channel_revenue.parquet", df)

``read`` resolves in this order (bq mode):

* Raw Shopify / staging tables → BigQuery loader.
* CLV inference outputs (``clv_scores``, ``ml_clv_*``, ``ml_feature_matrix``) →
  in-memory registry **only** (never stale ``feat_customer_clv`` fallback).
* Other intermediates → in-memory registry, then BigQuery loader if registered.

``write`` stores to the in-memory registry (bq mode) or to parquet (local).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def use_bq() -> bool:
    """True when the cloud pipeline runs BQ-native (no parquet)."""
    return os.environ.get("DASH_SOURCE", "parquet").strip().lower() == "bq"


# ── In-memory registry (cloud: intermediate frames live here, never on disk) ──
_MEM: dict[str, pd.DataFrame] = {}


def set_frame(name: str, df: pd.DataFrame) -> None:
    _MEM[_stem(name)] = df


def get_frame(name: str) -> pd.DataFrame | None:
    return _MEM.get(_stem(name))


def has_frame(name: str) -> bool:
    return _stem(name) in _MEM


def drop_frame(name: str) -> None:
    _MEM.pop(_stem(name), None)


def clear() -> None:
    """Reset the in-memory registry (call at the end of a cloud build)."""
    _MEM.clear()


def _stem(name: str) -> str:
    return str(name).replace(".parquet", "")


# ── BigQuery helpers ────────────────────────────────────────────────────────

def _client():
    from shared.paths import DEFAULT_GCP_CREDENTIALS, bq_client

    return bq_client(DEFAULT_GCP_CREDENTIALS)


def _table(name: str) -> str:
    from shared.paths import BQ_PIPELINE_DATASET, GCP_PROJECT

    return f"`{GCP_PROJECT}.{BQ_PIPELINE_DATASET}.{name}`"


def _query(sql: str) -> pd.DataFrame:
    return _client().query(sql).to_dataframe()


# ── BQ loaders — one per parquet the cloud build needs to replace ──────────
# Each returns a frame with the SAME columns/semantics the parquet had, so the
# downstream consumers need no further changes.

def _bq_orders() -> pd.DataFrame:
    # total_discounts + return_status are required by build_rfm_features (CLV
    # inference); the other columns feed order_channel_revenue / projector.
    sql = f"""
        SELECT order_id, customer_id, order_name, order_created_at,
               order_cancelled_at, total_price, total_refunded, total_discounts,
               return_status, source_name
        FROM {_table('raw_shopify_orders')}
    """
    return _query(sql)


def _bq_line_items() -> pd.DataFrame:
    # product_type of the earliest order feeds first_product_type (CLV inference).
    sql = f"""
        SELECT line_item_id, order_id, product_type
        FROM {_table('raw_shopify_line_items')}
    """
    return _query(sql)


def _bq_customers() -> pd.DataFrame:
    sql = f"""
        SELECT customer_id, email, country_code, email_marketing_state
        FROM {_table('raw_shopify_customers')}
    """
    return _query(sql)


def _bq_rfm_features() -> pd.DataFrame:
    # feat_customer_clv carries the RFM columns; discount_ratio == discount_rate.
    sql = f"""
        SELECT customer_id, recency_days, frequency, monetary,
               avg_order_value, discount_ratio AS discount_rate
        FROM {_table('feat_customer_clv')}
    """
    return _query(sql)


def _bq_clv_scores() -> pd.DataFrame:
    # clv_summary_loader expects clv_1m / clv_2w / clv_12m / p_alive.
    sql = f"""
        SELECT customer_id,
               clv_bgnbd_2w  AS clv_2w,
               clv_bgnbd_1m  AS clv_1m,
               clv_bgnbd_12m AS clv_12m,
               p_alive
        FROM {_table('feat_customer_clv')}
    """
    return _query(sql)


def _bq_channel_completeness_report() -> pd.DataFrame:
    sql = f"SELECT * FROM {_table('channel_completeness_report')}"
    return _query(sql)


# CLV inference outputs must come from the current run's registry — never from a
# prior pipeline write in feat_customer_clv (prevents stale BG/NBD + fresh ML mix).
_INFERENCE_REGISTRY_ONLY: frozenset[str] = frozenset({
    "clv_scores",
    "ml_clv_rf",
    "ml_clv_xgboost",
    "ml_feature_matrix",
})

# Map parquet stem → BigQuery loader. Stems absent here are registry-only
# intermediates (they must be produced earlier in the same build).
_BQ_LOADERS = {
    "orders": _bq_orders,
    "customers": _bq_customers,
    "line_items": _bq_line_items,
    "rfm_features": _bq_rfm_features,
    "channel_completeness_report": _bq_channel_completeness_report,
}


def read_persisted_clv_scores() -> pd.DataFrame:
    """CLV scores from the last ``feat_customer_clv`` BQ write.

    For standalone dashboard refresh (``DASH_SOURCE=bq`` without a live inference
    step). Not used by the channel forecast — that reads registry-only scores.
    """
    return _bq_clv_scores()


# ── Public read / write dispatch ────────────────────────────────────────────

def exists(cache_dir: Path, filename: str) -> bool:
    """Whether the given dataset is available in the active backend."""
    if use_bq():
        stem = _stem(filename)
        if stem in _INFERENCE_REGISTRY_ONLY:
            return stem in _MEM
        return stem in _MEM or stem in _BQ_LOADERS
    return (Path(cache_dir) / filename).exists()


def read(cache_dir: Path, filename: str) -> pd.DataFrame:
    """Load a dataset by its parquet filename from the active backend.

    bq mode:   in-memory registry → BigQuery loader.
    local:     parquet from cache_dir (unchanged behaviour).
    """
    if use_bq():
        stem = _stem(filename)
        if stem in _MEM:
            return _MEM[stem].copy()
        if stem in _INFERENCE_REGISTRY_ONLY:
            raise FileNotFoundError(
                f"'{filename}' is not in the in-memory registry "
                f"(DASH_SOURCE=bq). Run CLV inference in this process first. "
                f"In-memory keys: {sorted(_MEM)}."
            )
        loader = _BQ_LOADERS.get(stem)
        if loader is None:
            raise FileNotFoundError(
                f"No BigQuery source registered for '{filename}' "
                f"(DASH_SOURCE=bq). Available: {sorted(_BQ_LOADERS)} "
                f"+ in-memory {sorted(_MEM)}."
            )
        return loader()
    return pd.read_parquet(Path(cache_dir) / filename)


def write(cache_dir: Path, filename: str, df: pd.DataFrame) -> None:
    """Persist an intermediate dataset for later build steps.

    bq mode:   store in the in-memory registry (no disk write).
    local:     write parquet to cache_dir (unchanged behaviour).
    """
    if use_bq():
        _MEM[_stem(filename)] = df
        return
    df.to_parquet(Path(cache_dir) / filename, index=False)
