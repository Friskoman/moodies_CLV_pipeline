"""
Illustrative full-coverage GA4 enrichment for the research paper.

Keeps real RFM + Klaviyo from enriched.parquet; simulates GA4 feature vectors
that reproduce Vanderveld (2016) behavior types under the same rules as
feature_enrichment.py. Demonstrates clustering experiment C at full N — not
claimed as predictive performance on real revenue.

Outputs (under data/temp_data/):
  - synthetic_enriched_complete.parquet
  - synthetic_ga4_demo_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"

GA4_COLS = [
    "avg_funnel_depth",
    "ga4_conversion_rate",
    "ga4_checkout_rate",
    "avg_events_per_session",
    "ga4_session_count",
    "avg_pages_per_session",
    "avg_time_on_site_seconds",
    "product_page_ratio",
    "add_to_cart_rate",
    "view_item_rate",
    "view_item_list_rate",
    "remove_from_cart_rate",
    "select_item_rate",
    "search_rate",
]

CLUSTER_FEATURES = GA4_COLS + [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "discount_rate",
    "klav_opens",
    "klav_clicks",
    "klav_click_to_open_rate",
]

# Feature ranges per Vanderveld label (low, high) — aligned with enrichment rules
_TYPE_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    "Bouncer": {
        "ga4_conversion_rate": (0.0, 0.0),
        "ga4_checkout_rate": (0.0, 0.0),
        "add_to_cart_rate": (0.0, 0.0),
        "view_item_rate": (0.0, 0.0),
        "view_item_list_rate": (0.0, 0.0),
        "avg_funnel_depth": (0.0, 0.5),
        "avg_events_per_session": (1.0, 4.0),
        "ga4_session_count": (1.0, 3.0),
        "avg_pages_per_session": (1.0, 2.0),
        "avg_time_on_site_seconds": (5.0, 40.0),
        "product_page_ratio": (0.0, 0.1),
        "remove_from_cart_rate": (0.0, 0.0),
        "select_item_rate": (0.0, 0.0),
        "search_rate": (0.0, 0.05),
    },
    "Category Browser": {
        "ga4_conversion_rate": (0.0, 0.0),
        "ga4_checkout_rate": (0.0, 0.0),
        "add_to_cart_rate": (0.0, 0.0),
        "view_item_rate": (0.0, 0.0),
        "view_item_list_rate": (0.15, 0.6),
        "avg_funnel_depth": (1.0, 2.5),
        "avg_events_per_session": (4.0, 12.0),
        "ga4_session_count": (2.0, 8.0),
        "avg_pages_per_session": (3.0, 8.0),
        "avg_time_on_site_seconds": (30.0, 180.0),
        "product_page_ratio": (0.0, 0.2),
        "remove_from_cart_rate": (0.0, 0.1),
        "select_item_rate": (0.0, 0.15),
        "search_rate": (0.0, 0.2),
    },
    "Product Viewer": {
        "ga4_conversion_rate": (0.0, 0.0),
        "ga4_checkout_rate": (0.0, 0.0),
        "add_to_cart_rate": (0.0, 0.0),
        "view_item_rate": (0.2, 0.7),
        "view_item_list_rate": (0.0, 0.3),
        "avg_funnel_depth": (1.5, 3.0),
        "avg_events_per_session": (6.0, 18.0),
        "ga4_session_count": (2.0, 10.0),
        "avg_pages_per_session": (4.0, 12.0),
        "avg_time_on_site_seconds": (60.0, 300.0),
        "product_page_ratio": (0.3, 0.8),
        "remove_from_cart_rate": (0.0, 0.15),
        "select_item_rate": (0.05, 0.3),
        "search_rate": (0.0, 0.25),
    },
    "Cart Creator": {
        "ga4_conversion_rate": (0.0, 0.0),
        "ga4_checkout_rate": (0.0, 0.0),
        "add_to_cart_rate": (0.15, 0.5),
        "view_item_rate": (0.1, 0.5),
        "view_item_list_rate": (0.0, 0.3),
        "avg_funnel_depth": (2.0, 3.5),
        "avg_events_per_session": (8.0, 22.0),
        "ga4_session_count": (2.0, 12.0),
        "avg_pages_per_session": (5.0, 15.0),
        "avg_time_on_site_seconds": (90.0, 400.0),
        "product_page_ratio": (0.4, 0.9),
        "remove_from_cart_rate": (0.0, 0.2),
        "select_item_rate": (0.1, 0.35),
        "search_rate": (0.0, 0.2),
    },
    "Checkout Abandoner": {
        "ga4_conversion_rate": (0.0, 0.0),
        "ga4_checkout_rate": (0.2, 0.7),
        "add_to_cart_rate": (0.1, 0.4),
        "view_item_rate": (0.1, 0.5),
        "view_item_list_rate": (0.0, 0.3),
        "avg_funnel_depth": (2.5, 4.0),
        "avg_events_per_session": (10.0, 25.0),
        "ga4_session_count": (2.0, 14.0),
        "avg_pages_per_session": (6.0, 18.0),
        "avg_time_on_site_seconds": (120.0, 500.0),
        "product_page_ratio": (0.5, 0.95),
        "remove_from_cart_rate": (0.05, 0.25),
        "select_item_rate": (0.1, 0.4),
        "search_rate": (0.0, 0.2),
    },
    "Buyer": {
        "ga4_conversion_rate": (0.15, 0.6),
        "ga4_checkout_rate": (0.1, 0.5),
        "add_to_cart_rate": (0.1, 0.45),
        "view_item_rate": (0.15, 0.6),
        "view_item_list_rate": (0.0, 0.35),
        "avg_funnel_depth": (2.5, 4.0),
        "avg_events_per_session": (10.0, 28.0),
        "ga4_session_count": (2.0, 16.0),
        "avg_pages_per_session": (6.0, 20.0),
        "avg_time_on_site_seconds": (120.0, 600.0),
        "product_page_ratio": (0.5, 0.95),
        "remove_from_cart_rate": (0.0, 0.2),
        "select_item_rate": (0.1, 0.45),
        "search_rate": (0.0, 0.25),
    },
}

# Realistic prevalence when GA4 would exist for everyone (illustrative, not fitted)
_TYPE_WEIGHTS = {
    "Bouncer": 0.12,
    "Category Browser": 0.18,
    "Product Viewer": 0.28,
    "Cart Creator": 0.14,
    "Checkout Abandoner": 0.10,
    "Buyer": 0.18,
}


def _sample_features(rng: np.random.Generator, label: str) -> dict[str, float]:
    profile = _TYPE_PROFILES[label]
    row: dict[str, float] = {}
    for col in GA4_COLS:
        lo, hi = profile.get(col, (0.0, 1.0))
        row[col] = float(rng.uniform(lo, hi))
    row["ga4_session_count"] = max(1.0, round(row["ga4_session_count"]))
    row["avg_funnel_depth"] = min(4.0, max(0.0, row["avg_funnel_depth"]))
    for rate_col in [
        c
        for c in GA4_COLS
        if c.endswith("_rate") or c in ("ga4_conversion_rate", "ga4_checkout_rate", "product_page_ratio")
    ]:
        row[rate_col] = min(1.0, max(0.0, row[rate_col]))
    return row


def classify_vanderveld(df: pd.DataFrame) -> pd.Series:
    """Mirror feature_enrichment.py priority rules on GA4 columns."""
    check_cols = [
        "ga4_conversion_rate",
        "ga4_checkout_rate",
        "add_to_cart_rate",
        "view_item_rate",
        "view_item_list_rate",
        "avg_funnel_depth",
    ]
    has_ga4 = df[check_cols].notna().any(axis=1)
    out = pd.Series("Unknown", index=df.index)
    eligible = df.index[has_ga4]
    out.loc[eligible] = "Bouncer"
    m = has_ga4 & df["view_item_list_rate"].fillna(0).gt(0)
    out.loc[m] = "Category Browser"
    m = has_ga4 & df["view_item_rate"].fillna(0).gt(0)
    out.loc[m] = "Product Viewer"
    m = (
        has_ga4
        & df["add_to_cart_rate"].fillna(0).gt(0)
        & df["ga4_checkout_rate"].fillna(0).eq(0)
    )
    out.loc[m] = "Cart Creator"
    m = (
        has_ga4
        & df["ga4_checkout_rate"].fillna(0).gt(0)
        & df["ga4_conversion_rate"].fillna(0).eq(0)
    )
    out.loc[m] = "Checkout Abandoner"
    m = has_ga4 & df["ga4_conversion_rate"].fillna(0).gt(0)
    out.loc[m] = "Buyer"
    return out


def build_synthetic_enriched(
    df_enriched: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Return enriched table with simulated GA4 columns for every row."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(
        list(_TYPE_WEIGHTS.keys()),
        size=len(df_enriched),
        p=list(_TYPE_WEIGHTS.values()),
    )
    out = df_enriched.copy()
    for col in GA4_COLS:
        if col in out.columns:
            out = out.drop(columns=[col])
    ga4_rows = [_sample_features(rng, lab) for lab in labels]
    ga4_df = pd.DataFrame(ga4_rows, index=out.index)
    out = pd.concat([out, ga4_df], axis=1)
    out["vanderveld_type_synthetic"] = classify_vanderveld(out)
    out["vanderveld_type_planned"] = labels
    match_rate = (out["vanderveld_type_synthetic"] == out["vanderveld_type_planned"]).mean()
    if match_rate < 0.85:
        print(f"WARNING: synthetic label fidelity {match_rate:.1%} — tune profiles")
    return out


def _experiment_c_silhouette(
    df: pd.DataFrame,
    features: list[str],
    k: int = 3,
    sample_size: int = 8000,
    seed: int = 42,
) -> dict:
    use = df.dropna(subset=features)
    if len(use) > sample_size:
        use = use.sample(sample_size, random_state=seed)
    x = MinMaxScaler().fit_transform(use[features])
    labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(x)
    return {
        "n": int(len(use)),
        "k": k,
        "silhouette": float(silhouette_score(x, labels)),
        "davies_bouldin": float(davies_bouldin_score(x, labels)),
    }


def run_demo(cache_dir: Path = CACHE_DIR) -> dict:
    enriched_path = cache_dir / "enriched.parquet"
    if not enriched_path.exists():
        raise FileNotFoundError(
            f"Missing {enriched_path}. Run feature_enrichment.py first."
        )
    df = pd.read_parquet(enriched_path)
    ga4_check = ["avg_funnel_depth", "ga4_conversion_rate", "ga4_checkout_rate"]
    real_mask = df[ga4_check].notna().any(axis=1)
    n_real_ga4 = int(real_mask.sum())

    df_syn = build_synthetic_enriched(df)
    out_parquet = cache_dir / "synthetic_enriched_complete.parquet"
    df_syn.to_parquet(out_parquet, index=False)

    real_sub = df.dropna(subset=CLUSTER_FEATURES, how="any")
    syn_sub = df_syn.dropna(subset=CLUSTER_FEATURES, how="any")

    summary = {
        "description": "Illustrative GA4 100% coverage demo — not real web data",
        "n_customers_total": int(len(df)),
        "n_real_ga4_customers": n_real_ga4,
        "real_ga4_coverage_pct": round(n_real_ga4 / len(df) * 100, 2),
        "n_synthetic_full_coverage": int(len(df_syn)),
        "vanderveld_real_unknown_pct": round(
            (df.get("vanderveld_type", pd.Series(dtype=str)) == "Unknown").mean() * 100, 2
        )
        if "vanderveld_type" in df.columns
        else None,
        "vanderveld_synthetic_distribution": df_syn["vanderveld_type_synthetic"]
        .value_counts()
        .to_dict(),
        "clustering_experiment_C": {
            "real_data_subset": _experiment_c_silhouette(real_sub, CLUSTER_FEATURES, k=3),
            "synthetic_full_coverage": _experiment_c_silhouette(syn_sub, CLUSTER_FEATURES, k=3),
        },
        "outputs": {
            "parquet": str(out_parquet),
        },
    }
    json_path = cache_dir / "synthetic_ga4_demo_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_demo()
    print("=== Synthetic GA4 complete-coverage demo ===\n")
    print(f"Real GA4 customers: {summary['n_real_ga4_customers']:,} "
          f"({summary['real_ga4_coverage_pct']}%)")
    print(f"Synthetic full coverage: {summary['n_synthetic_full_coverage']:,}")
    print("\nVanderveld (synthetic):")
    for label, n in sorted(
        summary["vanderveld_synthetic_distribution"].items(),
        key=lambda x: -x[1],
    ):
        print(f"  {label:<22} {n:>6,}")
    rc = summary["clustering_experiment_C"]
    print("\nExperiment C (K=3, sample max 8000):")
    print(f"  Real subset     N={rc['real_data_subset']['n']:,}  "
          f"silhouette={rc['real_data_subset']['silhouette']:.3f}")
    print(f"  Synthetic full  N={rc['synthetic_full_coverage']['n']:,}  "
          f"silhouette={rc['synthetic_full_coverage']['silhouette']:.3f}")
    print(f"\nSaved: {summary['outputs']['parquet']}")
    print(f"       {CACHE_DIR / 'synthetic_ga4_demo_summary.json'}")


if __name__ == "__main__":
    main()
