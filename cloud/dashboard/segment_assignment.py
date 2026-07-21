"""segment_assignment.py — persist the K=5 RFM segmentation for every customer.

The saved cluster_assignments.parquet is the older K=2 output. This module runs
K=5 clustering and PERSISTS assignments as cluster_assignments_k5.parquet
so the dashboard (and anything else) can join a stable 5-segment label per customer.

Segments: Champions, Loyal, Promising, At Risk, Hibernating.

Public API:
    build_segments(cache_dir=CACHE_DIR) -> pd.DataFrame
        [customer_id, cluster_id, segment]; also written to parquet by main().
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

from shared.paths import CACHE_DIR
COLS = ["recency_days", "frequency", "monetary", "avg_order_value", "discount_rate"]
K = 5
RANDOM_STATE = 42

# Value/loyalty segmentation (recency EXCLUDED on purpose). Used for the dashboard
# "current customers" cohort, who are all recently-active and therefore collapse into
# a single recency-based (Champions) segment. Value features still separate them into
# meaningful groups. See dashboard/dashboard_table.py.
VALUE_COLS = ["frequency", "monetary", "avg_order_value", "discount_rate"]
# Ordered best -> worst by monetary centroid; guarantees 5 distinct labels.
VALUE_NAMES_BY_RANK = ["VIP-klanten", "Hoogwaardig", "Gemiddeld", "Instappers", "Eenmalig / laag"]


def name_clusters(cent: pd.DataFrame) -> dict[int, str]:
    """Bijectively map the 5 centroids to the 5 canonical RFM segments.

    Uses a 2-axis (recency, monetary) rank assignment so every name is used
    exactly once — the dashboard needs 5 distinct segment lines.
        * Champions   — best recency + highest spend
        * Hibernating — worst recency + lowest spend
        * At Risk     — of the rest, the one with the worst recency (lapsing)
        * Promising   — of the rest, the one with the best recency (recent, low spend)
        * Loyal       — the remaining middle cluster
    """
    rec_rank = cent["recency_days"].rank(ascending=True, method="first").astype(int)   # 1 = most recent
    mon_rank = cent["monetary"].rank(ascending=False, method="first").astype(int)      # 1 = highest spend
    combined = rec_rank + mon_rank

    names: dict[int, str] = {}
    champions = combined.idxmin()
    names[champions] = "Champions"
    hibernating = combined.drop(index=champions).idxmax()
    names[hibernating] = "Hibernating"

    remaining = [c for c in cent.index if c not in names]
    # Worst recency among the rest -> At Risk
    at_risk = max(remaining, key=lambda c: rec_rank[c])
    names[at_risk] = "At Risk"
    remaining.remove(at_risk)
    # Best recency among the rest -> Promising
    promising = min(remaining, key=lambda c: rec_rank[c])
    names[promising] = "Promising"
    remaining.remove(promising)
    # Last one -> Loyal
    for c in remaining:
        names[c] = "Loyal"
    return names


def build_segments(cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Cluster all customers into K=5 RFM segments and return labelled assignments."""
    from shared import sources

    df = sources.read(cache_dir, "rfm_features.parquet")
    df["customer_id"] = df["customer_id"].astype(str).str.split("/").str[-1]
    sub = df[["customer_id"] + COLS].dropna(subset=COLS).copy()

    X = MinMaxScaler().fit_transform(sub[COLS])
    labels = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10).fit_predict(X)
    sub["cluster_id"] = labels

    sil = silhouette_score(X, labels, sample_size=8000, random_state=RANDOM_STATE)
    cent = sub.groupby("cluster_id")[COLS].mean()
    names = name_clusters(cent)
    sub["segment"] = sub["cluster_id"].map(names)

    print(f"K={K}  N={len(sub):,}  silhouette={sil:.3f}")
    print(sub["segment"].value_counts().to_string())
    return sub[["customer_id", "cluster_id", "segment"]].reset_index(drop=True)


def build_value_segments(
    cache_dir: Path = CACHE_DIR,
    restrict_ids: set[str] | None = None,
) -> pd.DataFrame:
    """K=5 value/loyalty clusters (recency excluded), named by monetary tier.

    When ``restrict_ids`` is given, only those customers are clustered — used for
    the dashboard's current-customer cohort, who would otherwise all be 'Champions'
    under recency-based RFM.
    """
    from shared import sources

    df = sources.read(cache_dir, "rfm_features.parquet")
    df["customer_id"] = df["customer_id"].astype(str).str.split("/").str[-1]
    sub = df[["customer_id"] + VALUE_COLS].dropna(subset=VALUE_COLS).copy()
    if restrict_ids is not None:
        sub = sub[sub["customer_id"].isin(restrict_ids)].copy()

    if len(sub) < K:
        sub["cluster_id"] = 0
        sub["segment"] = VALUE_NAMES_BY_RANK[0]
        return sub[["customer_id", "cluster_id", "segment"]].reset_index(drop=True)

    X = MinMaxScaler().fit_transform(sub[VALUE_COLS])
    labels = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10).fit_predict(X)
    sub["cluster_id"] = labels

    cent = sub.groupby("cluster_id")["monetary"].mean().sort_values(ascending=False)
    name_map = {cid: VALUE_NAMES_BY_RANK[i] for i, cid in enumerate(cent.index)}
    sub["segment"] = sub["cluster_id"].map(name_map)

    sil = silhouette_score(X, labels) if len(sub) <= 20000 else silhouette_score(
        X, labels, sample_size=8000, random_state=RANDOM_STATE
    )
    print(f"[value K={K}] N={len(sub):,} silhouette={sil:.3f}")
    print(sub["segment"].value_counts().to_string())
    return sub[["customer_id", "cluster_id", "segment"]].reset_index(drop=True)


def main() -> None:
    out = build_segments()
    out_path = CACHE_DIR / "cluster_assignments_k5.parquet"
    out.to_parquet(out_path, index=False)
    print(f"\nSaved {out_path.name}: {len(out):,} customers")


if __name__ == "__main__":
    main()
