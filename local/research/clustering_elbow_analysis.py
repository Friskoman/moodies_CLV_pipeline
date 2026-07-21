"""K-Means elbow + silhouette analysis for K=2..8 (PvA / clustering_research protocol).

Produces plots and a printed table so K=2 is not taken on faith from silhouette alone.

Run:
    python local/research/clustering_elbow_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "temp_data"
DOCS_DIR = Path(__file__).resolve().parents[2] / "Docs"
K_RANGE = range(2, 9)
RANDOM_STATE = 42
SIL_SAMPLE = 8000  # cap for silhouette on large N

RFM_FEATURES = [
    "recency_days", "frequency", "monetary", "avg_order_value", "discount_rate"
]
KLAVIYO_FEATURES = [
    "klav_opens", "klav_clicks", "klav_click_to_open_rate",
    "klav_bounced", "klav_unsubscribed", "klav_spam",
]


def prep(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    cols = [c for c in feature_cols if c in df.columns]
    sub = df[["customer_id"] + cols].dropna()
    return MinMaxScaler().fit_transform(sub[cols].values), len(sub), cols


def evaluate_k(X: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        ss = SIL_SAMPLE if len(X) > SIL_SAMPLE else None
        sil = float(silhouette_score(X, labels, sample_size=ss, random_state=RANDOM_STATE))
        db = float(davies_bouldin_score(X, labels))
        rows.append({
            "K": k,
            "WCSS": km.inertia_,
            "silhouette": sil,
            "davies_bouldin": db,
        })
    return pd.DataFrame(rows)


def elbow_knee_k(df: pd.DataFrame) -> int | None:
    """Elbow: first K after the big K=2->K=3 step where WCSS drop falls below 25% of that step."""
    w = df["WCSS"].values
    if len(w) < 3:
        return None
    drops = -np.diff(w)  # positive decreases in WCSS
    ref = drops[0]  # K=2 -> K=3 (largest marginal gain)
    for i in range(1, len(drops)):
        if drops[i] < 0.25 * ref:
            return int(df["K"].iloc[i + 1])  # K value after this marginal step
    return int(df["K"].iloc[-1])


def plot_experiment(
    name: str,
    df_metrics: pd.DataFrame,
    n_customers: int,
    feature_label: str,
    out_path: Path,
) -> None:
    k = df_metrics["K"].values
    wcss = df_metrics["WCSS"].values
    sil = df_metrics["silhouette"].values

    best_sil_k = int(df_metrics.loc[df_metrics["silhouette"].idxmax(), "K"])
    knee_k = elbow_knee_k(df_metrics)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Elbow (WCSS)
    axes[0].plot(k, wcss, "o-", color="#219ebc", linewidth=2, markersize=8)
    axes[0].set_xlabel("Aantal clusters (K)")
    axes[0].set_ylabel("WCSS (within-cluster som van kwadraten)")
    axes[0].set_title(f"Elbow-curve — {name}")
    axes[0].set_xticks(list(k))
    axes[0].grid(True, alpha=0.3)
    for ki, w in zip(k, wcss):
        axes[0].annotate(f"K={int(ki)}", (ki, w), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8)
    if knee_k:
        axes[0].axvline(knee_k, color="#ffb703", linestyle="--", linewidth=1.5,
                          label=f"Heuristische elbow ~ K={knee_k}")
        axes[0].legend(fontsize=9)

    # Silhouette
    axes[1].bar(k, sil, color="#023047", alpha=0.85, width=0.6)
    axes[1].axhline(0.4, color="#e76f51", linestyle="--", linewidth=1.2,
                    label="PvA-drempel 0,4")
    axes[1].axvline(best_sil_k, color="#2a9d8f", linestyle=":", linewidth=1.5,
                    label=f"Max silhouette → K={best_sil_k}")
    axes[1].set_xlabel("Aantal clusters (K)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title(f"Silhouette per K — {name}")
    axes[1].set_xticks(list(k))
    axes[1].set_ylim(0, max(0.75, sil.max() + 0.05))
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"{name} | N={n_customers:,} | features: {feature_label}",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def cluster_sizes_at_k(X: np.ndarray, k: int) -> pd.Series:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X)
    return pd.Series(labels).value_counts().sort_index()


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CACHE_DIR / "enriched.parquet")
    print(f"Enriched: {len(df):,} rows\n")

    experiments = [
        ("A — RFM", RFM_FEATURES, "clustering_elbow_A_RFM.png"),
        ("B — RFM + Klaviyo", RFM_FEATURES + KLAVIYO_FEATURES,
         "clustering_elbow_B_RFM_Klaviyo.png"),
    ]

    for name, feats, fname in experiments:
        X, n, used = prep(df, feats)
        print("=" * 60)
        print(f"{name} | N={n:,} | {len(used)} features")
        metrics = evaluate_k(X)
        print(metrics.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
        best_sil = int(metrics.loc[metrics["silhouette"].idxmax(), "K"])
        knee = elbow_knee_k(metrics)
        print(f"\n  Best silhouette: K={best_sil} (sil={metrics.loc[metrics['silhouette'].idxmax(), 'silhouette']:.4f})")
        if knee:
            print(f"  Heuristic elbow (WCSS bend): K~{knee}")
        print("\n  Cluster sizes (customers per cluster):")
        for k in [2, 3, 4, 5]:
            sizes = cluster_sizes_at_k(X, k)
            parts = ", ".join(f"C{i}:{sizes.get(i, 0):,}" for i in range(k))
            print(f"    K={k}: {parts}")
        print()

        plot_experiment(name, metrics, n, ", ".join(used), DOCS_DIR / fname)

    # Combined overview (RFM only) for quick comparison K=2 vs 3 vs 5
    X, n, _ = prep(df, RFM_FEATURES)
    metrics = evaluate_k(X)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w / 2, metrics["WCSS"] / metrics["WCSS"].max(), w,
           label="WCSS (genormaliseerd)", color="#219ebc")
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, metrics["silhouette"], w, label="Silhouette", color="#023047", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in metrics["K"]])
    ax.set_ylabel("Genormaliseerde WCSS")
    ax2.set_ylabel("Silhouette")
    ax2.axhline(0.4, color="#e76f51", linestyle="--", label="Drempel 0,4")
    ax.set_title("RFM: elbow (WCSS) vs silhouette — K=2 is niet de enige redelijke keuze")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="upper right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    combo = DOCS_DIR / "clustering_elbow_RFM_combined.png"
    fig.savefig(combo, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {combo}")


if __name__ == "__main__":
    main()
