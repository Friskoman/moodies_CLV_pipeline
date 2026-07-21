import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from pathlib import Path
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    from sklearn.neighbors import NearestNeighbors
    import umap

    return (
        AgglomerativeClustering,
        DBSCAN,
        KMeans,
        MinMaxScaler,
        NearestNeighbors,
        PCA,
        calinski_harabasz_score,
        davies_bouldin_score,
        np,
        pd,
        plt,
        silhouette_score,
        umap,
    )


@app.cell
def _():
    from pathlib import Path as _Path
    # ── Data source toggle ──────────────────────────────────────────────────
    # "parquet"  -> load from local data/temp_data/enriched.parquet
    # "bigquery" -> read from BigQuery Moodies.feat_enriched
    DATA_SOURCE  = "parquet"
    CACHE_DIR    = _Path(__file__).resolve().parents[2] / "data" / "temp_data"
    CREDENTIALS_PATH = str(
        _Path(__file__).resolve().parents[2] / "data" / "API_keys" /
        "moodies-475114-b7890036b01f.json"
    )

    # ── Feature lists -- edit here to swap features ──────────────────────────
    RFM_FEATURES     = ["recency_days", "frequency", "monetary",
                        "avg_order_value", "discount_rate"]

    KLAVIYO_FEATURES = ["klav_opens", "klav_clicks", "klav_click_to_open_rate",
                        "klav_bounced", "klav_unsubscribed", "klav_spam"]

    GA4_FEATURES     = ["avg_funnel_depth", "ga4_conversion_rate",
                        "ga4_checkout_rate", "avg_events_per_session",
                        "ga4_session_count", "avg_pages_per_session",
                        "avg_time_on_site_seconds", "product_page_ratio",
                        "search_rate"]

    K_RANGE = range(2, 9)
    return (
        CACHE_DIR,
        CREDENTIALS_PATH,
        DATA_SOURCE,
        GA4_FEATURES,
        KLAVIYO_FEATURES,
        K_RANGE,
        RFM_FEATURES,
    )


@app.cell
def _(df_enriched):
    df_enriched
    return


@app.cell
def _(
    CACHE_DIR,
    CREDENTIALS_PATH,
    DATA_SOURCE,
    GA4_FEATURES,
    KLAVIYO_FEATURES,
    RFM_FEATURES,
    pd,
):
    if DATA_SOURCE == "parquet":
        df_enriched = pd.read_parquet(CACHE_DIR / "enriched.parquet")
    elif DATA_SOURCE == "bigquery":
        from google.cloud import bigquery as _bq
        from google.oauth2 import service_account as _sa
        _creds  = _sa.Credentials.from_service_account_file(CREDENTIALS_PATH)
        _client = _bq.Client(project="moodies-475114", credentials=_creds, location="europe-west1")
        df_enriched = _client.query("SELECT * FROM Moodies.feat_enriched").to_dataframe()
    else:
        raise ValueError(f"Unknown DATA_SOURCE: {DATA_SOURCE!r}")

    print(f"Enriched table: {len(df_enriched):,} rows x {len(df_enriched.columns)} columns")
    print("\nFeature null coverage:")
    for _group, _cols in [("RFM", RFM_FEATURES),
                           ("Klaviyo", KLAVIYO_FEATURES),
                           ("GA4", GA4_FEATURES)]:
        _present = [c for c in _cols if c in df_enriched.columns]
        _pcts = [df_enriched[c].notna().mean()*100 for c in _present]
        _avg = sum(_pcts) / len(_pcts) if _pcts else 0
        print(f"  {_group:<10}: avg {_avg:.1f}% non-null  ({len(_present)} features)")
    return (df_enriched,)


@app.cell
def _(
    AgglomerativeClustering,
    DBSCAN,
    KMeans,
    MinMaxScaler,
    NearestNeighbors,
    PCA,
    calinski_harabasz_score,
    davies_bouldin_score,
    np,
    pd,
    plt,
    silhouette_score,
    umap,
):

    def prep_experiment(df, feature_cols):
        """Drop NaN rows for given features, scale to [0,1]. Returns (X_scaled, ids, n_dropped)."""
        _df = df[["customer_id"] + feature_cols].dropna()
        _n_dropped = len(df) - len(_df)
        _X = MinMaxScaler().fit_transform(_df[feature_cols].values)
        return _X, _df["customer_id"].values, _n_dropped

    def run_kmeans(X, k_range):
        """Elbow + silhouette to pick K. Returns (labels, best_k, wcss_list, sil_list)."""
        wcss, sil = [], []
        for k in k_range:
            _km = KMeans(n_clusters=k, n_init=10, random_state=42)
            _labels = _km.fit_predict(X)
            wcss.append(_km.inertia_)
            sil.append(silhouette_score(X, _labels) if k > 1 else -1)
        best_k = list(k_range)[int(np.argmax(sil))]
        km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        return labels, best_k, wcss, sil

    def run_dbscan(X, min_samples=5):
        """Auto-tune epsilon via k-distance elbow. Returns (labels, epsilon)."""
        nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X)
        dists, _ = nbrs.kneighbors(X)
        k_dists = np.sort(dists[:, -1])[::-1]
        curvature = np.diff(np.diff(k_dists))
        elbow_idx = int(np.argmax(curvature)) + 1
        epsilon = float(k_dists[elbow_idx])
        labels = DBSCAN(eps=epsilon, min_samples=min_samples).fit_predict(X)
        return labels, epsilon

    def run_agglomerative(X, n_clusters):
        """Ward linkage agglomerative clustering."""
        return AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X)

    def score_labels(X, labels):
        """Compute silhouette, calinski-harabasz, davies-bouldin. Excludes noise points (-1)."""
        _noise = labels == -1
        _n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        _noise_pct = float(_noise.mean() * 100)
        _X_v = X[~_noise]
        _L_v = labels[~_noise]
        if _n_clusters < 2 or len(_X_v) < 2:
            return {"silhouette": np.nan, "calinski_harabasz": np.nan,
                    "davies_bouldin": np.nan, "n_clusters": _n_clusters,
                    "noise_pct": _noise_pct}
        return {
            "silhouette"        : float(silhouette_score(_X_v, _L_v)),
            "calinski_harabasz" : float(calinski_harabasz_score(_X_v, _L_v)),
            "davies_bouldin"    : float(davies_bouldin_score(_X_v, _L_v)),
            "n_clusters"        : _n_clusters,
            "noise_pct"         : _noise_pct,
        }

    def make_metrics_df(experiment_label, scores_dict):
        """scores_dict = {'K-Means': {...}, 'DBSCAN': {...}, 'Agglomerative': {...}}"""
        rows = []
        for algo, scores in scores_dict.items():
            rows.append({"experiment": experiment_label, "algorithm": algo, **scores})
        return pd.DataFrame(rows)

    def plot_pca(X, labels, title):
        """2D PCA scatter coloured by cluster label."""
        _pca = PCA(n_components=2, random_state=42)
        _X2  = _pca.fit_transform(X)
        _var = _pca.explained_variance_ratio_ * 100
        _fig, _ax = plt.subplots(figsize=(8, 6))
        _sc = _ax.scatter(_X2[:, 0], _X2[:, 1], c=labels, cmap="tab10", s=4, alpha=0.6)
        _ax.set_xlabel(f"PC1 ({_var[0]:.1f}% var)")
        _ax.set_ylabel(f"PC2 ({_var[1]:.1f}% var)")
        _ax.set_title(title)
        plt.colorbar(_sc, ax=_ax, label="Cluster")
        plt.tight_layout()
        return _fig

    def plot_umap(X, labels, title):
        """2D UMAP scatter coloured by cluster label."""
        _reducer = umap.UMAP(n_components=2, random_state=42)
        _X2 = _reducer.fit_transform(X)
        _fig, _ax = plt.subplots(figsize=(8, 6))
        _sc = _ax.scatter(_X2[:, 0], _X2[:, 1], c=labels, cmap="tab10", s=4, alpha=0.6)
        _ax.set_xlabel("UMAP 1")
        _ax.set_ylabel("UMAP 2")
        _ax.set_title(title)
        plt.colorbar(_sc, ax=_ax, label="Cluster")
        plt.tight_layout()
        return _fig

    return (
        make_metrics_df,
        plot_pca,
        plot_umap,
        prep_experiment,
        run_agglomerative,
        run_dbscan,
        run_kmeans,
        score_labels,
    )


@app.cell
def _(RFM_FEATURES, df_enriched, prep_experiment):
    X_a, ids_a, _dropped_a = prep_experiment(df_enriched, RFM_FEATURES)
    print(f"=== Experiment A -- RFM only ===")
    print(f"  Features : {RFM_FEATURES}")
    print(f"  Customers: {len(ids_a):,}  (dropped {_dropped_a:,} NaN rows)")
    return X_a, ids_a


@app.cell
def _(K_RANGE, X_a, run_agglomerative, run_dbscan, run_kmeans):
    labels_km_a, best_k_a, _wcss_a, _sil_a = run_kmeans(X_a, K_RANGE)
    labels_db_a, epsilon_a = run_dbscan(X_a)
    labels_agg_a = run_agglomerative(X_a, best_k_a)
    print(f"K-Means     : K={best_k_a}")
    print(f"DBSCAN      : epsilon={epsilon_a:.4f}  "
          f"clusters={(len(set(labels_db_a)) - (1 if -1 in labels_db_a else 0))}")
    print(f"Agglomerative: K={best_k_a} (same as K-Means)")
    return labels_agg_a, labels_db_a, labels_km_a


@app.cell
def _(
    X_a,
    labels_agg_a,
    labels_db_a,
    labels_km_a,
    make_metrics_df,
    score_labels,
):
    metrics_a = make_metrics_df("A -- RFM only", {
        "K-Means"       : score_labels(X_a, labels_km_a),
        "DBSCAN"        : score_labels(X_a, labels_db_a),
        "Agglomerative" : score_labels(X_a, labels_agg_a),
    })
    print("=== Experiment A -- Metrics ===")
    print(metrics_a.to_string(index=False))
    return (metrics_a,)


@app.cell
def _(
    X_a,
    labels_agg_a,
    labels_db_a,
    labels_km_a,
    metrics_a,
    plot_pca,
    plot_umap,
):
    _best_a = metrics_a.loc[metrics_a["silhouette"].idxmax(), "algorithm"]
    _lmap_a = {"K-Means": labels_km_a, "DBSCAN": labels_db_a,
               "Agglomerative": labels_agg_a}
    _L_a    = _lmap_a[_best_a]
    fig_pca_a  = plot_pca( X_a, _L_a, f"Experiment A -- PCA  (best: {_best_a})")
    fig_umap_a = plot_umap(X_a, _L_a, f"Experiment A -- UMAP (best: {_best_a})")
    return


@app.cell
def _(KLAVIYO_FEATURES, RFM_FEATURES, df_enriched, prep_experiment):
    _feat_b = RFM_FEATURES + KLAVIYO_FEATURES
    X_b, ids_b, _dropped_b = prep_experiment(df_enriched, _feat_b)
    print(f"=== Experiment B -- RFM + Klaviyo ===")
    print(f"  Features : {_feat_b}")
    print(f"  Customers: {len(ids_b):,}  (dropped {_dropped_b:,} NaN rows -- "
          f"{_dropped_b/len(df_enriched)*100:.1f}% of base)")
    return X_b, ids_b


@app.cell
def _(K_RANGE, X_b, run_agglomerative, run_dbscan, run_kmeans):
    labels_km_b, best_k_b, _wcss_b, _sil_b = run_kmeans(X_b, K_RANGE)
    labels_db_b, epsilon_b = run_dbscan(X_b)
    labels_agg_b = run_agglomerative(X_b, best_k_b)
    print(f"K-Means     : K={best_k_b}")
    print(f"DBSCAN      : epsilon={epsilon_b:.4f}  "
          f"clusters={(len(set(labels_db_b)) - (1 if -1 in labels_db_b else 0))}")
    print(f"Agglomerative: K={best_k_b}")
    return labels_agg_b, labels_db_b, labels_km_b


@app.cell
def _(
    X_b,
    labels_agg_b,
    labels_db_b,
    labels_km_b,
    make_metrics_df,
    score_labels,
):
    metrics_b = make_metrics_df("B -- RFM + Klaviyo", {
        "K-Means"       : score_labels(X_b, labels_km_b),
        "DBSCAN"        : score_labels(X_b, labels_db_b),
        "Agglomerative" : score_labels(X_b, labels_agg_b),
    })
    print("=== Experiment B -- Metrics ===")
    print(metrics_b.to_string(index=False))
    return (metrics_b,)


@app.cell
def _(
    X_b,
    labels_agg_b,
    labels_db_b,
    labels_km_b,
    metrics_b,
    plot_pca,
    plot_umap,
):
    _best_b = metrics_b.loc[metrics_b["silhouette"].idxmax(), "algorithm"]
    _lmap_b = {"K-Means": labels_km_b, "DBSCAN": labels_db_b,
               "Agglomerative": labels_agg_b}
    _L_b    = _lmap_b[_best_b]
    fig_pca_b  = plot_pca( X_b, _L_b, f"Experiment B -- PCA  (best: {_best_b})")
    fig_umap_b = plot_umap(X_b, _L_b, f"Experiment B -- UMAP (best: {_best_b})")
    return


@app.cell
def _(
    GA4_FEATURES,
    KLAVIYO_FEATURES,
    RFM_FEATURES,
    df_enriched,
    prep_experiment,
):
    _feat_c = RFM_FEATURES + KLAVIYO_FEATURES + GA4_FEATURES
    X_c, ids_c, _dropped_c = prep_experiment(df_enriched, _feat_c)
    print(f"=== Experiment C -- RFM + Klaviyo + GA4 ===")
    print(f"  Features : {_feat_c}")
    print(f"  Customers: {len(ids_c):,}  (dropped {_dropped_c:,} NaN rows -- "
          f"{_dropped_c/len(df_enriched)*100:.1f}% of base)")
    if len(ids_c) < 100:
        print("  WARNING: Very small N -- clustering results will be unreliable")
    return X_c, ids_c


@app.cell
def _(K_RANGE, X_c, run_agglomerative, run_dbscan, run_kmeans):
    labels_km_c, best_k_c, _wcss_c, _sil_c = run_kmeans(X_c, K_RANGE)
    labels_db_c, epsilon_c = run_dbscan(X_c)
    labels_agg_c = run_agglomerative(X_c, best_k_c)
    print(f"K-Means     : K={best_k_c}")
    print(f"DBSCAN      : epsilon={epsilon_c:.4f}  "
          f"clusters={(len(set(labels_db_c)) - (1 if -1 in labels_db_c else 0))}")
    print(f"Agglomerative: K={best_k_c}")
    return labels_agg_c, labels_db_c, labels_km_c


@app.cell
def _(
    X_c,
    labels_agg_c,
    labels_db_c,
    labels_km_c,
    make_metrics_df,
    score_labels,
):
    metrics_c = make_metrics_df("C -- RFM + Klaviyo + GA4", {
        "K-Means"       : score_labels(X_c, labels_km_c),
        "DBSCAN"        : score_labels(X_c, labels_db_c),
        "Agglomerative" : score_labels(X_c, labels_agg_c),
    })
    print("=== Experiment C -- Metrics ===")
    print(metrics_c.to_string(index=False))
    return (metrics_c,)


@app.cell
def _(
    X_c,
    labels_agg_c,
    labels_db_c,
    labels_km_c,
    metrics_c,
    plot_pca,
    plot_umap,
):
    _best_c = metrics_c.loc[metrics_c["silhouette"].idxmax(), "algorithm"]
    _lmap_c = {"K-Means": labels_km_c, "DBSCAN": labels_db_c,
               "Agglomerative": labels_agg_c}
    _L_c    = _lmap_c[_best_c]
    fig_pca_c  = plot_pca( X_c, _L_c, f"Experiment C -- PCA  (best: {_best_c})")
    fig_umap_c = plot_umap(X_c, _L_c, f"Experiment C -- UMAP (best: {_best_c})")
    return


@app.cell
def _(ids_a, ids_b, ids_c, metrics_a, metrics_b, metrics_c, pd):
    # Add customer_n to each experiment metrics
    _ma = metrics_a.copy(); _ma["customer_n"] = len(ids_a)
    _mb = metrics_b.copy(); _mb["customer_n"] = len(ids_b)
    _mc = metrics_c.copy(); _mc["customer_n"] = len(ids_c)

    comparison = pd.concat([_ma, _mb, _mc], ignore_index=True)
    comparison = comparison[[
        "experiment", "algorithm", "silhouette",
        "calinski_harabasz", "davies_bouldin", "n_clusters",
        "noise_pct", "customer_n",
    ]]
    comparison = comparison.round({"silhouette": 4, "calinski_harabasz": 1,
                                   "davies_bouldin": 4, "noise_pct": 1})

    print("Cross-Experiment Clustering Comparison")
    print("=" * 70)
    print(comparison.to_string(index=False))

    print("\n-- Best per metric --")
    print(f"  Highest silhouette       : {comparison.loc[comparison['silhouette'].idxmax(), ['experiment','algorithm','silhouette']].to_dict()}")
    print(f"  Highest calinski-harabasz: {comparison.loc[comparison['calinski_harabasz'].idxmax(), ['experiment','algorithm','calinski_harabasz']].to_dict()}")
    print(f"  Lowest davies-bouldin    : {comparison.loc[comparison['davies_bouldin'].idxmin(), ['experiment','algorithm','davies_bouldin']].to_dict()}")

    comparison
    return


@app.cell
def _(
    GA4_FEATURES,
    KLAVIYO_FEATURES,
    RFM_FEATURES,
    X_a,
    X_b,
    X_c,
    ids_a,
    ids_b,
    ids_c,
    labels_km_a,
    labels_km_b,
    labels_km_c,
    metrics_a,
    metrics_b,
    metrics_c,
    np,
    pd,
):
    # ── Pick best experiment by K-Means silhouette ─────────────────────────────
    _all_km = pd.concat([
        metrics_a[metrics_a["algorithm"] == "K-Means"],
        metrics_b[metrics_b["algorithm"] == "K-Means"],
        metrics_c[metrics_c["algorithm"] == "K-Means"],
    ], ignore_index=True)
    if _all_km["silhouette"].isna().all():
        raise ValueError("All K-Means runs produced NaN silhouette — cannot select best experiment")
    _best_row = _all_km.loc[_all_km["silhouette"].idxmax()]
    best_exp_label = str(_best_row["experiment"])   # e.g. "B -- RFM + Klaviyo"

    _exp_map = {
        "A -- RFM only"             : (X_a, labels_km_a, ids_a, RFM_FEATURES),
        "B -- RFM + Klaviyo"        : (X_b, labels_km_b, ids_b, RFM_FEATURES + KLAVIYO_FEATURES),
        "C -- RFM + Klaviyo + GA4"  : (X_c, labels_km_c, ids_c, RFM_FEATURES + KLAVIYO_FEATURES + GA4_FEATURES),
    }
    X_best, labels_best, ids_best, feat_best = _exp_map[best_exp_label]

    # ── Compute centroid means in scaled space ─────────────────────────────────
    _df_labeled = pd.DataFrame(X_best, columns=feat_best)
    _df_labeled["cluster_id"] = labels_best
    _centroids = _df_labeled.groupby("cluster_id")[feat_best].mean()

    # ── Rank clusters: lower recency = more recent (rank 1); higher monetary = rank 1 ──
    _rec_rank = _centroids["recency_days"].rank(ascending=True,  method="first").astype(int)
    _mon_rank = _centroids["monetary"].rank(   ascending=False, method="first").astype(int)
    _combined = _rec_rank + _mon_rank
    _sorted_ids = _combined.sort_values().index.tolist()
    K_best = len(_sorted_ids)

    # ── Assign names ───────────────────────────────────────────────────────────
    _names: dict = {}
    _used: set = set()
    for _i, _cid in enumerate(_sorted_ids):
        _is_worst_rec  = _rec_rank[_cid] == K_best
        _is_best_rec   = _rec_rank[_cid] == 1
        _is_worst_mon  = _mon_rank[_cid] == K_best

        if _i == 0:
            _name = "Champions"
        elif _i == K_best - 1:
            _name = "Hibernating"
        elif _is_worst_rec and not _is_worst_mon and "At Risk" not in _used:
            _name = "At Risk"
        elif _is_best_rec and not _is_worst_mon and "Promising" not in _used:
            _name = "Promising"
        else:
            _name = "Loyal"
        _names[_cid] = _name
        _used.add(_name)

    cluster_names_best = _names   # {cluster_id (int): segment_name (str)}

    # ── Print centroid table ───────────────────────────────────────────────────
    print(f"\n=== Centroid Naming — Best Experiment: {best_exp_label} (K={K_best}) ===")
    _display = _centroids[["recency_days", "monetary"]].copy()
    _display = _display.rename(columns={"recency_days": "recency_days_scaled", "monetary": "monetary_scaled"})
    _display["segment"]       = pd.Series(_names)
    _display["recency_rank"]  = _rec_rank
    _display["monetary_rank"] = _mon_rank
    print(_display.to_string())

    print("\n=== Segment Distribution ===")
    _seg_series = pd.Series(labels_best).map(_names)
    _total = len(labels_best)
    for _seg, _n in _seg_series.value_counts().items():
        print(f"  {_seg:<20} {_n:>7,}  ({_n / _total:.1%})")

    return cluster_names_best, ids_best, labels_best, best_exp_label


@app.cell
def _(CACHE_DIR, DATA_SOURCE, best_exp_label, cluster_names_best, ids_best, labels_best, pd):
    _df_out = pd.DataFrame({
        "customer_id": ids_best,
        "cluster_id" : labels_best,
        "segment"    : pd.Series(labels_best).map(cluster_names_best).values,
    })

    if DATA_SOURCE in ("parquet", "api"):
        _path = CACHE_DIR / "cluster_assignments.parquet"
        _df_out.to_parquet(_path, index=False)
        print(f"Saved -> cluster_assignments.parquet  ({len(_df_out):,} rows, experiment: {best_exp_label})")
    else:
        print("Skipping save — DATA_SOURCE is 'bigquery'")

    cluster_assignments = _df_out
    return (cluster_assignments,)


if __name__ == "__main__":
    app.run()
