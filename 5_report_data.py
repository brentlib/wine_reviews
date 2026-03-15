"""
Generate computed data for the README report.

Reads wine data, extracted features, cluster results, and cluster names,
then writes a single JSON file with feature distributions, K-Means
diagnostics, and per-cluster profiles including prototypical reviews.
"""

#----------------------------------------------------------
# EXTERNAL LIBRARIES
#----------------------------------------------------------
import json
import numpy as np
import pandas as pd
from rich.console import Console
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

#----------------------------------------------------------
# SETUP
#----------------------------------------------------------
console = Console()

BOOL_FEATURES = [
    "red_fruit", "black_fruit", "dried_baked_fruit",
    "herbal", "earthy", "savory_meaty", "floral",
    "oak_heavy", "baking_spice", "acidity_notable",
    "body_full", "elegance_restraint",
]

ORDINAL_FEATURES = {
    "fruit_ripeness": ["low", "moderate", "high"],
    "tannin_grip": ["soft", "moderate", "firm"],
}

K_RANGE = range(2, 11)

#----------------------------------------------------------
# HELPERS
#----------------------------------------------------------

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot ordinals, keep booleans as 0/1."""
    encoded = pd.DataFrame(index=df.index)
    for col in BOOL_FEATURES:
        encoded[col] = df[col].astype(int)
    for col, levels in ORDINAL_FEATURES.items():
        dummies = pd.get_dummies(df[col], prefix=col)
        for level in levels:
            dummy_col = f"{col}_{level}"
            encoded[dummy_col] = dummies[dummy_col].astype(int) if dummy_col in dummies.columns else 0
    return encoded


def find_distinctive_reviews(
    encoded: pd.DataFrame,
    labels: np.ndarray,
    n: int = 3,
) -> dict[int, list[int]]:
    """Return indices of the n reviews that best exhibit each cluster's
    distinctive features (highest dot product with the cluster-vs-overall
    delta vector), rather than the most average wines near the centroid."""
    scaler = StandardScaler()
    X = scaler.fit_transform(encoded)
    overall_mean = X.mean(axis=0)

    k = len(set(labels))
    prototypes = {}
    for c in range(k):
        mask = labels == c
        cluster_X = X[mask]
        cluster_mean = cluster_X.mean(axis=0)
        delta = cluster_mean - overall_mean
        scores = cluster_X @ delta
        cluster_indices = np.where(mask)[0]
        n_actual = min(n, mask.sum())
        best = cluster_indices[np.argsort(scores)[-n_actual:][::-1]]
        prototypes[c] = best.tolist()
    return prototypes


def compute_feature_distributions(feat: pd.DataFrame) -> list[dict]:
    """Count and prevalence for each feature, sorted by prevalence desc."""
    n = len(feat)
    rows = []
    for col in BOOL_FEATURES:
        count = int(feat[col].sum())
        rows.append({"feature": col, "count": count, "prevalence": round(count / n, 4)})
    for col, levels in ORDINAL_FEATURES.items():
        for level in levels:
            count = int((feat[col] == level).sum())
            rows.append({"feature": f"{col}: {level}", "count": count, "prevalence": round(count / n, 4)})
    rows.sort(key=lambda r: r["count"], reverse=True)
    return rows


def compute_kmeans_diagnostics(X_scaled: np.ndarray) -> list[dict]:
    """Run KMeans for k=2..10, return inertia, silhouette, and delta."""
    rows = []
    prev_inertia = None
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertia = float(km.inertia_)
        sil = float(silhouette_score(X_scaled, labels))
        drop = None
        if prev_inertia is not None:
            drop = round((prev_inertia - inertia) / prev_inertia, 3)
        rows.append({
            "k": k,
            "inertia": round(inertia),
            "silhouette": round(sil, 3),
            "inertia_drop_pct": drop,
        })
        prev_inertia = inertia
    return rows


def compute_cluster_profiles(
    df: pd.DataFrame,
    encoded: pd.DataFrame,
    labels: np.ndarray,
    cluster_names: dict,
) -> list[dict]:
    """Build per-cluster profile with features, metadata, and reviews."""
    k = len(set(labels))
    prototypes = find_distinctive_reviews(encoded, labels, n=3)
    overall_means = {col: float(encoded[col].mean()) for col in encoded.columns}

    clusters = []
    for c in range(k):
        mask = labels == c
        sub = df[mask]
        name_info = cluster_names.get(str(c), {})

        # Feature profile
        cluster_means = encoded[mask].mean()
        feature_profiles = []
        for col in encoded.columns:
            cm = round(float(cluster_means[col]), 4)
            om = round(overall_means[col], 4)
            feature_profiles.append({
                "feature": col,
                "cluster_mean": cm,
                "overall_mean": om,
                "delta": round(cm - om, 4),
            })

        # Top regions by lift (cluster share / overall share), min 3 wines
        overall_region_shares = df["region_1"].value_counts(normalize=True)
        cluster_region_counts = sub["region_1"].value_counts()
        cluster_size = int(mask.sum())
        regions = []
        for region, count in cluster_region_counts.items():
            if count < 5:
                continue
            cluster_share = count / cluster_size
            overall_share = overall_region_shares[region]
            lift = cluster_share / overall_share
            regions.append({
                "region": region,
                "count": int(count),
                "lift": round(float(lift), 2),
            })
        regions.sort(key=lambda r: r["lift"], reverse=True)
        regions = regions[:5]

        # Prototypical reviews
        reviews = []
        for idx in prototypes[c]:
            row = df.iloc[idx]
            reviews.append({
                "title": row["title"],
                "points": int(row["points"]),
                "price": float(row["price"]),
                "region_1": row["region_1"],
                "description": row["description"],
            })

        clusters.append({
            "cluster_id": c,
            "name": name_info.get("name", f"C{c}"),
            "description": name_info.get("description", ""),
            "n": int(mask.sum()),
            "median_price": float(sub["price"].median()),
            "mean_points": round(float(sub["points"].mean()), 1),
            "feature_profiles": feature_profiles,
            "top_regions": regions,
            "prototypical_reviews": reviews,
        })

    return clusters


#----------------------------------------------------------
# MAIN
#----------------------------------------------------------

def main():
    # Load data
    wine = pd.read_parquet("data/wine_data.parquet")
    feat = pd.read_parquet("data/wine_features.parquet")
    results = pd.read_parquet("data/cluster_results.parquet")
    with open("data/cluster_names.json") as f:
        cluster_names = json.load(f)

    df = wine.merge(feat, on="id", how="inner")
    df = df.merge(results[["id", "cluster"]], on="id", how="inner")
    labels = df["cluster"].values
    k = len(set(labels))

    console.print(f"Loaded {len(df)} reviews, {k} clusters", style="bold green")

    # Encode and scale
    encoded = encode_features(df)
    X_scaled = StandardScaler().fit_transform(encoded)

    # Compute sections
    console.print("Computing feature distributions...", style="dim")
    feat_dist = compute_feature_distributions(feat)

    console.print("Computing K-Means diagnostics (k=2..10)...", style="dim")
    diagnostics = compute_kmeans_diagnostics(X_scaled)

    console.print("Computing cluster profiles...", style="dim")
    clusters = compute_cluster_profiles(df, encoded, labels, cluster_names)

    # Assemble report
    report = {
        "n_wines": len(df),
        "k": k,
        "feature_distributions": feat_dist,
        "kmeans_diagnostics": diagnostics,
        "clusters": clusters,
    }

    out_path = "data/report_data.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    console.print(f"Saved report data to {out_path}", style="bold green")

    # Summary
    for c in clusters:
        console.print(f"  C{c['cluster_id']} (n={c['n']:>4}): {c['name']}")


if __name__ == "__main__":
    main()
