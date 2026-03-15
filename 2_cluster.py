"""
Cluster analysis on extracted Cabernet Sauvignon tasting features.

One-hot encodes ordinals, standardizes, runs K-Means with diagnostic
plots (elbow + silhouette) to select k, then profiles clusters with
feature means and distinguishing vocabulary from review text.
"""

#----------------------------------------------------------
# EXTERNAL LIBRARIES
#----------------------------------------------------------
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from rich.console import Console
from rich.table import Table
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler

#----------------------------------------------------------
# SETUP
#----------------------------------------------------------
console = Console()
WINE_PATH = "data/wine_data.parquet"
FEAT_PATH = "data/wine_features.parquet"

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
# DATA LOADING & ENCODING
#----------------------------------------------------------

def load_data() -> pd.DataFrame:
    wine = pd.read_parquet(WINE_PATH)
    feat = pd.read_parquet(FEAT_PATH)
    return wine.merge(feat, on="id", how="inner")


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


#----------------------------------------------------------
# DIAGNOSTICS
#----------------------------------------------------------

def run_diagnostics(X_scaled: np.ndarray) -> int:
    """Run elbow + silhouette analysis, save plot, return suggested k."""
    inertias = []
    silhouettes = []

    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    # Print results
    table = Table(title="K-Means Diagnostics")
    table.add_column("k", style="cyan", justify="right")
    table.add_column("Inertia", justify="right")
    table.add_column("Silhouette", justify="right")
    table.add_column("Δ Inertia", justify="right")

    for i, k in enumerate(K_RANGE):
        delta = ""
        if i > 0:
            pct_drop = (inertias[i - 1] - inertias[i]) / inertias[i - 1]
            delta = f"{pct_drop:.1%}"
        table.add_row(str(k), f"{inertias[i]:.0f}", f"{silhouettes[i]:.3f}", delta)
    console.print(table)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot(list(K_RANGE), inertias, "o-", color="#2563eb", linewidth=2, markersize=6)
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.set_title("Elbow Plot")
    ax.set_xticks(list(K_RANGE))

    ax = axes[1]
    ax.plot(list(K_RANGE), silhouettes, "o-", color="#dc2626", linewidth=2, markersize=6)
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Mean Silhouette Score")
    ax.set_title("Silhouette Score")
    ax.set_xticks(list(K_RANGE))

    fig.suptitle("K-Means Cluster Diagnostics", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = "data/kmeans_diagnostics.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    console.print(f"Saved diagnostics plot to {out_path}", style="bold green")

    # Suggest k: highest silhouette
    best_k = list(K_RANGE)[np.argmax(silhouettes)]
    console.print(f"Suggested k (max silhouette): {best_k}", style="bold yellow")
    return best_k


def plot_silhouette_detail(X_scaled: np.ndarray, labels: np.ndarray, k: int):
    """Per-cluster silhouette plot for the selected k."""
    sample_scores = silhouette_samples(X_scaled, labels)
    mean_score = silhouette_score(X_scaled, labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    y_lower = 10

    for c in range(k):
        cluster_scores = sample_scores[labels == c]
        cluster_scores.sort()
        n = len(cluster_scores)
        y_upper = y_lower + n

        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0, cluster_scores,
            alpha=0.7,
        )
        ax.text(-0.05, y_lower + 0.5 * n, f"C{c}", fontsize=10, fontweight="bold")
        y_lower = y_upper + 10

    ax.axvline(mean_score, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean_score:.3f}")
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Samples (sorted within cluster)")
    ax.set_title(f"Silhouette Plot (k={k})", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_yticks([])

    fig.tight_layout()
    out_path = "data/silhouette_detail.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    console.print(f"Saved silhouette detail to {out_path}", style="bold green")


#----------------------------------------------------------
# CLUSTERING
#----------------------------------------------------------

def run_kmeans(X_scaled: np.ndarray, k: int) -> np.ndarray:
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    console.print(f"K-Means k={k}  |  Silhouette={sil:.3f}", style="bold")
    return labels


#----------------------------------------------------------
# CLUSTER PROFILING
#----------------------------------------------------------

def profile_clusters(df: pd.DataFrame, encoded: pd.DataFrame, labels: np.ndarray):
    """Print feature profiles and metadata for each cluster."""
    df = df.copy()
    df["cluster"] = labels
    k = len(set(labels))

    # Feature profile table
    feature_cols = encoded.columns.tolist()
    table = Table(title="Cluster Feature Profiles (mean)")
    table.add_column("Feature", style="cyan")
    table.add_column("Overall", justify="right", style="dim")
    for c in range(k):
        n = (labels == c).sum()
        table.add_column(f"C{c} (n={n})", justify="right")

    for col in feature_cols:
        overall = encoded[col].mean()
        row = [col, f"{overall:.2f}"]
        for c in range(k):
            val = encoded.loc[labels == c, col].mean()
            if abs(val - overall) > 0.15:
                row.append(f"[bold]{val:.2f}[/bold]")
            else:
                row.append(f"{val:.2f}")
        table.add_row(*row)

    console.print(table)

    # Metadata profile
    meta_table = Table(title="Cluster Metadata")
    meta_table.add_column("Metric", style="cyan")
    meta_table.add_column("Overall", justify="right", style="dim")
    for c in range(k):
        meta_table.add_column(f"C{c}", justify="right")

    for metric, col, agg, fmt in [
        ("Median price", "price", "median", "${:.0f}"),
        ("Mean points", "points", "mean", "{:.1f}"),
        ("Elegance %", "elegance_restraint", "mean", "{:.0%}"),
    ]:
        overall_val = df[col].median() if agg == "median" else df[col].mean()
        row = [metric, fmt.format(overall_val)]
        for c in range(k):
            sub = df[df["cluster"] == c]
            val = sub[col].median() if agg == "median" else sub[col].mean()
            row.append(fmt.format(val))
        meta_table.add_row(*row)

    # Top regions per cluster
    meta_table.add_section()
    for c in range(k):
        sub = df[df["cluster"] == c]
        top_regions = sub["region_1"].value_counts().head(3)
        regions_str = ", ".join(f"{r} ({n})" for r, n in top_regions.items())
        cols = [""] * k
        cols[c] = regions_str
        meta_table.add_row(f"C{c} top regions", "", *cols)

    console.print(meta_table)

#----------------------------------------------------------
# MAIN
#----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=None, help="Override cluster count (skip diagnostics selection)")
    args = parser.parse_args()

    df = load_data()
    console.print(f"Loaded {len(df)} reviews", style="bold green")

    # Encode and scale
    encoded = encode_features(df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(encoded)
    console.print(f"Encoded features: {encoded.shape[1]} columns", style="bold green")

    # Diagnostics
    suggested_k = run_diagnostics(X_scaled)
    k = args.k if args.k is not None else suggested_k
    if args.k is not None:
        console.print(f"Using user-specified k={k}", style="bold yellow")

    # Cluster
    labels = run_kmeans(X_scaled, k)

    # Silhouette detail
    plot_silhouette_detail(X_scaled, labels, k)

    # Profile
    profile_clusters(df, encoded, labels)

    # UMAP - creating a 2D embedding of the clusters for visualization (after naming clusters)
    reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, metric="euclidean", random_state=42)
    embedding = reducer.fit_transform(X_scaled)

    # Save results
    df["cluster"] = labels
    df["umap_x"] = embedding[:, 0]
    df["umap_y"] = embedding[:, 1]
    out = df[["id", "cluster", "umap_x", "umap_y"]]
    out.to_parquet("data/cluster_results.parquet", index=False)
    console.print(f"\nSaved cluster results to {'data/cluster_results.parquet'}", style="bold green")


if __name__ == "__main__":
    main()
