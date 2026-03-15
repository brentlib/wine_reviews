"""
UMAP visualization of Cabernet Sauvignon style clusters.

Reads pre-computed cluster results (with UMAP coordinates) and cluster names,
then produces a scatter plot with named clusters in the legend.
"""

#----------------------------------------------------------
# EXTERNAL LIBRARIES
#----------------------------------------------------------
import json
import os
import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console

#----------------------------------------------------------
# SETUP
#----------------------------------------------------------
console = Console()

PALETTE = [
    "#e63946", "#457b9d", "#2a9d8f", "#e9c46a",
    "#7b2d8e", "#f4722b", "#264653", "#d62828",
]

#----------------------------------------------------------
# HELPERS
#----------------------------------------------------------

def load_cluster_names() -> dict:
    names_path = "data/cluster_names.json"
    if os.path.exists(names_path):
        with open(names_path) as f:
            return json.load(f)
    return {}


#----------------------------------------------------------
# MAIN
#----------------------------------------------------------

def main():
    results = pd.read_parquet("data/cluster_results.parquet")
    cluster_names = load_cluster_names()

    labels = results["cluster"].values
    embedding = results[["umap_x", "umap_y"]].values
    k = len(set(labels))

    console.print(f"Loaded {len(results)} reviews, {k} clusters", style="bold green")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = PALETTE[:k]

    for c in range(k):
        mask = labels == c
        name = cluster_names.get(str(c), {}).get("name", f"C{c}")
        label = f"{name} (n={mask.sum()})"
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=colors[c], label=label,
            s=18, alpha=0.7, edgecolors="white", linewidths=0.3,
        )

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("California Cabernet Sauvignon - Style Clusters", fontweight="bold")
    ax.legend(loc="best", markerscale=3, fontsize=9)

    fig.tight_layout()
    out_path = "data/umap_clusters.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    console.print(f"Saved UMAP plot to {out_path}", style="bold green")


if __name__ == "__main__":
    main()
