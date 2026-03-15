"""
Name clusters using an LLM based on feature profiles and prototypical reviews.

Reads cluster results, feature data, and wine reviews, then asks the LLM
to generate a short evocative name + description for each cluster.
"""

#----------------------------------------------------------
# EXTERNAL LIBRARIES
#----------------------------------------------------------
import argparse
import json
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.preprocessing import StandardScaler

#----------------------------------------------------------
# SETUP
#----------------------------------------------------------
from openai_caller import call_openai, make_json_schema_format

console = Console()

MODEL = "gpt-5.4"
REASONING_EFFORT = "medium"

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

#----------------------------------------------------------
# NAMING SCHEMA
#----------------------------------------------------------
NAMING_SCHEMA = {
    "type": "object",
    "required": ["name", "description"],
    "properties": {
        "name": {
            "type": "string",
            "description": "A short evocative name for this wine style cluster (2-4 words, no quotes).",
        },
        "description": {
            "type": "string",
            "description": "One sentence describing the defining characteristics of this cluster.",
        },
    },
}

SYSTEM_PROMPT = """
--- ROLE ---
You are a wine expert and data analyst specializing in wine style taxonomy.

--- BACKGROUND ---
We ran a K-Means cluster analysis on ~1,200 California Cabernet Sauvignon reviews, all
written by the same professional critic (Virginie Boone, Wine Enthusiast). Structured
tasting features were extracted from review text via LLM, then used to cluster wines
into style archetypes. Your job is to name each cluster.

--- TASK ---
You will receive a feature profile (mean values for each tasting feature, with
notable deviations marked) and prototypical reviews (the wines closest to the
cluster centroid in feature space).

Name the cluster with a short, catchy label (2-4 words) and write one sentence
describing its defining character.

Rules:
- Names must be SHORT and CATCHY — think wine-bar chalkboard, not academic paper.
- Ground names in the actual features and review language, not generic marketing.
- Each name should be instantly distinguishable from the others.
- The description should highlight what makes this cluster different from the rest.
- Base your judgment on the feature profile AND the review language together.
- Names should be accessible to a general audience. Avoid wine jargon that only
  insiders would understand (e.g. don't use "grip" for tannins, "structure" as
  shorthand, or other tasting-note terms that read as insider language). Favor
  concrete, evocative imagery over technical wine vocabulary.
"""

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


def find_prototypical_reviews(
    encoded: pd.DataFrame,
    labels: np.ndarray,
    n: int = 3,
) -> dict[int, list[int]]:
    """Return indices of the n reviews closest to each cluster centroid."""
    scaler = StandardScaler()
    X = scaler.fit_transform(encoded)

    k = len(set(labels))
    prototypes = {}
    for c in range(k):
        mask = labels == c
        cluster_X = X[mask]
        centroid = cluster_X.mean(axis=0)
        dists = np.linalg.norm(cluster_X - centroid, axis=1)
        cluster_indices = np.where(mask)[0]
        n_actual = min(n, mask.sum())
        closest = cluster_indices[np.argsort(dists)[:n_actual]]
        prototypes[c] = closest.tolist()
    return prototypes


def build_feature_profile(encoded: pd.DataFrame, labels: np.ndarray, cluster: int) -> str:
    """Format mean feature values for a cluster as readable text."""
    mask = labels == cluster
    means = encoded.loc[mask].mean()
    overall = encoded.mean()

    lines = []
    for col in encoded.columns:
        val = means[col]
        ov = overall[col]
        marker = " ***" if abs(val - ov) > 0.15 else ""
        lines.append(f"  {col}: {val:.2f} (overall: {ov:.2f}){marker}")

    return "\n".join(lines)


def name_cluster(
    cluster: int,
    profile_text: str,
    reviews: list[str],
    text_fmt: dict,
    existing_names: list[str] | None = None,
) -> dict:
    """Ask the LLM to name a single cluster."""
    review_block = "\n\n---\n\n".join(
        f"Review {i+1}:\n{r}" for i, r in enumerate(reviews)
    )

    existing_block = ""
    if existing_names:
        names_list = "\n".join(f"  - {n}" for n in existing_names)
        existing_block = f"""
ALREADY-ASSIGNED CLUSTER NAMES (do NOT duplicate or closely echo these):
{names_list}

Look closely at the feature profile to find what distinguishes this cluster
from those already named. Focus on the differences, not the similarities.
"""

    user_msg = f"""\
Cluster {cluster} ({len(reviews)} prototypical reviews shown)
{existing_block}
FEATURE PROFILE (*** = notably different from overall):
{profile_text}

PROTOTYPICAL REVIEWS:
{review_block}
"""

    raw = call_openai(
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        model=MODEL,
        text=text_fmt,
        temperature=None,
        max_output_tokens=5000,
        reasoning_effort=REASONING_EFFORT,
    )
    return json.loads(raw)


#----------------------------------------------------------
# MAIN
#----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-reviews", type=int, default=100, help="Prototypical reviews per cluster (capped at cluster size)")
    args = parser.parse_args()

    # Load data
    wine = pd.read_parquet("data/wine_data.parquet")
    feat = pd.read_parquet("data/wine_features.parquet")
    results = pd.read_parquet("data/cluster_results.parquet")

    df = wine.merge(feat, on="id", how="inner")
    df = df.merge(results[["id", "cluster"]], on="id", how="inner")
    labels = df["cluster"].values

    encoded = encode_features(df)
    text_fmt = make_json_schema_format("cluster_name", NAMING_SCHEMA)

    # Find prototypical reviews
    prototypes = find_prototypical_reviews(encoded, labels, n=args.n_reviews)

    k = len(set(labels))
    for c in range(k):
        console.print(f"  C{c}: {len(prototypes[c])} reviews", style="dim")
    console.print()

    cluster_names = {}
    for c in range(k):
        profile_text = build_feature_profile(encoded, labels, c)
        review_indices = prototypes[c]
        reviews = [df.iloc[i]["description"] for i in review_indices]

        existing = [cluster_names[str(i)]["name"] for i in range(c)]
        result = name_cluster(c, profile_text, reviews, text_fmt, existing_names=existing)
        cluster_names[str(c)] = result
        console.print(f"  C{c}: [bold]{result['name']}[/bold] — {result['description']}")

    # Save
    out_path = "data/cluster_names.json"
    with open(out_path, "w") as f:
        json.dump(cluster_names, f, indent=2)
    console.print(f"\nSaved cluster names to {out_path}", style="bold green")

    # Summary table
    table = Table(title="Cluster Names")
    table.add_column("Cluster", style="cyan", justify="right")
    table.add_column("Name", style="bold")
    table.add_column("Description")
    table.add_column("n", justify="right")
    for c in range(k):
        n = (labels == c).sum()
        table.add_row(str(c), cluster_names[str(c)]["name"], cluster_names[str(c)]["description"], str(n))
    console.print(table)


if __name__ == "__main__":
    main()
