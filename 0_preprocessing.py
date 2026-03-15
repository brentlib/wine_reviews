"""
Filter WineEnthusiast dataset to Virginie Boone's California Cabernet Sauvignon reviews.
"""

#----------------------------------------------------------
# EXTERNAL LIBRARIES
#----------------------------------------------------------
import pandas as pd
from rich.console import Console

#----------------------------------------------------------
# SETUP
#----------------------------------------------------------
console = Console()
INPUT_PATH = "data/winemag-data-2017-2020.csv"
OUTPUT_PATH = "data/wine_data.parquet"

# ---------------------------------------------------------------
# Load
# ---------------------------------------------------------------
full_data = pd.read_csv(INPUT_PATH)
console.print(f"Loaded {len(full_data)} rows", style="bold green")

# ---------------------------------------------------------------
# Filter: Virginie Boone, Cabernet Sauvignon, California
# ---------------------------------------------------------------
df = full_data[
    (full_data["taster_name"] == "Virginie Boone")
    & (full_data["variety"] == "Cabernet Sauvignon")
    & (full_data["province"] == "California")
].reset_index(drop=True)

console.print(f"After filtering (VB, Cab Sauv, CA): {len(df)} rows", style="bold green")

# ---------------------------------------------------------------
# Quality/price gate
# ---------------------------------------------------------------
df = df[
    (df["points"] >= 85) 
    & (df["price"] >= 25) 
    & (df["price"] <= 100)
].reset_index(drop=True)
console.print(f"After quality/price gate (85+ pts, $25-$100): {len(df)} rows", style="bold green")

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
console.print(f"\nPrice: ${df['price'].min():.0f} - ${df['price'].max():.0f}, median ${df['price'].median():.0f}")
console.print(f"Points: {df['points'].min()} - {df['points'].max()}, median {df['points'].median():.0f}")
console.print(f"\nTop regions:")
console.print(df["region_1"].value_counts().head(15).to_string())

# ---------------------------------------------------------------
# Save
# ---------------------------------------------------------------
df["id"] = df.index
df = df[["id", *[c for c in df.columns if c != "id"]]] # puts id first

df.to_parquet(OUTPUT_PATH, index=False)
console.print(f"\nSaved {len(df)} rows to {OUTPUT_PATH}", style="bold green")
