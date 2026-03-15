"""
Extract structured tasting features from Cabernet Sauvignon reviews. Calls OpenAI for coding.
"""

#----------------------------------------------------------
# EXTERNAL LIBRARIES
#----------------------------------------------------------
import argparse
import asyncio
import json
import os
import random
import pandas as pd
from openai import APIStatusError, RateLimitError
from rich.console import Console

#----------------------------------------------------------
# SETUP
#----------------------------------------------------------
from openai_caller import call_openai_async, make_json_schema_format

console = Console()

# ---------------------------------------------------------------
# Extraction config
# ---------------------------------------------------------------
MODEL = "gpt-5-mini"
REASONING_EFFORT = "medium"
MAX_OUTPUT_TOKENS = 3000
CONCURRENCY = 50
MAX_RETRIES = 3
CHECKPOINT_INTERVAL = 100

SCHEMA_PATH = "config/extraction_schema.json"
INPUT_PATH = "data/wine_data.parquet"
OUTPUT_PATH = "data/wine_features.parquet"

SYSTEM_PROMPT = """
--- ROLE ---
Act as a wine tasting expert using the WSET Systematic Approach to Tasting methodology.

--- BACKGROUND ---
We have a dataset of California Cabernet Sauvignon reviews, all written by the same
professional critic (Virginie Boone, Wine Enthusiast). We want to turn this unstructured
text into structured data for style analysis and clustering.

--- TASK ---
Code a red wine review into the structured JSON schema provided. Read and understand the
schema carefully - each field has specific trigger words and thresholds.

Rules:
- Base every judgment strictly on what the review text says.
- Do not infer from region, producer, price, or score — only from the descriptive language.
- For boolean fields: true if the descriptor category is mentioned, false if not.
- For ordinal fields (fruit_ripeness, tannin_grip): map the reviewer's language to the
  closest level using the guidance in the field description.
- Do not let any metadata influence your extraction. Only use the tasting description.

--- OUTPUT FORMAT ---
Output a JSON object conforming to the provided schema.
"""

#----------------------------------------------------------
# HELPERS
#----------------------------------------------------------

def load_schema() -> dict:
    with open(SCHEMA_PATH) as f:
        return json.load(f)


def flatten_features(features: dict, sep: str = "_") -> dict:
    flat = {}
    for key, value in features.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat[f"{key}{sep}{sub_key}"] = sub_value
        else:
            flat[key] = value
    return flat


async def extract_one(
    review: str,
    text_fmt: dict,
    semaphore: asyncio.Semaphore,
) -> dict | None:
    input = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": review},
    ]
    async with semaphore:
        for attempt in range(MAX_RETRIES):
            try:
                raw = await call_openai_async(
                    input,
                    model=MODEL,
                    text=text_fmt,
                    temperature=None,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    reasoning_effort=REASONING_EFFORT,
                )
                return flatten_features(json.loads(raw))
            except RateLimitError:
                delay = min(2 ** attempt + random.random(), 60)
                await asyncio.sleep(delay)
            except APIStatusError as e:
                if e.status_code >= 500:
                    await asyncio.sleep(2 ** attempt + random.random())
                else:
                    console.print(f"  Fatal API error ({e.status_code}): {e.message}", style="red")
                    return None
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2 ** attempt)
                else:
                    console.print(f"  Error after {MAX_RETRIES} attempts: {e}", style="red")
                    return None
        console.print(f"  Rate limited after {MAX_RETRIES} attempts, skipping", style="red")
        return None


def save_checkpoint(rows: list[dict], existing: pd.DataFrame | None) -> None:
    new_df = pd.DataFrame(rows)
    if existing is not None:
        new_df = pd.concat([existing, new_df], ignore_index=True)
    new_df.to_parquet(OUTPUT_PATH, index=False)

#----------------------------------------------------------
# CORE FUNCTION
#----------------------------------------------------------
async def run(args: argparse.Namespace):
    df = pd.read_parquet(INPUT_PATH)
    schema = load_schema()
    text_fmt = make_json_schema_format("wine_features", schema)

    # Resume support
    if os.path.exists(OUTPUT_PATH):
        existing = pd.read_parquet(OUTPUT_PATH)
        done_ids = set(existing["id"])
        console.print(f"Resuming: {len(done_ids)} already extracted", style="yellow")
    else:
        existing = None
        done_ids = set()

    todo = df[~df["id"].isin(done_ids)]
    if args.limit:
        todo = todo.head(args.limit)

    total = len(todo)
    if total == 0:
        console.print("Nothing to extract.", style="yellow")
        return

    console.print(f"Model: {MODEL}  |  Reasoning: {REASONING_EFFORT}  |  Concurrency: {args.concurrency}  |  Max retries: {MAX_RETRIES}", style="bold")
    console.print(f"Schema: {os.path.basename(SCHEMA_PATH)}", style="bold")
    console.print(f"Extracting {total} reviews", style="bold green")

    semaphore = asyncio.Semaphore(args.concurrency)
    ids = todo["id"].tolist()
    descriptions = todo["description"].tolist()

    rows = []

    for chunk_start in range(0, total, CHECKPOINT_INTERVAL):
        chunk_end = min(chunk_start + CHECKPOINT_INTERVAL, total)
        chunk_ids = ids[chunk_start:chunk_end]
        chunk_descs = descriptions[chunk_start:chunk_end]

        tasks = [
            extract_one(desc, text_fmt, semaphore)
            for desc in chunk_descs
        ]
        results = await asyncio.gather(*tasks)

        failed = 0
        for row_id, result in zip(chunk_ids, results):
            if result is None:
                failed += 1
                continue
            result["id"] = row_id
            rows.append(result)

        done = chunk_end
        console.print(
            f"  {done}/{total} done"
            + (f" ({failed} failed in chunk)" if failed else ""),
            style="dim",
        )

        save_checkpoint(rows, existing)

    total_saved = len(rows) + (len(existing) if existing is not None else 0)
    console.print(f"Saved {total_saved} total rows to {OUTPUT_PATH}", style="bold green")

#----------------------------------------------------------
# MAIN
#----------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    parser.add_argument("--fresh", action="store_true", help="Delete existing output and start from scratch")
    args = parser.parse_args()

    if args.fresh and os.path.exists(OUTPUT_PATH):
        os.remove(OUTPUT_PATH)
        console.print("Deleted existing output, starting fresh", style="yellow")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
