"""Generate LLM-powered review metadata for landmarks using Ollama."""

import json
import random
import lancedb
import ollama
import pandas as pd
import duckdb


def generate_reviews(name: str, category: str, country: str) -> list[dict]:
    """Use Ollama to generate realistic reviews for a landmark."""
    prompt = (
        f"Write 3 short Google Maps-style reviews for '{name}', "
        f"a {category} in {country}. "
        f"Each review should be 1-2 sentences, varied in sentiment (mix of positive, neutral, negative). "
        f"Return ONLY a JSON array of objects with 'text' (string) and 'rating' (integer 1-5) fields. "
        f"No other text."
    )

    try:
        response = ollama.chat(
            model="llama3.2:1b",
            messages=[{"role": "user", "content": prompt}],
            format="json",
        )

        content = response["message"]["content"]
        parsed = json.loads(content)

        # Handle both {"reviews": [...]} and [...] formats
        if isinstance(parsed, dict):
            reviews = parsed.get("reviews", list(parsed.values())[0])
        else:
            reviews = parsed

        return [
            {
                "text": r.get("text", r.get("review", "")),
                "rating": max(1, min(5, int(r.get("rating", 3)))),
                "author": f"user_{random.randint(1000, 9999)}"
            }
            for r in reviews[:3]
        ]
    except Exception as e:
        print(f"  LLM failed for {name}: {e}")
        return [{"text": "Worth visiting.", "rating": 3, "author": "user_0000"}]


def generate_metadata(lance_path: str = "./landmarks.lance", output: str = "./landmark_metadata.json", limit: int = 10_000):
    """Generate review metadata for unique landmarks in the DB."""
    db = lancedb.connect(lance_path)
    table = db.open_table("landmarks")

    # Get unique landmarks, cap to limit
    df = table.to_pandas()[["id", "name", "category", "country"]].drop_duplicates(subset="id").head(limit)
    total = len(df)

    print(f"Generating metadata for {total} unique landmarks using Ollama...")

    metadata = []
    for i, (_, row) in enumerate(df.iterrows()):
        reviews = generate_reviews(row["name"], row["category"], row["country"])

        # Derive rating from review ratings
        avg_rating = round(sum(r["rating"] for r in reviews) / len(reviews), 1)

        metadata.append({
            "landmark_id": int(row["id"]),
            "name": row["name"],
            "rating": avg_rating,
            "review_count": random.randint(len(reviews), 2000),
            "reviews": reviews,
        })

        if (i + 1) % 100 == 0:
            print(f"  [{i + 1}/{total}] Last: {row['name'][:40]}")

            # Save checkpoint
            with open(output, "w") as f:
                json.dump(metadata, f, indent=2)

    with open(output, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Wrote {len(metadata)} landmark metadata records to {output}")
    return metadata

def write_metadata_to_parquet(json_path: str = "./landmark_metadata.json", output: str = "./landmark_metadata.parquet"):
    """Convert metadata JSON to parquet for efficient DuckDB joins."""
    with open(json_path) as f:
        metadata = json.load(f)

    # Flatten reviews into separate columns for easier querying
    rows = []
    for m in metadata:
        row = {
            "landmark_id": m["landmark_id"],
            "name": m["name"],
            "rating": m["rating"],
            "review_count": m["review_count"],
            "reviews_json": json.dumps(m["reviews"]),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_parquet(output, index=False)
    print(f"Wrote {len(df)} records to {output}")
    return df


def query_with_metadata():
    """Example: join search results with metadata in DuckDB."""
    con = duckdb.connect()

    # Load metadata
    con.execute("CREATE TABLE metadata AS SELECT * FROM read_parquet('landmark_metadata.parquet')")

    # Example query
    results = con.execute("""
        SELECT landmark_id, name, rating, review_count
        FROM metadata
        ORDER BY rating DESC
        LIMIT 5
    """).fetchdf()

    print("Top rated landmarks:")
    print(results)
    return results

if __name__ == "__main__":
    # Step 1: Generate metadata JSON (uses Ollama)
    # generate_metadata()

    # Step 2: Convert to parquet
    write_metadata_to_parquet()

    # Step 3: Test query
    query_with_metadata()
