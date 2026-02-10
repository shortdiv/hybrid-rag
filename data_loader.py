import lancedb
from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector
from lancedb.rerankers import RRFReranker

import duckdb
import torch
import open_clip

from datasets import load_dataset

from dotenv import load_dotenv
load_dotenv()

# CLIP model for multimodal search (text-to-image queries)
clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
clip_tokenizer = open_clip.get_tokenizer('ViT-B-32')

# Use sentence-transformers (free, local)
embedding_fn = get_registry().get("sentence-transformers").create(name="all-MiniLM-L6-v2")

class Landmark(LanceModel):
    text: str = embedding_fn.SourceField()
    vector: Vector(embedding_fn.ndims()) = embedding_fn.VectorField()
    id: int
    name: str
    category: str
    city: str
    state: str
    country: str
    lat: float | None
    lon: float | None
    url: str = ""
    photo_id: str | None = None


def load_landmarks(split: str = "train") -> list[dict]:
    """Load Google Landmarks with geo data."""
    ds = load_dataset("visheratin/google_landmarks_places", split=split)

    documents = []
    for row in ds:
        # Build searchable text from available fields
        name = row.get("name") or ""
        category = row.get("category_name", "").replace("Category:", "").replace("_", " ")
        city = row.get("city") or ""
        state = row.get("state") or ""
        country = row.get("country") or ""

        location_parts = [p for p in [city, state, country] if p]
        location = ", ".join(location_parts)

        # Combine into searchable text
        text = f"{name}. {category}. Located in {location}." if location else f"{name}. {category}."

        documents.append({
            "id": row["id"],
            "text": text,
            "name": name,
            "category": category,
            "city": city,
            "state": state,
            "country": country,
            "lat": row.get("lat"),
            "lon": row.get("lon"),
        })

    return documents

def load_photos(split: str = "train") -> list[dict]:
    """Load photo metadata (no image embeddings)."""
    ds = load_dataset("visheratin/google_landmarks_photos", split=split)

    documents = []
    for row in ds:
        landmark_id = row.get("landmark_id")
        url = row.get("url") or ""

        documents.append({
            "id": row["id"],
            "landmark_id": landmark_id,
            "url": url
        })

    return documents


def merge_datasets(landmarks: list[dict], photos: list[dict]) -> list[dict]:
    """Merge landmarks and photos, creating one record per photo.

    Each photo gets its landmark's metadata attached.
    Returns records with: landmark fields + photo_id + url
    """
    # Build a lookup: landmark id -> landmark data
    landmarks_by_id = {lm["id"]: lm for lm in landmarks}

    merged = []
    for photo in photos:
        landmark = landmarks_by_id.get(photo["landmark_id"])
        if landmark is None:
            continue  # Skip photos without matching landmark

        record = landmark.copy()
        record["photo_id"] = photo["id"]
        record["url"] = photo["url"]
        merged.append(record)

    return merged

def save_to_lance(documents: list[dict], path: str = "./landmarks.lance"):
    """Save documents to local Lance format with embeddings."""
    db = lancedb.connect(path)
    table = db.create_table("landmarks", schema=Landmark, mode="overwrite")
    # Add in batches to show progress
    batch_size = 1000
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        table.add(batch)
        print(f"Processed {min(i + batch_size, len(documents))}/{len(documents)}")
    print(f"Saved {len(documents)} documents to {path}")
    return db

def save_to_tigris(documents: list[dict], bucket: str, table_name: str = "landmarks"):
    """Save documents to Tigris via S3-compatible API with embeddings."""
    uri = f"s3://{bucket}/lancedb"
    db = lancedb.connect(uri)
    table = db.create_table(table_name, schema=Landmark, mode="overwrite")
    batch_size = 1000
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        table.add(batch)
        print(f"Processed {min(i + batch_size, len(documents))}/{len(documents)}")
    print(f"Saved {len(documents)} documents to {uri}/{table_name}")
    return db

def hybrid_search_and_filter(
    query: str,
    storage_options: dict | None = None,
    filter_expr: str | None = None,
    limit: int = 10
):
    """Hybrid search with optional filtering.

    Args:
        query: Search query text
        storage_options: S3/Tigris credentials
        filter_expr: SQL-style filter, e.g. "country = 'France'" or "lat > 45.0"
        limit: Max results to return
    """
    db = lancedb.connect("s3://landmarks/lancedb", storage_options=storage_options)
    table = db.open_table("landmarks")

    # Create FTS index if needed
    try:
        table.create_fts_index("text")
    except Exception:
        pass

    reranker = RRFReranker()

    search_query = table.search(
        query,
        query_type="hybrid",
        vector_column_name="vector",
        fts_columns="text"
    )

    if filter_expr:
        search_query = search_query.where(filter_expr)

    results = search_query.rerank(reranker).limit(limit).to_pandas()
    return results

def hybrid_search_with_reviews(
    query: str,
    storage_options: dict | None = None,
    metadata_path: str = "./landmark_metadata.parquet",
    min_rating: float | None = None,
    limit: int = 10
):
    """Hybrid search with reviews metadata joined via DuckDB.

    Args:
        query: Search query text
        storage_options: S3/Tigris credentials
        metadata_path: Path to reviews parquet file
        min_rating: Optional filter for minimum rating
        limit: Max results to return
    """
    # Step 1: Hybrid search in LanceDB
    db = lancedb.connect("s3://landmarks/lancedb", storage_options=storage_options)
    table = db.open_table("landmarks")

    try:
        table.create_fts_index("text")
    except Exception:
        pass

    reranker = RRFReranker()
    search_results = (
        table.search(query, query_type="hybrid", vector_column_name="vector", fts_columns="text")
        .rerank(reranker)
        .limit(limit * 2)  # Fetch extra to allow for filtering
        .to_arrow()
    )

    # Step 2: Join with metadata in DuckDB
    con = duckdb.connect()
    con.register("search_results", search_results)
    # con.execute(f"CREATE TABLE reviews AS SELECT * FROM read_parquet('{metadata_path}')")
    con.execute("""
      CREATE TABLE reviews AS
      SELECT * FROM (VALUES
          (104169, 'Stirling Castle', 4.5, 1200, '[]'),
          (2474, 'Some Landmark', 3.8, 500, '[]'),
          (25719, 'Another Place', 4.2, 890, '[]')
      ) AS t(landmark_id, name, rating, review_count, reviews_json)
    """)

    # Build query with optional rating filter
    where_clause = f"WHERE r.rating >= {min_rating}" if min_rating else ""

    results = con.execute(f"""
        SELECT
            s.id,
            s.name,
            s.city,
            s.country,
            s.url,
            s._relevance_score,
            r.rating,
            r.review_count,
            r.reviews_json
        FROM search_results s
        INNER JOIN reviews r ON s.id = r.landmark_id
        {where_clause}
        ORDER BY s._relevance_score DESC
        LIMIT {limit}
    """).fetchdf()

    return results

def hybrid_search(query: str, storage_options: dict | None = None, limit: int = 10):
    db = lancedb.connect("s3://landmarks/lancedb", storage_options=storage_options)
    table = db.open_table("landmarks")

    # Create FTS index if it doesn't exist (only needs to be done once)
    try:
        table.create_fts_index("text")
    except Exception:
        pass  # Index already exists

    reranker = RRFReranker()

    # Hybrid search: vector + full-text - fetch extra to allow for deduplication
    results = (
        table.search(
            query,
            query_type="hybrid",
            vector_column_name="vector",
            fts_columns="text"
        )
        .rerank(reranker)
        .limit(limit * 5)
        .to_arrow()
    )

    # Deduplicate by landmark ID using DuckDB, keeping best score per landmark
    con = duckdb.connect()
    con.register("search_results", results)

    deduped = con.execute(f"""
        WITH ranked AS (
            SELECT *,
                   ROW_NUMBER() OVER (PARTITION BY id ORDER BY _relevance_score DESC) as rn
            FROM search_results
        )
        SELECT id, name, category, city, state, country, lat, lon, url, photo_id, text, _relevance_score
        FROM ranked
        WHERE rn = 1
        ORDER BY _relevance_score DESC
        LIMIT {limit}
    """).fetchdf()

    return deduped

def search(db, query: str, limit: int = 5):
    """Search landmarks by text query."""
    table = db.open_table("landmarks")
    results = table.search(query).limit(limit).to_list()
    return results


def multimodal_search(
    query: str,
    storage_options: dict | None = None,
    db_path: str = "./landmarks_images.lance",
    alpha: float = 0.5,
    limit: int = 10,
):
    """Hybrid multimodal search: combines text→image and text→text similarity.

    Args:
        query: Text query (e.g. "castle on a hilltop at sunset")
        db_path: Path to lance DB with image embeddings
        alpha: Weight for image vs text (0=text only, 1=image only, 0.5=balanced)
        limit: Max results to return

    Returns:
        Combined results ranked by weighted score
    """
    db = lancedb.connect(db_path)
    table = db.open_table("landmarks")

    # Encode query with CLIP (for image search)
    text_tokens = clip_tokenizer([query])
    with torch.no_grad():
        clip_query = clip_model.encode_text(text_tokens)
        clip_query = clip_query / clip_query.norm(dim=-1, keepdim=True)
    clip_vector = clip_query[0].tolist()

    # Search image vectors (text→image) - fetch extra for better overlap
    image_results = (
        table.search(clip_vector, vector_column_name="image_vector")
        .limit(limit * 5)
        .to_pandas()
    )
    image_results["_image_score"] = 1 / (1 + image_results["_distance"])

    # Search text vectors (text→text via sentence-transformers auto-embedding)
    text_results = (
        table.search(query, vector_column_name="text_vector")
        .limit(limit * 5)
        .to_pandas()
    )
    text_results["_text_score"] = 1 / (1 + text_results["_distance"])

    # Merge results using DuckDB
    con = duckdb.connect()
    con.register("image_results", image_results)
    con.register("text_results", text_results)

    # Aggregate by landmark id (not photo_id) to find overlaps
    combined = con.execute(f"""
        WITH image_agg AS (
            SELECT id, name, city, country,
                   MAX(_image_score) as image_score,
                   FIRST(url) as url,
                   FIRST(photo_id) as photo_id
            FROM image_results
            GROUP BY id, name, city, country
        ),
        text_agg AS (
            SELECT id, name, city, country,
                   MAX(_text_score) as text_score,
                   FIRST(url) as url,
                   FIRST(photo_id) as photo_id
            FROM text_results
            GROUP BY id, name, city, country
        )
        SELECT
            COALESCE(i.id, t.id) as id,
            COALESCE(i.name, t.name) as name,
            COALESCE(i.city, t.city) as city,
            COALESCE(i.country, t.country) as country,
            COALESCE(i.url, t.url) as url,
            COALESCE(i.photo_id, t.photo_id) as photo_id,
            COALESCE(i.image_score, 0) as image_score,
            COALESCE(t.text_score, 0) as text_score,
            ({alpha} * COALESCE(i.image_score, 0) + {1-alpha} * COALESCE(t.text_score, 0)) as combined_score
        FROM image_agg i
        FULL OUTER JOIN text_agg t ON i.id = t.id
        ORDER BY combined_score DESC
        LIMIT {limit}
    """).fetchdf()

    return combined


if __name__ == "__main__":
    print("Loading landmarks...")
    docs = load_landmarks()
    print(f"Loaded {len(docs)} landmarks")

    # Preview
    for doc in docs[:3]:
        print(f"  {doc['text']}")

    # Save locally with embeddings
    print("\nGenerating embeddings and saving to Lance...")
    db = save_to_lance(docs)

    # Test search
    print("\nSearching for 'theater in new york'...")
    results = search(db, "theater in new york")
    for r in results:
        print(f"  {r['text']} (score: {r['_distance']:.3f})")
