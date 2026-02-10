#!/usr/bin/env python3
"""
Image embedding script with Wikimedia-friendly rate limiting.

Run: nohup uv run python embed_images.py > embed_log.txt 2>&1 &
Check: tail -f embed_log.txt
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import open_clip
import requests
import lancedb
from PIL import Image
from io import BytesIO
from datasets import load_dataset
from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector

from dotenv import load_dotenv
load_dotenv()

# Config
LIMIT = 10_000            # target successful images
PHOTO_SCAN_LIMIT = 150_000  # max photos to scan from dataset
BATCH_SIZE = 100          # images per batch
NUM_WORKERS = 5           # parallel downloads
DELAY_BETWEEN_BATCHES = 1 # seconds between batches
LOCAL_PATH = "./landmarks_images.lance"
PROGRESS_FILE = "./embed_progress.json"
TIGRIS_BUCKET = "s3://landmarks/lancedb"
TABLE_NAME = "landmarks_images"

# Wikimedia requires a descriptive User-Agent
# https://meta.wikimedia.org/wiki/User-Agent_policy
USER_AGENT = "RAGBenchmark/1.0 (image embedding research; https://github.com/tigris/rag-benchmark)"

# Models
print("Loading models...")
embedding_fn = get_registry().get("sentence-transformers").create(name="all-MiniLM-L6-v2")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
print("Models loaded!")


class LandmarkWithImage(LanceModel):
    text: str = embedding_fn.SourceField()
    text_vector: Vector(embedding_fn.ndims()) = embedding_fn.VectorField()
    image_vector: Vector(512)
    id: int
    name: str
    category: str
    city: str
    state: str
    country: str
    lat: float | None
    lon: float | None
    url: str
    photo_id: str


def get_storage_options():
    endpoint = os.environ.get("AWS_ENDPOINT_URL") or os.environ.get("AWS_S3_URL")
    if endpoint:
        return {
            "aws_access_key_id": os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("TIGRIS_ACCESS_KEY_ID"),
            "aws_secret_access_key": os.environ.get("AWS_SECRET_ACCESS_KEY") or os.environ.get("TIGRIS_SECRET_ACCESS_KEY"),
            "aws_endpoint": endpoint,
            "aws_region": os.environ.get("AWS_REGION", "auto"),
        }
    return None


def download_image(url: str) -> Image.Image | None:
    """Download image with retry on 429."""
    headers = {"User-Agent": 'RAGBenchmark/1.0 (testing; hello@shortdiv.com)'}

    for attempt in range(3):
        try:
            response = requests.get(url, headers=headers, timeout=15)

            if response.status_code == 429:
                # Rate limited - back off
                wait = (attempt + 1) * 5
                time.sleep(wait)
                continue

            if response.status_code != 200:
                return None

            return Image.open(BytesIO(response.content)).convert("RGB")
        except Exception:
            if attempt < 2:
                time.sleep(2)
            continue

    return None


def embed_images_batch(images: list[Image.Image]) -> list[list[float]]:
    """Embed a batch of images with CLIP."""
    if not images:
        return []

    inputs = torch.stack([clip_preprocess(img) for img in images])
    with torch.no_grad():
        embeddings = clip_model.encode_image(inputs)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
    return embeddings.tolist()


def download_batch_parallel(items: list[dict]) -> list[tuple[dict, Image.Image | None]]:
    """Download images with limited parallelism."""
    results = []

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        future_to_item = {
            executor.submit(download_image, item["url"]): item
            for item in items
        }

        for future in as_completed(future_to_item):
            item = future_to_item[future]
            try:
                img = future.result()
                results.append((item, img))
            except Exception:
                results.append((item, None))

    return results


def load_progress():
    if Path(PROGRESS_FILE).exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"processed": 0, "skipped": 0, "last_index": 0}


def save_progress(processed, skipped, last_index):
    with open(PROGRESS_FILE, "w") as f:
        json.dump({"processed": processed, "skipped": skipped, "last_index": last_index}, f)


def main():
    print(f"\n{'='*60}")
    print(f"Image Embedding Script - {datetime.now()}")
    print(f"Target: {LIMIT} images | Batch: {BATCH_SIZE} | Workers: {NUM_WORKERS}")
    print(f"{'='*60}\n")

    # Load progress
    progress = load_progress()
    start_index = progress["last_index"]
    processed = progress["processed"]
    skipped = progress["skipped"]

    if processed > 0:
        print(f"Resuming from {processed} processed, index {start_index}")

    # Load landmarks
    print("Loading landmarks dataset...")
    ds_landmarks = load_dataset("visheratin/google_landmarks_places", split="train")
    landmarks_by_id = {}
    for row in ds_landmarks:
        name = row.get("name") or ""
        category = row.get("category_name", "").replace("Category:", "").replace("_", " ")
        city = row.get("city") or ""
        state = row.get("state") or ""
        country = row.get("country") or ""
        location_parts = [p for p in [city, state, country] if p]
        location = ", ".join(location_parts)
        text = f"{name}. {category}. Located in {location}." if location else f"{name}. {category}."

        landmarks_by_id[row["id"]] = {
            "id": row["id"],
            "text": text,
            "name": name,
            "category": category,
            "city": city,
            "state": state,
            "country": country,
            "lat": row.get("lat"),
            "lon": row.get("lon"),
        }
    print(f"Loaded {len(landmarks_by_id)} landmarks")

    # Load photos dataset
    print("Loading photos dataset...")
    ds_photos = load_dataset("visheratin/google_landmarks_photos", split="train")
    print(f"Loaded {len(ds_photos)} photos (scanning up to {PHOTO_SCAN_LIMIT})")

    # Setup DB
    db = lancedb.connect(LOCAL_PATH)
    table = None
    if processed > 0:
        try:
            table = db.open_table("landmarks")
            print(f"Resuming with existing table ({table.count_rows()} rows)")
        except Exception:
            pass

    print(f"\nStarting from index {start_index}...")
    start_time = datetime.now()

    current_batch = []
    current_index = start_index
    scanned = 0

    for i, row in enumerate(ds_photos):
        if i < start_index:
            continue
        if processed >= LIMIT:
            break

        scanned += 1
        if scanned > PHOTO_SCAN_LIMIT:
            print(f"Reached scan limit of {PHOTO_SCAN_LIMIT}")
            break

        landmark = landmarks_by_id.get(row.get("landmark_id"))
        if landmark is None:
            continue

        url = row.get("url") or ""
        current_batch.append({
            **landmark,
            "url": url,
            "photo_id": row["id"],
        })
        current_index = i + 1

        # Process batch when full
        if len(current_batch) >= BATCH_SIZE:
            # Download images in parallel (rate-limited)
            downloaded = download_batch_parallel(current_batch)

            # Filter successful downloads
            valid_items = [(item, img) for item, img in downloaded if img is not None]
            failed_count = len(downloaded) - len(valid_items)
            skipped += failed_count

            if valid_items:
                # Batch embed with CLIP
                images = [img for _, img in valid_items]
                embeddings = embed_images_batch(images)

                # Build records
                records = []
                for (item, _), embedding in zip(valid_items, embeddings):
                    item["image_vector"] = embedding
                    records.append(item)

                # Save to DB
                if table is None:
                    table = db.create_table("landmarks", schema=LandmarkWithImage, mode="overwrite")
                table.add(records)
                processed += len(records)

            save_progress(processed, skipped, current_index)

            # Progress report
            elapsed = (datetime.now() - start_time).total_seconds()
            rate = processed / elapsed if elapsed > 0 else 0
            eta_seconds = (LIMIT - processed) / rate if rate > 0 else 0
            eta_hours = eta_seconds / 3600
            success_rate = processed / (processed + skipped) * 100 if (processed + skipped) > 0 else 0

            print(f"[{datetime.now().strftime('%H:%M:%S')}] {processed:,}/{LIMIT:,} ({processed/LIMIT*100:.1f}%) "
                  f"| {rate:.1f} img/s | ETA: {eta_hours:.1f}h "
                  f"| ok: {success_rate:.0f}% | skipped: {skipped:,}")

            current_batch = []

            # Rate limit: pause between batches
            time.sleep(DELAY_BETWEEN_BATCHES)

    # Save remaining
    if current_batch:
        downloaded = download_batch_parallel(current_batch)
        valid_items = [(item, img) for item, img in downloaded if img is not None]
        skipped += len(downloaded) - len(valid_items)

        if valid_items:
            images = [img for _, img in valid_items]
            embeddings = embed_images_batch(images)

            records = []
            for (item, _), embedding in zip(valid_items, embeddings):
                item["image_vector"] = embedding
                records.append(item)

            if table is None:
                table = db.create_table("landmarks", schema=LandmarkWithImage, mode="overwrite")
            table.add(records)
            processed += len(records)

        save_progress(processed, skipped, current_index)
        print(f"Final batch saved: {processed:,}/{LIMIT:,}")

    print(f"\n{'='*60}")
    print(f"Local processing complete!")
    print(f"Total: {processed:,} embedded, {skipped:,} skipped")
    print(f"{'='*60}\n")

    # Push to Tigris
    print("Pushing to Tigris...")
    storage_options = get_storage_options()
    if storage_options:
        table = db.open_table("landmarks")
        data = table.to_arrow()

        tigris_db = lancedb.connect(TIGRIS_BUCKET, storage_options=storage_options)
        tigris_db.create_table(TABLE_NAME, data, mode="overwrite")
        print(f"Pushed {processed:,} records to {TIGRIS_BUCKET}/{TABLE_NAME}")

        # Clean up progress file
        Path(PROGRESS_FILE).unlink(missing_ok=True)
        print("Done!")
    else:
        print("No Tigris credentials found, skipping upload")
        print(f"Data saved locally at {LOCAL_PATH}")


if __name__ == "__main__":
    main()
