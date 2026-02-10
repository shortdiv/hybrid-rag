from data_loader import load_photos, load_landmarks, merge_datasets, save_to_lance, hybrid_search, hybrid_search_with_reviews, multimodal_search
import lancedb

import os
import sys
import argparse
from dotenv import load_dotenv
load_dotenv()

def get_storage_options() -> dict | None:
    """Get S3 storage options for Tigris."""
    endpoint = os.environ.get("AWS_ENDPOINT_URL") or os.environ.get("AWS_S3_URL")
    if endpoint:
        return {
            "aws_access_key_id": os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("TIGRIS_ACCESS_KEY_ID"),
            "aws_secret_access_key": os.environ.get("AWS_SECRET_ACCESS_KEY") or os.environ.get("TIGRIS_SECRET_ACCESS_KEY"),
            "aws_endpoint": endpoint,
            "aws_region": os.environ.get("AWS_REGION", "auto"),
        }
    return None

DEFAULT_DB = "s3://landmarks/lancedb"

def cmd_query(args):
    storage_options = get_storage_options() if args.db.startswith("s3://") else None
    # db = lancedb.connect(args.db, storage_options=storage_options)
    # table = db.open_table("landmarks")

    # results = multimodal_search(args.query, storage_options)
    results = hybrid_search(args.query, storage_options)
    for _, r in results.iterrows():
        print(f'{r["name"]} - {r["city"]}, {r["country"]}, {r["_relevance_score"]}')
        print(f'  url: {r["url"]}')
        print()

    # results = table.search(args.query).limit(args.limit).to_list()
    # for r in results:
    #     print(f'{r["name"]} - {r["city"]}, {r["country"]} (distance: {r["_distance"]:.3f})')
    #     print(f'  url: {r["url"]}')
    #     print()

def main():
    parser = argparse.ArgumentParser(
        description="RAG multi modal landmark search",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    query_parser = subparsers.add_parser("query", help="search landmarks")
    query_parser.add_argument("query", help="search query")
    query_parser.add_argument("--db", default=DEFAULT_DB, help="database path")
    query_parser.add_argument("--limit", type=int, default=5, help="number of results")
    query_parser.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
