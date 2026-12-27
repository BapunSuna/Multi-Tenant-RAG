import argparse
import logging
from src.config import DATA_DIR
from src.ingest import run_ingestion
from src.query import query_tenant

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Tenant RAG Pipeline")
    parser.add_argument("--tenant", default="tenant_a", help="Tenant ID")
    parser.add_argument("--query", default="What is RAG?", help="Question to ask")
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip ingestion and query existing ChromaDB data directly",
    )
    args = parser.parse_args()

    if not args.skip_ingest:
        logger.info("Step 1: Running ingestion for tenant '%s'...", args.tenant)
        node_count = run_ingestion(data_dir=DATA_DIR, tenant_id=args.tenant)
        if node_count == 0:
            logger.warning("No documents ingested; proceeding to query existing index.")

    logger.info("Step 2: Querying for tenant '%s'...", args.tenant)
    result = query_tenant(question=args.query, tenant_id=args.tenant)

    print(f"\nQuery: {result['query']}\n")
    print("Response:")
    print(result["answer"])
    print("\n" + "=" * 80)

    print("\nRetrieved Sources:")
    for i, src in enumerate(result["sources"], 1):
        print(f"\nSource {i}:")
        print(f"  Score: {src['score']}")
        print(f"  File: {src['file_name']}")
        print(f"  Text preview: {src['text_preview']}...")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
