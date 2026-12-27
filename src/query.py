import logging
from typing import Any
from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from src.config import get_embed_model, get_llm, get_vector_store

logger = logging.getLogger(__name__)


def query_tenant(question: str, tenant_id: str, top_k: int = 3) -> dict[str, Any]:
    """Query ChromaDB isolated to a single tenant_id and return answer + sources."""
    index = VectorStoreIndex.from_vector_store(
        vector_store=get_vector_store(),
        embed_model=get_embed_model(task="retrieval.query"),
    )

    tenant_filter = MetadataFilters(
        filters=[MetadataFilter(key="tenant_id", value=tenant_id)]
    )

    query_engine = index.as_query_engine(
        llm=get_llm(),
        similarity_top_k=top_k,
        response_mode="compact",
        filters=tenant_filter,
    )

    response = query_engine.query(question)

    sources = [
        {
            "score": round(node.score, 4) if node.score is not None else None,
            "file_name": node.metadata.get("file_name", "N/A"),
            "title": node.metadata.get("title", "N/A"),
            "year": node.metadata.get("year", "N/A"),
            "category": node.metadata.get("category", "N/A"),
            "text_preview": node.text[:150],
        }
        for node in response.source_nodes
    ]

    return {
        "query": question,
        "answer": str(response),
        "sources": sources,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    result = query_tenant(question="What is RAG?", tenant_id="tenant_a")

    print(f"Query: {result['query']}\n")
    print("Response:")
    print(result["answer"])
    print("\n" + "=" * 80)

    print("\nRetrieved Sources:")
    for i, src in enumerate(result["sources"], 1):
        print(f"\nSource {i}:")
        print(f"  Score: {src['score']}")
        print(f"  File: {src['file_name']}")
        print(f"  Title: {src['title']}")
        print(f"  Year: {src['year']}")
        print(f"  Category: {src['category']}")
        print(f"  Text preview: {src['text_preview']}...")
