import logging
from typing import Any
from llama_index.core.query_engine import RetrieverQueryEngine
from src.config import get_llm
from src.hybrid_retriever import TenantHybridRRFRetriever

logger = logging.getLogger(__name__)


def query_tenant(question: str, tenant_id: str, top_k: int = 3) -> dict[str, Any]:
    """Query ChromaDB isolated to a single tenant_id using Hybrid RRF (Dense + BM25)."""
    retriever = TenantHybridRRFRetriever(
        tenant_id=tenant_id,
        top_k=top_k,
        fetch_k=max(20, top_k * 3),
        rrf_k=60,
    )

    query_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        llm=get_llm(),
        response_mode="compact",
    )

    response = query_engine.query(question)

    sources = [
        {
            "score": round(node.score, 4) if node.score is not None else None,
            "file_name": str(node.metadata.get("file_name", "N/A")),
            "title": str(node.metadata.get("title", "N/A")),
            "year": str(node.metadata.get("year", "N/A")),
            "category": str(node.metadata.get("category", "N/A")),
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
    print(f"Query: {result['query']}\nResponse:\n{result['answer']}")
