import os
import time
import logging
from typing import Any
from docx import text
from src.config import get_llm, init_langfuse
from langfuse import observe, propagate_attributes
from llama_index.core.query_engine import RetrieverQueryEngine
from src.hybrid_retriever import TenantHybridRRFRetriever
from llama_index.embeddings.jinaai import JinaEmbedding


logger = logging.getLogger(__name__)
langfuse = init_langfuse()

@observe(name="multi-tenant-hybrid-query")
def query_tenant(question: str, tenant_id: str, top_k: int = 3) -> dict[str, Any]:
    """Query ChromaDB isolated to a single tenant_id using Hybrid RRF + Langfuse v5 tracing."""
    with propagate_attributes(
        user_id=tenant_id,
        metadata={"top_k": top_k, "retriever": "hybrid_rrf"},
        tags=["multi-tenant-rag", tenant_id],
    ):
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

    langfuse.flush()

    return {
        "query": question,
        "answer": str(response),
        "sources": sources,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = query_tenant(question="What is RAG?", tenant_id="tenant_a")
    print(f"Query: {result['query']}\nResponse:\n{result['answer']}")
