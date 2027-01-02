import numpy as np
from rank_bm25 import BM25Okapi
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever
from src.config import COLLECTION_NAME, get_embed_model, get_qdrant_client, get_vector_store
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    QuantizationSearchParams,
    SearchParams,
)


class TenantHybridRRFRetriever(BaseRetriever):
    """Tenant-isolated Hybrid Retriever combining ChromaDB dense search and BM25 via RRF."""

    def __init__(
        self,
        tenant_id: str,
        top_k: int = 3,
        fetch_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        super().__init__()
        self.tenant_id = tenant_id
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.rrf_k = rrf_k
        self.vector_store = get_vector_store()
        self.client = get_qdrant_client()

    def _get_tenant_nodes(self) -> list[TextNode]:
        """Scroll all chunks for this tenant from Qdrant to build a tenant-scoped BM25 index."""
        tenant_filter = Filter(
            must=[
                FieldCondition(key="tenant_id", match=MatchValue(value=self.tenant_id))
            ]
        )
        nodes: list[TextNode] = []
        offset = None

        while True:
            records, offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=tenant_filter,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for rec in records:
                payload = rec.payload or {}
                # LlamaIndex QdrantVectorStore stores text in '_node_content' or 'text'
                text = payload.get("text", "")
                if not text and "_node_content" in payload:
                    import json

                    node_data = json.loads(payload["_node_content"])
                    text = node_data.get("text", "")
                meta = {
                    k: v
                    for k, v in payload.items()
                    if k not in ("text", "_node_content")
                }
                nodes.append(TextNode(id_=str(rec.id), text=text, metadata=meta))

            if offset is None:
                break

        return nodes

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_str = query_bundle.query_str
        tenant_nodes = self._get_tenant_nodes()
        if not tenant_nodes:
            return []

        num_docs = len(tenant_nodes)
        candidate_k = min(self.fetch_k, num_docs)
        id_to_idx = {node.node_id: idx for idx, node in enumerate(tenant_nodes)}

        # 1. Dense Search on int8-quantized Qdrant vectors (with 2x oversampling + float32 rescore)
        query_embedding = get_embed_model(task="retrieval.query").get_query_embedding(
            query_str
        )
        tenant_filter = Filter(
            must=[
                FieldCondition(key="tenant_id", match=MatchValue(value=self.tenant_id))
            ]
        )
        dense_hits = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            query_filter=tenant_filter,
            limit=candidate_k,
            search_params=SearchParams(
                quantization=QuantizationSearchParams(
                    ignore=False,
                    rescore=True,
                    oversampling=2.0,
                )
            ),
        ).points

        dense_ranked_indices = [
            id_to_idx[str(hit.id)] for hit in dense_hits if str(hit.id) in id_to_idx
        ]

        # 2. BM25 Keyword Search (captures exact IDs like #VND-409 and acronyms)
        tokenized_corpus = [node.text.lower().split() for node in tenant_nodes]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = np.array(bm25.get_scores(query_str.lower().split()), dtype=float)
        bm25_ranked_indices = np.argsort(bm25_scores)[::-1][:candidate_k]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = np.zeros(num_docs, dtype=float)
        for rank, idx in enumerate(dense_ranked_indices, start=1):
            rrf_scores[idx] += 1.0 / (self.rrf_k + rank)
        for rank, idx in enumerate(bm25_ranked_indices, start=1):
            rrf_scores[idx] += 1.0 / (self.rrf_k + rank)

        top_indices = np.argsort(rrf_scores)[::-1][: self.top_k]

        return [
            NodeWithScore(node=tenant_nodes[i], score=float(rrf_scores[i]))
            for i in top_indices
            if rrf_scores[i] > 0
        ]
