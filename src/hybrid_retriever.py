import numpy as np
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from rank_bm25 import BM25Okapi
from src.config import get_embed_model, get_vector_store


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

    def _get_tenant_nodes(self) -> list[TextNode]:
        """Fetch all stored chunks for this tenant from ChromaDB to build a tenant-scoped BM25 index."""
        collection = self.vector_store._collection
        results = collection.get(
            where={"tenant_id": self.tenant_id},
            include=["documents", "metadatas"],
        )

        ids = results.get("ids") or []
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []

        return [
            TextNode(id_=node_id, text=text or "", metadata=meta or {})
            for node_id, text, meta in zip(ids, docs, metas)
        ]

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_str = query_bundle.query_str
        tenant_nodes = self._get_tenant_nodes()
        if not tenant_nodes:
            return []

        num_docs = len(tenant_nodes)
        candidate_k = min(self.fetch_k, num_docs)
        id_to_idx = {node.node_id: idx for idx, node in enumerate(tenant_nodes)}

        # 1. Dense Vector Search (filtered to tenant_id)
        index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store,
            embed_model=get_embed_model(task="retrieval.query"),
        )
        tenant_filter = MetadataFilters(
            filters=[MetadataFilter(key="tenant_id", value=self.tenant_id)]
        )
        dense_retriever = index.as_retriever(
            similarity_top_k=candidate_k,
            filters=tenant_filter,
        )
        dense_results = dense_retriever.retrieve(query_str)
        dense_ranked_indices = [
            id_to_idx[res.node.node_id]
            for res in dense_results
            if res.node.node_id in id_to_idx
        ]

        # 2. BM25 Keyword Search (tenant-isolated)
        tokenized_corpus = [node.text.split() for node in tenant_nodes]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = np.array(bm25.get_scores(query_str.split()), dtype=float)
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
