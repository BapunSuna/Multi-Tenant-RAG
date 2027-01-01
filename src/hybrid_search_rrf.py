import os
import sys
import httpx
import pymupdf
import numpy as np
from typing import List
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Ensure project root is on sys.path so `utils` can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.evaluate import *  # noqa: F401, F403
from utils.helper_functions import replace_t_with_space, show_context

load_dotenv()

if not os.getenv("AICREDITS_API_KEY"):
    raise ValueError("AICredits API Key is not set.")
print("AICredits API Key is set.")


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model="openai/gpt-6-luna",
        base_url="https://api.aicredits.in/v1",
        api_key=os.environ["AICREDITS_API_KEY"],
    )


class JinaAPIEmbeddings(Embeddings):
    """Lightweight Jina Embeddings client with zero langchain-community/langchain-jina dependencies."""

    def __init__(
        self,
        model_name: str = "jina-embeddings-v5-omni-small",
        jina_api_key: str | None = None,
    ):
        self.model_name = model_name
        self.api_key = jina_api_key or os.environ.get("JINA_API_KEY")
        if not self.api_key:
            raise ValueError("JINA_API_KEY is not set.")
        self.url = "https://api.jina.ai/v1/embeddings"

    def _embed(self, texts: List[str], task: str) -> List[List[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "task": task,
            "input": texts,
        }
        response = httpx.post(self.url, headers=headers, json=payload, timeout=60.0)
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in data]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts, task="retrieval.passage")

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text], task="retrieval.query")[0]


def load_pdf_with_pymupdf(path: str) -> List[Document]:
    documents = []
    with pymupdf.open(path) as pdf:
        for page_num, page in enumerate(pdf):
            documents.append(
                Document(
                    page_content=page.get_text(),
                    metadata={"source": path, "page": page_num},
                )
            )
    return documents


def encode_pdf_and_get_split_documents(
    path: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> tuple[QdrantVectorStore, List[Document]]:
    """
    Encodes a PDF book into an in-memory Qdrant vector store using Jina embeddings.

    Args:
        path: The path to the PDF file.
        chunk_size: The desired size of each text chunk.
        chunk_overlap: The amount of overlap between consecutive chunks.

    Returns:
        A tuple of (Qdrant vector store, cleaned text documents).
    """
    documents = load_pdf_with_pymupdf(path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    texts = text_splitter.split_documents(documents)
    cleaned_texts = replace_t_with_space(texts)

    embeddings = JinaAPIEmbeddings(
        model_name="jina-embeddings-v5-omni-small",
        jina_api_key=os.environ.get("JINA_API_KEY"),
    )

    vectorstore = QdrantVectorStore.from_documents(
        documents=cleaned_texts,
        embedding=embeddings,
        location=":memory:",
        collection_name="pdf_documents",
    )

    return vectorstore, cleaned_texts


def create_bm25_index(documents: List[Document]) -> BM25Okapi:
    """
    Create a BM25 index from the given documents.
    """
    tokenized_docs = [doc.page_content.split() for doc in documents]
    return BM25Okapi(tokenized_docs)


def fusion_retrieval(
    vectorstore: QdrantVectorStore,
    bm25: BM25Okapi,
    cleaned_texts: List[Document],
    query: str,
    k: int = 5,
    rrf_k: int = 60,
    fetch_k: int | None = None,
) -> List[Document]:
    """
    Perform fusion retrieval combining BM25 and Qdrant vector search using Reciprocal Rank Fusion (RRF).
    """
    num_docs = len(cleaned_texts)
    candidate_k = min(fetch_k or num_docs, num_docs)

    content_to_idx = {doc.page_content: idx for idx, doc in enumerate(cleaned_texts)}

    # Step 1: Vector search ranked indices (sorted best -> worst by Qdrant)
    vector_results = vectorstore.similarity_search(query, k=candidate_k)
    vector_ranked_indices = [
        content_to_idx[doc.page_content]
        for doc in vector_results
        if doc.page_content in content_to_idx
    ]

    # Step 2: BM25 search ranked indices (sorted highest score -> lowest)
    bm25_scores = np.array(bm25.get_scores(query.split()), dtype=float)
    bm25_ranked_indices = np.argsort(bm25_scores)[::-1][:candidate_k]

    # Step 3: Compute RRF scores (ranks are 1-based)
    rrf_scores = np.zeros(num_docs, dtype=float)

    for rank, doc_idx in enumerate(vector_ranked_indices, start=1):
        rrf_scores[doc_idx] += 1.0 / (rrf_k + rank)

    for rank, doc_idx in enumerate(bm25_ranked_indices, start=1):
        rrf_scores[doc_idx] += 1.0 / (rrf_k + rank)

    # Step 4: Sort by combined RRF score descending and return top k
    top_indices = np.argsort(rrf_scores)[::-1][:k]
    return [cleaned_texts[i] for i in top_indices]


def main() -> None:
    path = r"C:\AgenticAI\Mlti Tenant RAG\pdfs\Understanding_Climate_Change.pdf"

    vectorstore, cleaned_texts = encode_pdf_and_get_split_documents(path)
    bm25 = create_bm25_index(cleaned_texts)

    query = "What are the impacts of climate change on the environment?"
    top_docs = fusion_retrieval(vectorstore, bm25, cleaned_texts, query, k=5)

    docs_content = [doc.page_content for doc in top_docs]
    show_context(docs_content)


if __name__ == "__main__":
    main()
