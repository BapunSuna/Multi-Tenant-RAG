import os
import time
from pathlib import Path
from dotenv import load_dotenv
from langfuse import get_client
from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.jinaai import JinaEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.qdrant import QdrantVectorStore
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    ScalarQuantization,
    ScalarQuantizationConfig,
    ScalarType,
    VectorParams,
)

load_dotenv(override=True)

# Paths & Storage
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCSTORE_DIR = PROJECT_ROOT / "qdrant_docstore"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "multi_tenant_rag"
EMBED_DIM = 1024

# Chunking Defaults
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200

AICREDITS_API_KEY = os.getenv("AICREDITS_API_KEY")
AICREDITS_BASE_URL = os.getenv("AICREDITS_BASE_URL", "https://api.aicredits.in/v1")
JINA_API_KEY = os.getenv("JINA_API_KEY")

if not AICREDITS_API_KEY:
    raise ValueError("AICREDITS_API_KEY missing from .env")
if not JINA_API_KEY:
    raise ValueError("JINA_API_KEY missing from .env")


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def ensure_quantized_collection(client: QdrantClient) -> None:
    """Create Qdrant collection with int8 Scalar Quantization (4x RAM reduction) if missing."""
    if client.collection_exists(COLLECTION_NAME):
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBED_DIM,
            distance=Distance.COSINE,
            on_disk=True,  # Store full float32 vectors on disk; keep int8 in RAM
        ),
        quantization_config=ScalarQuantization(
            scalar=ScalarQuantizationConfig(
                type=ScalarType.INT8,
                quantile=0.99,
                always_ram=True,  # Keep 4x-compressed int8 vectors in RAM for fast search
            )
        ),
    )
    # Index tenant_id payload field for fast multi-tenant filtering
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="tenant_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )


def get_vector_store() -> QdrantVectorStore:
    client = get_qdrant_client()
    ensure_quantized_collection(client)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
    )


def get_llm() -> OpenAILike:
    return OpenAILike(
        model="openai/gpt-6-luna",
        api_base=AICREDITS_BASE_URL,
        api_key=AICREDITS_API_KEY,
        context_window=128000,
        is_chat_model=True,
        is_function_calling_model=False,
    )


class RateLimitedJinaEmbedding(JinaEmbedding):
    """Runs at full speed and backs off only if Jina returns a rate/concurrency limit error."""

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(4):
            try:
                return super()._get_text_embeddings(texts)
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "rate limit" in msg or "concurrency limit" in msg:
                    time.sleep(15 * (attempt + 1))
                else:
                    raise
        return super()._get_text_embeddings(texts)


def get_embed_model(task: str = "retrieval.passage") -> JinaEmbedding:
    return RateLimitedJinaEmbedding(
        api_key=JINA_API_KEY,
        model="jina-embeddings-v5-text-small",
        task=task,
        dimensions=1024,
        embed_batch_size=32,
    )


def configure_settings(embed_task: str = "retrieval.passage") -> None:
    """Apply global LlamaIndex Settings."""
    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model(task=embed_task)
    Settings.chunk_size = CHUNK_SIZE
    Settings.chunk_overlap = CHUNK_OVERLAP
    Settings.node_parser = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )


def init_langfuse():
    """Initialize Langfuse instrumentation for LlamaIndex safely across reloads."""
    langfuse = get_client()
    instrumentor = LlamaIndexInstrumentor()
    if not instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.instrument()
    return langfuse
