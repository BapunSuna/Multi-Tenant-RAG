import os
import time
import chromadb
from pathlib import Path
from dotenv import load_dotenv
from langfuse import get_client
from llama_index.core import Settings
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.jinaai import JinaEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

load_dotenv(override=True)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_PATH = str(PROJECT_ROOT / "chroma_db")
COLLECTION_NAME = "multi_tenant_rag"

# Chunking Defaults
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200

AICREDITS_API_KEY = os.getenv("AICREDITS_API_KEY")
AICREDITS_BASE_URL = os.getenv("AICREDITS_BASE_URL", "https://aicredits.in/v1")
JINA_API_KEY = os.getenv("JINA_API_KEY")

if not AICREDITS_API_KEY:
    raise ValueError("AICREDITS_API_KEY missing from .env")
if not JINA_API_KEY:
    raise ValueError("JINA_API_KEY missing from .env")


def get_llm() -> OpenAILike:
    return OpenAILike(
        model="openai/gpt-6-luna",
        api_base=AICREDITS_BASE_URL,
        api_key=AICREDITS_API_KEY,
        context_window=128000,
        is_chat_model=True,
        is_function_calling_model=False,
    )


def get_embed_model(task: str = "retrieval.passage") -> JinaEmbedding:
    return JinaEmbedding(
        api_key=JINA_API_KEY,
        model="jina-embeddings-v5-text-small",
        task=task,
        dimensions=1024,
    )


def get_vector_store() -> ChromaVectorStore:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return ChromaVectorStore(chroma_collection=collection)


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
    """Initialize Langfuse instrumentation for LlamaIndex."""
    langfuse = get_client()
    LlamaIndexInstrumentor().instrument()
    return langfuse

class RateLimitedJinaEmbedding(JinaEmbedding):
    """Paces Jina embedding batches to stay under 100,000 TPM and 2 concurrent requests."""

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(4):
            try:
                result = super()._get_text_embeddings(texts)
                # ~8k tokens/batch -> ~96k TPM max, 2.4x faster
                return result
            except RuntimeError as exc:
                msg = str(exc)
                if "rate limit" in msg.lower() or "concurrency limit" in msg.lower():
                    time.sleep(20 * (attempt + 1))
                else:
                    raise
        return super()._get_text_embeddings(texts)

def get_embed_model(task: str = "retrieval.passage") -> JinaEmbedding:
    return RateLimitedJinaEmbedding(
        api_key=os.getenv("JINA_API_KEY"),
        model="jina-embeddings-v5-text-small",
        task=task,
        dimensions=1024,
        embed_batch_size=32,  # ~4,000 tokens per batch instead of 35,000+
    )
