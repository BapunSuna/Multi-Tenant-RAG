import os
from dotenv import load_dotenv
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    Document
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.jinaai import JinaEmbedding

load_dotenv(override=True)

AICREDITS_API_KEY = os.getenv("AICREDITS_API_KEY")
AICREDITS_BASE_URL = os.getenv("AICREDITS_BASE_URL")
JINA_API_KEY = os.getenv("JINA_API_KEY")

if not AICREDITS_API_KEY:
    raise ValueError("AICREDITS_API_KEY missing from .env")

if not AICREDITS_BASE_URL:
    raise ValueError("AICREDITS_BASE_URL missing from .env")

if not JINA_API_KEY:
    raise ValueError("JINA_API_KEY missing from .env")

print("API credentials loaded successfully.")