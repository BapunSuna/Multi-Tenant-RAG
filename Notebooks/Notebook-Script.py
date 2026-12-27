# %%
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

# %%
# Core LlamaIndex
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai_like import OpenAILike

# Embedding Integration
from llama_index.embeddings.jinaai import JinaEmbedding

from pathlib import Path

# Utilities
from dotenv import load_dotenv
import os
import warnings
warnings.filterwarnings('ignore')

print("✅ Imports successful!")

# %%
# Load environment variables from .env file
load_dotenv()

# Verify AICREDITS API key is set
AICREDITS_API_KEY = os.getenv("AICREDITS_API_KEY")

if not AICREDITS_API_KEY:
    raise ValueError(
        "❌ AICREDITS_API_KEY not found!\n"
        "Please create a .env file in the project root with:\n"
        "AICREDITS_API_KEY=your_key_here"
    )

# Never print the key itself (or a prefix of it) tdo notebook output
print("✅ AICREDITS API key loaded from .env")

# %%
import os
os.environ["JINA_API_KEY"] = os.getenv("JINA_API_KEY")

# %%
Settings.llm = OpenAILike(
    model="openai/gpt-6-luna",
    api_base="https://api.aicredits.in/v1",
    api_key=AICREDITS_API_KEY,
    context_window=128000,
    is_chat_model=True,
    is_function_calling_model=False,
)


# Configure Embedding Model
Settings.embed_model = JinaEmbedding(
    api_key="jina_b6d3bf841afc47df9d66f5457c6ae5dbGEQHMp9czPTXJvkbNZ9PXhYTz0WG",
    model="jina-embeddings-v5-text-small",
    task="retrieval.passage",  # Recommended for document indexing in RAG
    dimensions=1024,           # Max supported: 1024 (options: 32, 64, 128, 256, 512, 768, 1024)
)

# Configure Text Chunking
Settings.chunk_size = 1024           # Tokens per chunk (typical: 512-1024)
Settings.chunk_overlap = 200         # 20% overlap helps preserve context

# Configure Node Parser
Settings.node_parser = SentenceSplitter(
    chunk_size=Settings.chunk_size,
    chunk_overlap=Settings.chunk_overlap,
)

print("✅ Global Settings configured successfully!")
print(f"   LLM: {Settings.llm.model}")
print(f"   Embedding: {Settings.embed_model.model_name}")
print(f"   Chunk size: {Settings.chunk_size} tokens")
print(f"   Chunk overlap: {Settings.chunk_overlap} tokens")

# %%
Settings.embed_model

# %%
response = Settings.llm.complete("Which model are you?")
print(response.text)

# %%
# Check data directory structure
data_dir = Path("C:\AgenticAI\Mlti Tenant RAG\data")
print(f"Data directory exists: {data_dir.exists()}")

if data_dir.exists():
    files = list(data_dir.glob("*.pdf"))
    print(f"\nFound {len(files)} PDF files in research_papers/")
    for f in files:
        print(f"  - {f.name}")

# %%
if any(data_dir.glob("*.pdf")):
    reader = SimpleDirectoryReader(
        input_dir=str(data_dir),
        required_exts=[".pdf"],          # only PDFs
        recursive=True,                   # include subdirectories
        filename_as_id=True,              # use the filename as the document id
    )
    sample_papers = reader.load_data()
    print(f"✅ Loaded {len(sample_papers)} PDF chunk(s) from Data Directory")
    for doc in sample_papers[:5]:
        print(f"  - {doc.metadata.get('file_name', doc.doc_id)} ({len(doc.text)} chars)")
    if len(sample_papers) > 5:
        print(f"  ... and {len(sample_papers) - 5} more")

# %% [markdown]
# ### Custom Metadata Function

# %%
sample_papers[0].metadata.items()

# %%
from datetime import datetime
for doc in sample_papers:
    doc.metadata["processed_date"] = datetime.now().isoformat()
    doc.metadata["char_count"] = len(doc.text)
    doc.metadata["word_count"] = len(doc.text.split())
for key, value in sample_papers[0].metadata.items():
    print(f"  {key}: {value}")

# %% [markdown]
# ### Chunking

# %%
# SentenceSplitter: Respects sentence boundaries
sentence_splitter = SentenceSplitter(
    chunk_size=1024,     # Target tokens per chunk
    chunk_overlap=200,   # Overlap to preserve context
    separator=" ",       # Split on spaces first
)

sentence_nodes = sentence_splitter.get_nodes_from_documents(sample_papers)

print(f"SentenceSplitter Results:")
print(f"  Input documents: {len(sample_papers)}")
print(f"  Output nodes: {len(sentence_nodes)}")
print(f"  Avg chars per node: {sum(len(n.text) for n in sentence_nodes) / len(sentence_nodes):.0f}")

print(f"\nFirst node preview:")
print(f"  Text (first 200 chars): {sentence_nodes[0].text[:200]}...")
print(f"  Metadata: {sentence_nodes[0].metadata}")

# %% [markdown]
# ### Ingestion Pipeline

# %%
# Build ingestion pipeline
from llama_index.core.ingestion import IngestionPipeline
pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=1024, chunk_overlap=200),
        Settings.embed_model,  # Generate embeddings
    ],
)

print("Running ingestion pipeline...")
nodes = pipeline.run(documents=sample_papers, show_progress=True)

print(f"\n✅ Pipeline complete!")
print(f"  Processed {len(sample_papers)} documents")
print(f"  Generated {len(nodes)} nodes")
print(f"  Nodes have embeddings: {nodes[0].embedding is not None}")

# %%
index = VectorStoreIndex(nodes = nodes)

query_engine = index.as_query_engine(
    similarity_top_k=3,
    response_mode="compact"
)
print("✅ Index created from processed nodes")
print(f"  Total nodes indexed: {len(nodes)}")

# %%
# Query about transformers
#query = "What is the Transformer architecture?"
query="What is RAG?"
response = query_engine.query(query)

print(f"Query: {query}\n")
print("Response:")
print(response)
print("\n" + "="*80)

# Examine retrieved sources
print("\nRetrieved Sources:")
for i, source_node in enumerate(response.source_nodes, 1):
    print(f"\nSource {i}:")
    print(f"  Score: {source_node.score:.4f}")
    print(f"  Title: {source_node.metadata.get('title', 'N/A')}")
    print(f"  Year: {source_node.metadata.get('year', 'N/A')}")
    print(f"  Category: {source_node.metadata.get('category', 'N/A')}")
    print(f"  Text preview: {source_node.text[:150]}...")


