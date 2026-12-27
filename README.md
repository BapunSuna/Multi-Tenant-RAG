# Multi-Tenant RAG Pipeline

A modular Retrieval-Augmented Generation (RAG) pipeline built with **LlamaIndex**, **ChromaDB**, **Jina AI Embeddings**, and **OpenAI-compatible LLMs**. It isolates document ingestion and querying per tenant using strict metadata filtering and upsert-based deduplication.

---

## Features

* **Tenant Isolation:** Tags every ingested document chunk with a `tenant_id` and enforces ChromaDB metadata filters at query time so tenants only access their own data.
* **Duplicate Prevention:** Uses deterministic tenant-scoped document IDs (`tenant_id::file_name::page_label`), SHA-256 content hashes, and a persistent LlamaIndex `docstore.json` (`DocstoreStrategy.UPSERTS`) to skip unchanged PDFs and update modified ones.
* **Asymmetric Embeddings:** Uses `jina-embeddings-v5-text-small` with `task="retrieval.passage"` during ingestion and `task="retrieval.query"` during retrieval.
* **Modular CLI Pipeline:** Run ingestion, querying, or the full end-to-end pipeline from a single entry point (`src/main.py`).

---

## Project Structure

```text
Multi-Tenant-RAG/
├── data/                   # Input PDF documents
├── Notebooks/
│   └── 01_Basic_RAG.ipynb  # Prototyping and exploration notebook
├── src/
│   ├── __init__.py
│   ├── config.py           # Environment loading, LLM, embedder, and ChromaDB setup
│   ├── ingest.py           # PDF loading, metadata tagging, chunking, and upsert ingestion
│   ├── query.py            # Tenant-filtered retrieval and response synthesis
│   └── main.py             # CLI entry point orchestrating ingestion and querying
├── .env                    # Local API keys (ignored by Git)
├── .gitignore
├── pyproject.toml
└── uv.lock
```

---

## Setup & Installation

### 1. Prerequisites
* Python 3.11+
* `uv` package manager

### 2. Clone & Install Dependencies
```bash
git clone <your-repository-url>
cd Multi-Tenant-RAG
uv sync
```

### 3. Configure Environment Variables
Create a `.env` file in the project root with your API credentials:

```env
AICREDITS_API_KEY=your_aicredits_api_key
AICREDITS_BASE_URL=https://aicredits.in/v1
JINA_API_KEY=your_jina_api_key
```

---

## Usage

Place your PDF documents inside the `data/` directory, then run the pipeline from the project root.

### Run Full Pipeline (Ingest + Query)
```bash
uv run python -m src.main --tenant tenant_a --query "What is RAG?"
```

### Query Existing Index Only (Skip Ingestion)
```bash
uv run python -m src.main --tenant tenant_a --query "What is RAG?" --skip-ingest
```

### Run Individual Stages
```bash
# Ingest documents only
uv run python -m src.ingest

# Run standalone query script
uv run python -m src.query
```

---

## Roadmap

* Per-tenant subfolder ingestion (`data/<tenant_id>/`)
* Cross-tenant retrieval isolation tests
* Cohere reranking post-processor (`llama-index-postprocessor-cohere-rerank`)
* FastAPI REST endpoints (`POST /ingest`, `POST /query`)
