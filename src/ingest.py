import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from llama_index.core import SimpleDirectoryReader
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document
from llama_index.core.storage.docstore import SimpleDocumentStore
from src.config import DOCSTORE_DIR
from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    PROJECT_ROOT,
    get_embed_model,
    get_vector_store,
    get_qdrant_client
)

logger = logging.getLogger(__name__)
DOCSTORE_PATH = DOCSTORE_DIR / "docstore.json"


def _compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of file contents to detect changes."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def load_and_tag_documents(data_dir: Path, tenant_id: str) -> list[Document]:
    """Load PDFs recursively and attach tenant + document statistics metadata."""
    if not data_dir.exists() or not any(data_dir.rglob("*.pdf")):
        logger.warning("No PDF files found in %s", data_dir)
        return []

    reader = SimpleDirectoryReader(
        input_dir=str(data_dir),
        required_exts=[".pdf"],
        recursive=True,
        filename_as_id=True,
    )
    documents = reader.load_data()
    timestamp = datetime.now(timezone.utc).isoformat()

    for idx, doc in enumerate(documents):
        file_path = Path(doc.metadata["file_path"])
        file_name = doc.metadata.get("file_name", file_path.name)
        page_label = doc.metadata.get("page_label", str(idx))

        # 1. Deterministic tenant-scoped doc_id (prevents cross-tenant collisions)
        doc.id_ = f"{tenant_id}::{file_name}::page_{page_label}"

        # 2. Content hash so LlamaIndex detects when a file is edited
        doc.metadata["tenant_id"] = tenant_id
        doc.metadata["file_hash"] = _compute_file_hash(file_path)
        doc.metadata["processed_date"] = timestamp
        doc.metadata["char_count"] = len(doc.text)
        doc.metadata["word_count"] = len(doc.text.split())

    logger.info("Loaded %d PDF page(s) for tenant '%s'", len(documents), tenant_id)
    return documents


def run_ingestion(data_dir: Path = DATA_DIR, tenant_id: str = "tenant_a") -> int:
    """Run SentenceSplitter + JinaEmbedding pipeline and persist nodes to ChromaDB."""
    documents = load_and_tag_documents(data_dir=data_dir, tenant_id=tenant_id)
    if not documents:
        return 0

    DOCSTORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    docstore = (
        SimpleDocumentStore.from_persist_path(str(DOCSTORE_PATH))
        if DOCSTORE_PATH.exists()
        else SimpleDocumentStore()
    )

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                separator=" ",
            ),
            get_embed_model(task="retrieval.passage"),
        ],
        vector_store=get_vector_store(),
        docstore=docstore,
        docstore_strategy=DocstoreStrategy.UPSERTS,
    )

    nodes = pipeline.run(documents=documents, show_progress=False)
    docstore.persist(str(DOCSTORE_PATH))
    logger.info(
        "Processed %d new/updated nodes for tenant '%s' (unchanged skipped)",
        len(nodes),
        tenant_id,
    )
    return len(nodes)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_ingestion(data_dir=DATA_DIR, tenant_id="tenant_a")
