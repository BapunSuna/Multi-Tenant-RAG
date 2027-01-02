import logging
import shutil
from pathlib import Path
import threading
from src.config import DATA_DIR
from src.query import query_tenant
from src.ingest import run_ingestion
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

ingest_lock = threading.Lock()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multi-Tenant RAG API",
    description="Tenant-isolated PDF ingestion and retrieval API",
    version="0.1.0",
)


class QueryRequest(BaseModel):
    tenant_id: str = Field(..., min_length=1, description="Unique tenant identifier")
    question: str = Field(
        ..., min_length=1, description="Question to ask the tenant's knowledge base"
    )
    top_k: int = Field(
        default=3, ge=1, le=20, description="Number of chunks to retrieve"
    )


class SourceItem(BaseModel):
    score: float | None = None
    file_name: str = "N/A"
    title: str = "N/A"
    year: str = "N/A"
    category: str = "N/A"
    text_preview: str = ""


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceItem]


class IngestResponse(BaseModel):
    tenant_id: str
    file_name: str
    nodes_processed: int
    message: str


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
def ingest_document(
    tenant_id: str = Form(...),
    file: UploadFile = Form(...),
) -> IngestResponse:
    
    clean_tenant = tenant_id.strip()
    if not clean_tenant:
        raise HTTPException(status_code=400, detail="tenant_id cannot be empty.")

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    # Prevent directory traversal in uploaded filenames
    safe_filename = Path(file.filename).name
    tenant_dir = DATA_DIR / clean_tenant
    tenant_dir.mkdir(parents=True, exist_ok=True)
    dest_path = tenant_dir / safe_filename

    try:
        with dest_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(
            "Saved '%s' for tenant '%s'; running ingestion", safe_filename, clean_tenant
        )

        with ingest_lock:
            nodes_processed = run_ingestion(data_dir=tenant_dir, tenant_id=clean_tenant)

        status_msg = (
            f"Indexed {nodes_processed} new/updated chunks."
            if nodes_processed > 0
            else "File unchanged; skipped duplicate embedding."
        )

        return IngestResponse(
            tenant_id=clean_tenant,
            file_name=safe_filename,
            nodes_processed=nodes_processed,
            message=status_msg,
        )
    
    except Exception as exc:
        logger.exception("Ingestion failed for tenant '%s'", clean_tenant)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    finally:
        file.file.close()


@app.post("/query", response_model=QueryResponse)
def query_documents(payload: QueryRequest) -> QueryResponse:
    clean_tenant = payload.tenant_id.strip()
    clean_question = payload.question.strip()

    if not clean_tenant or not clean_question:
        raise HTTPException(
            status_code=400, detail="tenant_id and question cannot be empty."
        )

    try:
        logger.info("Querying tenant '%s' (top_k=%d)", clean_tenant, payload.top_k)
        result = query_tenant(
            question=clean_question,
            tenant_id=clean_tenant,
            top_k=payload.top_k,
        )
        return QueryResponse(**result)
    
    except Exception as exc:
        logger.exception("Query failed for tenant '%s'", clean_tenant)
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc
