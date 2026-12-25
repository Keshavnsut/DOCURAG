from contextlib import asynccontextmanager
import hmac
import logging
import re
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from app import db
from app.config import get_settings
from app.providers.groq import GroqProvider, ProviderError
from app.providers.local_embeddings import EmbeddingError, LocalEmbeddingProvider
from app.rag import build_context, ingest_document, reindex_document, retrieve

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()
provider = GroqProvider(settings)
embedding_provider = LocalEmbeddingProvider(settings)
STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.configure(settings)
    db.check_connection()
    logger.info("Connected to the configured PostgreSQL database")
    yield
    db.close()


app = FastAPI(title="DocuRAG", version="0.3.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def protect_api(request, call_next):
    configured_token = settings.app_access_token.get_secret_value().strip() if settings.app_access_token else ""
    public_paths = {"/api/health", "/api/config"}
    if configured_token and request.url.path.startswith("/api/") and request.url.path not in public_paths:
        supplied_token = request.headers.get("X-DocuRAG-Token", "")
        if not hmac.compare_digest(supplied_token, configured_token):
            return JSONResponse(status_code=401, content={"detail": "Enter the DocuRAG access token."})
    return await call_next(request)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class DocumentSummary(BaseModel):
    id: int
    filename: str
    created_at: datetime
    page_count: int
    chunk_count: int
    indexed_chunk_count: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]


class UploadResponse(BaseModel):
    id: int
    filename: str
    chunks: int
    semantic_embeddings: bool


class ReindexResponse(BaseModel):
    id: int
    chunks: int
    semantic_embeddings: bool


class SourceResponse(BaseModel):
    number: int
    filename: str
    chunk: int
    page: int | None
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    retrieval: str
    sources: list[SourceResponse]


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    try:
        db.check_connection()
    except Exception as error:
        logger.warning("Database health check failed: %s", type(error).__name__)
        raise HTTPException(503, "Database unavailable.") from error
    return {"status": "ok"}


@app.get("/api/config")
def public_config():
    return {"auth_required": bool(settings.app_access_token and settings.app_access_token.get_secret_value().strip())}


@app.get("/api/documents", response_model=DocumentListResponse)
def list_documents():
    try:
        return {"documents": db.list_documents()}
    except SQLAlchemyError as error:
        logger.error("Could not list documents (type=%s)", type(error).__name__)
        raise HTTPException(503, "Document storage is unavailable.") from error


@app.post("/api/documents", status_code=201, response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)):
    filename = (file.filename or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, "Supported formats are .pdf, .docx, .txt, and .md.")
    content = file.file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit.")
    if not content:
        raise HTTPException(422, "The uploaded file is empty.")
    if suffix == ".pdf" and not content.lstrip().startswith(b"%PDF-"):
        raise HTTPException(422, "The file contents do not look like a PDF.")
    if suffix == ".docx" and not content.startswith(b"PK"):
        raise HTTPException(422, "The file contents do not look like a DOCX document.")

    try:
        document_id, chunk_count, embedded = ingest_document(filename, content, settings, embedding_provider)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except SQLAlchemyError as error:
        logger.error("Document persistence failed (type=%s)", type(error).__name__)
        raise HTTPException(503, "Document storage is unavailable.") from error
    except Exception as error:
        logger.error("Document ingestion failed (type=%s)", type(error).__name__)
        raise HTTPException(500, "Document ingestion failed. Check the server logs for details.") from error
    return {"id": document_id, "filename": filename, "chunks": chunk_count, "semantic_embeddings": embedded}


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: int):
    try:
        deleted = db.delete_document(document_id)
    except SQLAlchemyError as error:
        logger.error("Could not delete document %s (type=%s)", document_id, type(error).__name__)
        raise HTTPException(503, "Document storage is unavailable.") from error
    if not deleted:
        raise HTTPException(404, "Document not found.")
    return Response(status_code=204)


@app.post("/api/documents/{document_id}/reindex", response_model=ReindexResponse)
def reindex_existing_document(document_id: int):
    try:
        chunk_count = reindex_document(document_id, settings, embedding_provider)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    except EmbeddingError as error:
        raise HTTPException(503, str(error)) from error
    except SQLAlchemyError as error:
        logger.error("Could not reindex document %s (type=%s)", document_id, type(error).__name__)
        raise HTTPException(503, "Document storage is unavailable.") from error
    return {"id": document_id, "chunks": chunk_count, "semantic_embeddings": True}


def _keep_valid_source_citations(answer: str, source_count: int) -> str:
    def replace(match: re.Match[str]) -> str:
        return match.group(0) if 1 <= int(match.group(1)) <= source_count else ""

    cleaned = re.sub(r"\[(\d+)\]", replace, answer)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    return re.sub(r" {2,}", " ", cleaned).strip()


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Enter a question.")
    try:
        sources, retrieval_mode = retrieve(question, settings, embedding_provider)
    except SQLAlchemyError as error:
        logger.error("Document retrieval failed (type=%s)", type(error).__name__)
        raise HTTPException(503, "Document retrieval is unavailable.") from error
    if not sources:
        raise HTTPException(404, "No relevant excerpts found. Upload documents and ask about their content.")
    try:
        answer = provider.answer(question, build_context(sources, settings.max_context_chars))
    except ProviderError as error:
        raise HTTPException(502, str(error)) from error
    answer = _keep_valid_source_citations(answer, len(sources))
    return {
        "answer": answer,
        "retrieval": retrieval_mode,
        "sources": [
            {
                "number": index,
                "filename": source["filename"],
                "chunk": source["ordinal"],
                "page": source["page_number"],
                "excerpt": source["content"],
            }
            for index, source in enumerate(sources, start=1)
        ],
    }
