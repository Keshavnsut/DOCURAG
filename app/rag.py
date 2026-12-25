import hashlib
import logging

from sqlalchemy.exc import SQLAlchemyError

from app import db
from app.config import Settings
from app.ingestion import chunk_document, extract_document
from app.providers.local_embeddings import EmbeddingError, LocalEmbeddingProvider

logger = logging.getLogger(__name__)


def ingest_document(
    filename: str,
    content: bytes,
    settings: Settings,
    embedding_provider: LocalEmbeddingProvider,
) -> tuple[int, int, bool]:
    try:
        pages, page_count = extract_document(filename, content)
    except Exception as error:
        raise ValueError("Could not read this document. Check that the file is valid and not damaged.") from error
    text_chunks = chunk_document(pages, settings.chunk_size, settings.chunk_overlap)
    if not text_chunks:
        raise ValueError("No readable text was found in this file.")

    chunks = [
        {"ordinal": chunk.ordinal, "content": chunk.content, "page_number": chunk.page_number}
        for chunk in text_chunks
    ]
    embeddings = None
    try:
        embeddings = embedding_provider.embed_documents([chunk["content"] for chunk in chunks])
    except EmbeddingError as error:
        logger.info("Saving document for keyword retrieval because local embeddings are unavailable: %s", error)

    document_id = db.create_document(
        filename,
        hashlib.sha256(content).hexdigest(),
        page_count,
        chunks,
        embeddings=embeddings,
        embedding_model=settings.embedding_model if embeddings else None,
    )
    return document_id, len(chunks), embeddings is not None


def reindex_document(document_id: int, settings: Settings, embedding_provider: LocalEmbeddingProvider) -> int:
    rows = db.get_document_chunks(document_id)
    if not rows:
        raise ValueError("Document not found.")
    vectors = embedding_provider.embed_documents([row["content"] for row in rows])
    db.attach_embeddings(
        document_id,
        [{"ordinal": row["ordinal"], "embedding": vector} for row, vector in zip(rows, vectors, strict=True)],
        settings.embedding_model,
    )
    return len(rows)


def retrieve(
    question: str,
    settings: Settings,
    embedding_provider: LocalEmbeddingProvider,
) -> tuple[list[dict], str]:
    semantic_rows: list[dict] = []
    try:
        query_vector = embedding_provider.embed_query(question)
        semantic_rows = db.semantic_search(query_vector, settings.retrieval_limit * 3)
    except EmbeddingError as error:
        logger.info("Semantic retrieval unavailable; using PostgreSQL full-text search: %s", error)
    except SQLAlchemyError as error:
        logger.warning("Vector query failed; trying PostgreSQL full-text search (type=%s)", type(error).__name__)

    keyword_rows = db.keyword_search(question, settings.retrieval_limit * 3)
    semantic_ids = [int(row["id"]) for row in semantic_rows]
    keyword_ids = [int(row["id"]) for row in keyword_rows]
    rows_by_id = {int(row["id"]): row for row in semantic_rows + keyword_rows}

    if semantic_ids:
        rrf_scores: dict[int, float] = {}
        for rank, chunk_id in enumerate(semantic_ids, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 0.7 / (60 + rank)
        for rank, chunk_id in enumerate(keyword_ids, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 0.3 / (60 + rank)
        ranked_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        mode = "hybrid" if keyword_ids else "semantic"
    else:
        ranked_ids = keyword_ids
        mode = "keyword"

    sources = []
    seen_content: set[str] = set()
    for chunk_id in ranked_ids:
        row = rows_by_id[chunk_id]
        content_key = " ".join(row["content"].split()).casefold()
        if content_key in seen_content:
            continue
        seen_content.add(content_key)
        sources.append(
            {
                "id": row["id"],
                "ordinal": row["ordinal"],
                "document_id": row["document_id"],
                "filename": row["filename"],
                "page_number": row["page_number"],
                "content": row["content"],
            }
        )
        if len(sources) >= settings.retrieval_limit:
            break
    return sources, mode if sources else "none"


def build_context(sources: list[dict], max_context_chars: int) -> str:
    sections = []
    remaining = max_context_chars
    for index, source in enumerate(sources, start=1):
        location = f"page {source['page_number']}, " if source.get("page_number") else ""
        header = f"[{index}] {source['filename']} ({location}chunk {source['ordinal']})"
        budget = remaining - len(header) - 1
        excerpt = source["content"][: max(0, budget)]
        if not excerpt:
            break
        sections.append(f"{header}\n{excerpt}")
        remaining -= len(header) + len(excerpt) + 2
        if remaining <= 0:
            break
    return "\n\n".join(sections)
