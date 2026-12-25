"""Neon/PostgreSQL persistence and retrieval queries."""

from __future__ import annotations

import ssl
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Column,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    literal_column,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.engine import Engine, make_url

from app.config import Settings

EMBEDDING_DIMENSIONS = 384
metadata = MetaData()
documents = Table(
    "documents",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("filename", String(512), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("content_hash", String(64), nullable=False),
    Column("page_count", Integer, nullable=False, server_default="0"),
)
chunks = Table(
    "chunks",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("document_id", BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("embedding", Vector(EMBEDDING_DIMENSIONS)),
    Column("embedding_model", String(128)),
    Column("page_number", Integer),
    Column(
        "search_vector",
        TSVECTOR,
        Computed("to_tsvector('simple'::regconfig, content)", persisted=True),
        nullable=False,
    ),
    UniqueConstraint("document_id", "ordinal", name="uq_chunks_document_ordinal"),
)
Index("ix_chunks_document_id", chunks.c.document_id)
Index("ix_chunks_search_vector", chunks.c.search_vector, postgresql_using="gin")
Index(
    "ix_chunks_embedding_hnsw",
    chunks.c.embedding,
    postgresql_using="hnsw",
    postgresql_ops={"embedding": "vector_cosine_ops"},
)

_engine: Engine | None = None
_configured_url: str | None = None


def _normalize_url(value: str) -> str:
    value = value.strip()
    if value.startswith("postgres://"):
        value = "postgresql://" + value.removeprefix("postgres://")
    try:
        url = make_url(value)
    except Exception as error:
        raise ValueError("DATABASE_URL must be a PostgreSQL connection URL.") from error
    if not url.drivername.startswith("postgresql"):
        raise ValueError("DATABASE_URL must be a PostgreSQL connection URL.")
    # Neon requires TLS. pg8000 is pure Python, so it works in environments
    # where application-control policy blocks psycopg's native extension.
    query = dict(url.query)
    query.pop("sslmode", None)
    query.pop("channel_binding", None)
    return url.set(drivername="postgresql+pg8000", query=query).render_as_string(hide_password=False)


def configure(settings: Settings) -> Engine:
    """Configure a small pre-ping pool for Neon pooled connections."""
    global _engine, _configured_url
    raw_url = settings.database_url.get_secret_value().strip()
    if not raw_url:
        raise RuntimeError("DATABASE_URL is required. Link the app to Neon and load its .env values.")
    url = _normalize_url(raw_url)
    if _engine is not None and _configured_url == url:
        return _engine
    if _engine is not None:
        _engine.dispose()
    _engine = create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_size=3,
        max_overflow=2,
        pool_timeout=10,
        connect_args={"ssl_context": ssl.create_default_context(), "timeout": 10},
    )
    _configured_url = url
    return _engine


def engine() -> Engine:
    if _engine is None:
        raise RuntimeError("Database is not configured.")
    return _engine


def check_connection() -> None:
    with engine().connect() as connection:
        connection.execute(text("SELECT 1"))


def close() -> None:
    global _engine, _configured_url
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _configured_url = None


def create_document(
    filename: str,
    content_hash: str,
    page_count: int,
    chunk_rows: list[dict[str, Any]],
    embeddings: list[list[float]] | None = None,
    embedding_model: str | None = None,
) -> int:
    with engine().begin() as connection:
        document_id = connection.execute(
            documents.insert()
            .values(filename=filename, content_hash=content_hash, page_count=page_count)
            .returning(documents.c.id)
        ).scalar_one()
        values = []
        for index, chunk in enumerate(chunk_rows):
            values.append(
                {
                    "document_id": document_id,
                    "ordinal": chunk["ordinal"],
                    "content": chunk["content"],
                    "page_number": chunk.get("page_number"),
                    "embedding": embeddings[index] if embeddings else None,
                    "embedding_model": embedding_model if embeddings else None,
                }
            )
        connection.execute(chunks.insert(), values)
    return int(document_id)


def attach_embeddings(document_id: int, rows: list[dict[str, Any]], model: str) -> None:
    with engine().begin() as connection:
        for row in rows:
            connection.execute(
                update(chunks)
                .where(chunks.c.document_id == document_id, chunks.c.ordinal == row["ordinal"])
                .values(embedding=row["embedding"], embedding_model=model)
            )


def delete_document(document_id: int) -> bool:
    with engine().begin() as connection:
        result = connection.execute(documents.delete().where(documents.c.id == document_id))
        return result.rowcount > 0


def list_documents() -> list[dict[str, Any]]:
    statement = (
        select(
            documents.c.id,
            documents.c.filename,
            documents.c.created_at,
            documents.c.page_count,
            func.count(chunks.c.id).label("chunk_count"),
            func.count(chunks.c.embedding).label("indexed_chunk_count"),
        )
        .select_from(documents.outerjoin(chunks, chunks.c.document_id == documents.c.id))
        .group_by(documents.c.id)
        .order_by(documents.c.created_at.desc(), documents.c.id.desc())
    )
    with engine().connect() as connection:
        return [dict(row) for row in connection.execute(statement).mappings().all()]


def get_document_chunks(document_id: int) -> list[dict[str, Any]]:
    statement = (
        select(
            chunks.c.id,
            chunks.c.document_id,
            chunks.c.ordinal,
            chunks.c.content,
            chunks.c.page_number,
            documents.c.filename,
        )
        .join(documents, documents.c.id == chunks.c.document_id)
        .where(chunks.c.document_id == document_id)
        .order_by(chunks.c.ordinal)
    )
    with engine().connect() as connection:
        return [dict(row) for row in connection.execute(statement).mappings().all()]


def semantic_search(vector: list[float], limit: int) -> list[dict[str, Any]]:
    distance = chunks.c.embedding.cosine_distance(vector).label("distance")
    statement = (
        select(
            chunks.c.id,
            chunks.c.document_id,
            chunks.c.ordinal,
            chunks.c.content,
            chunks.c.page_number,
            documents.c.filename,
            distance,
        )
        .join(documents, documents.c.id == chunks.c.document_id)
        .where(chunks.c.embedding.is_not(None))
        .order_by(distance)
        .limit(limit)
    )
    with engine().connect() as connection:
        return [dict(row) for row in connection.execute(statement).mappings().all()]


def keyword_search(question: str, limit: int) -> list[dict[str, Any]]:
    query = func.websearch_to_tsquery(literal_column("'simple'::regconfig"), question)
    rank = func.ts_rank(chunks.c.search_vector, query).label("rank")
    statement = (
        select(
            chunks.c.id,
            chunks.c.document_id,
            chunks.c.ordinal,
            chunks.c.content,
            chunks.c.page_number,
            documents.c.filename,
            rank,
        )
        .join(documents, documents.c.id == chunks.c.document_id)
        .where(chunks.c.search_vector.op("@@")(query))
        .order_by(rank.desc(), chunks.c.id)
        .limit(limit)
    )
    with engine().connect() as connection:
        return [dict(row) for row in connection.execute(statement).mappings().all()]
