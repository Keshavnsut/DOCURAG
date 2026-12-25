from io import BytesIO

from docx import Document
import pymupdf

from app import rag
from app.config import Settings
from app.ingestion import extract_document
from app.providers.groq import GroqProvider
from app.providers.local_embeddings import LocalEmbeddingProvider


def test_local_embeddings_use_expected_dimensions_and_query_path():
    calls = []
    vector = [0.0] * 384

    class FakeEmbeddings:
        @staticmethod
        def embed(texts, batch_size):
            calls.append(("documents", list(texts), batch_size))
            return [vector for _ in texts]

        @staticmethod
        def query_embed(text):
            calls.append(("query", text))
            return [vector]

    settings = Settings(_env_file=None)
    provider = LocalEmbeddingProvider(settings)
    provider._model = FakeEmbeddings()

    vectors = provider.embed_documents(["first chunk", "second chunk"])
    query = provider.embed_query("question about the guide")

    assert len(vectors) == 2 and all(len(item) == 384 for item in vectors)
    assert calls == [
        ("documents", ["first chunk", "second chunk"], settings.embedding_batch_size),
        ("query", "question about the guide"),
    ]
    assert len(query) == 384


def test_ingestion_extracts_chunks_and_persists_embeddings(monkeypatch):
    persisted = {}

    def save_document(filename, content_hash, page_count, chunks, embeddings=None, embedding_model=None):
        persisted.update(
            filename=filename,
            content_hash=content_hash,
            page_count=page_count,
            chunks=chunks,
            embeddings=embeddings,
            embedding_model=embedding_model,
        )
        return 41

    class FakeProvider:
        def embed_documents(self, texts):
            return [[0.0] * 384 for _ in texts]

    monkeypatch.setattr(rag.db, "create_document", save_document)
    settings = Settings(_env_file=None)
    content = b"The document explains PostgreSQL vector search and metadata storage."

    document_id, chunk_count, embedded = rag.ingest_document("guide.txt", content, settings, FakeProvider())

    assert document_id == 41
    assert chunk_count == len(persisted["chunks"]) == 1
    assert embedded is True
    assert persisted["embedding_model"] == settings.embedding_model
    assert persisted["content_hash"]


def test_transient_groq_error_is_retried(monkeypatch):
    waits = []
    attempts = {"count": 0}

    def operation():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("503 temporarily unavailable")
        return "ok"

    monkeypatch.setattr("app.providers.groq.time.sleep", lambda delay: waits.append(delay))

    assert GroqProvider._request_with_retry(operation) == "ok"
    assert attempts["count"] == 2
    assert waits == [0.5]


def test_pdf_and_docx_text_extraction_preserves_available_metadata():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "PDF extraction test paragraph.")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    pdf_pages, page_count = extract_document("fixture.pdf", pdf_bytes)
    assert page_count == 1
    assert pdf_pages[0].page_number == 1
    assert "PDF extraction test paragraph" in pdf_pages[0].text

    document = Document()
    document.add_paragraph("DOCX extraction test paragraph.")
    buffer = BytesIO()
    document.save(buffer)
    docx_pages, docx_page_count = extract_document("fixture.docx", buffer.getvalue())
    assert docx_page_count == 0
    assert docx_pages[0].page_number is None
    assert "DOCX extraction test paragraph" in docx_pages[0].text
