from types import SimpleNamespace

from app import rag
from app.config import Settings
from app.ingestion import PageText, chunk_document
from app.main import _keep_valid_source_citations
from app.rag import build_context, retrieve


def test_chunking_keeps_pdf_pages_separate():
    pages = [PageText("alpha " * 60, 1), PageText("bravo " * 60, 2)]
    chunks = chunk_document(pages, chunk_size=100, overlap=12)

    assert chunks
    assert all(chunk.page_number == 1 for chunk in chunks if "alpha" in chunk.content)
    assert all(chunk.page_number == 2 for chunk in chunks if "bravo" in chunk.content)
    assert all(not ("alpha" in chunk.content and "bravo" in chunk.content) for chunk in chunks)


def test_context_obeys_character_limit_and_keeps_source_labels():
    sources = [
        {"filename": "guide.txt", "ordinal": 3, "page_number": 2, "content": "x" * 500},
        {"filename": "notes.md", "ordinal": 1, "page_number": None, "content": "y" * 500},
    ]

    context = build_context(sources, max_context_chars=180)

    assert len(context) <= 180
    assert "[1] guide.txt (page 2, chunk 3)" in context


def test_hybrid_retrieval_fuses_semantic_and_keyword_ranks(monkeypatch):
    rows = {
        1: {"id": 1, "document_id": 10, "ordinal": 1, "content": "semantic first", "page_number": 1, "filename": "a.txt"},
        2: {"id": 2, "document_id": 11, "ordinal": 1, "content": "both signals", "page_number": None, "filename": "b.txt"},
        3: {"id": 3, "document_id": 12, "ordinal": 1, "content": "keyword only", "page_number": None, "filename": "c.txt"},
    }
    monkeypatch.setattr(rag.db, "semantic_search", lambda vector, limit: [rows[1], rows[2]])
    monkeypatch.setattr(rag.db, "keyword_search", lambda question, limit: [rows[2], rows[3]])
    provider = SimpleNamespace(embed_query=lambda question: [0.1] * 384)

    sources, mode = retrieve("question", Settings(_env_file=None), provider)

    assert mode == "hybrid"
    assert [source["id"] for source in sources] == [2, 1, 3]


def test_invalid_source_citations_are_removed():
    answer = "Supported by [1], but this [9] source does not exist."

    assert _keep_valid_source_citations(answer, 2) == "Supported by [1], but this source does not exist."


def test_provider_error_falls_back_to_full_text(monkeypatch):
    monkeypatch.setattr(rag.db, "semantic_search", lambda vector, limit: [])
    expected = {"id": 7, "document_id": 2, "ordinal": 4, "content": "source", "page_number": 1, "filename": "doc.pdf", "rank": 0.3}
    monkeypatch.setattr(rag.db, "keyword_search", lambda question, limit: [expected])

    class NoEmbeddingProvider:
        @staticmethod
        def embed_query(_question):
            from app.providers.local_embeddings import EmbeddingError
            raise EmbeddingError("local model unavailable")

    sources, mode = retrieve("question", Settings(_env_file=None), NoEmbeddingProvider())

    assert mode == "keyword"
    assert sources[0]["filename"] == "doc.pdf"


def test_retrieval_removes_duplicate_passages(monkeypatch):
    rows = [
        {"id": 1, "document_id": 1, "ordinal": 1, "content": "Repeated passage.", "page_number": 1, "filename": "one.pdf"},
        {"id": 2, "document_id": 2, "ordinal": 1, "content": " repeated   passage. ", "page_number": 1, "filename": "two.pdf"},
        {"id": 3, "document_id": 2, "ordinal": 2, "content": "A different passage.", "page_number": 2, "filename": "two.pdf"},
    ]
    monkeypatch.setattr(rag.db, "semantic_search", lambda vector, limit: rows)
    monkeypatch.setattr(rag.db, "keyword_search", lambda question, limit: [])
    provider = SimpleNamespace(embed_query=lambda question: [0.0] * 384)

    sources, mode = retrieve("question", Settings(_env_file=None), provider)

    assert mode == "semantic"
    assert [source["id"] for source in sources] == [1, 3]
