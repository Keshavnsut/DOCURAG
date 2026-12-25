from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from app import main


def client_without_auth(monkeypatch):
    monkeypatch.setattr(main, "settings", main.settings.model_copy(update={"app_access_token": None}))
    return TestClient(main.app)


def test_upload_endpoint_preserves_response_shape(monkeypatch):
    client = client_without_auth(monkeypatch)
    monkeypatch.setattr(main, "ingest_document", lambda *args: (23, 4, True))

    response = client.post("/api/documents", files={"file": ("guide.txt", b"valid text", "text/plain")})

    assert response.status_code == 201
    assert response.json() == {"id": 23, "filename": "guide.txt", "chunks": 4, "semantic_embeddings": True}


def test_upload_endpoint_rejects_unsupported_file(monkeypatch):
    client = client_without_auth(monkeypatch)

    response = client.post("/api/documents", files={"file": ("program.exe", b"not allowed")})

    assert response.status_code == 415


def test_existing_frontend_is_served(monkeypatch):
    client = client_without_auth(monkeypatch)

    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_chat_returns_sources_and_removes_out_of_range_citations(monkeypatch):
    client = client_without_auth(monkeypatch)
    source = {
        "id": 3,
        "ordinal": 2,
        "document_id": 1,
        "filename": "guide.txt",
        "page_number": None,
        "content": "The guide says the answer is 42.",
    }
    monkeypatch.setattr(main, "retrieve", lambda question, settings, provider: ([source], "hybrid"))
    monkeypatch.setattr(main, "provider", SimpleNamespace(answer=lambda question, context: "Answer [1], invalid [4]."))

    response = client.post("/api/chat", json={"question": "What is the answer?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Answer [1], invalid."
    assert response.json()["retrieval"] == "hybrid"
    assert response.json()["sources"][0]["filename"] == "guide.txt"


def test_database_failure_returns_safe_service_error(monkeypatch):
    client = client_without_auth(monkeypatch)

    def fail_list_documents():
        raise SQLAlchemyError("sensitive connection detail")

    monkeypatch.setattr(main.db, "list_documents", fail_list_documents)
    response = client.get("/api/documents")

    assert response.status_code == 503
    assert "sensitive connection detail" not in response.text
