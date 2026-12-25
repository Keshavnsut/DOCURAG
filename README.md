# DocuRAG

DocuRAG is a source-grounded document Q&A app. FastAPI serves the existing browser UI and API. Neon PostgreSQL stores document text and metadata, with pgvector for semantic search and PostgreSQL full-text search as a keyword path. Gemini creates embeddings and answers questions.

## Architecture

```text
PDF / DOCX / TXT / MD
  -> validate and extract text
  -> clean and chunk with page metadata
  -> Gemini Embedding 2 (768 dimensions), when configured
  -> Neon PostgreSQL: source text, metadata, vector, and generated tsvector

Question
  -> Gemini query embedding (when available)
  -> pgvector cosine search + PostgreSQL full-text search
  -> reciprocal-rank fusion
  -> Gemini answer with numbered source excerpts
```

The app uses a small SQLAlchemy connection pool and expects `DATABASE_URL` to be Neon’s pooled connection string. Alembic uses `DATABASE_URL_UNPOOLED` for schema changes. The database schema is versioned under `migrations/`; application startup does not create or alter tables. The schema uses a 768 dimensional pgvector column, a cosine HNSW index, a GIN full-text index, foreign keys with cascading deletion, and transaction-scoped writes.

## Local setup

This project has already been linked to its Neon project in this workspace. The Neon CLI stores connection values in the ignored `.env` file. Do not overwrite that file with `.env.example`. For another machine, copy `.env.example` to `.env` and add the pooled and direct connection strings from Neon’s connection details.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
alembic upgrade head
uvicorn app.main:app --reload
```

Open <http://localhost:8000>. The interactive API reference is at <http://localhost:8000/docs>. Docker and Qdrant are not used.

Run local unit and API tests with `python -m pytest -q`. The opt-in Neon integration test inserts synthetic rows, reports Recall@3 and MRR on four fixture questions, checks cosine vector retrieval, then deletes the test document. Run it with `$env:RUN_NEON_INTEGRATION = "1"; python -m pytest -q -s tests/test_neon_integration.py` in PowerShell.

Set `GEMINI_API_KEY` to enable semantic embeddings and generated answers. Without it, uploads are stored and searchable through PostgreSQL full-text retrieval, while chat answers return a provider error because answer generation requires Gemini. Keep database and Gemini credentials out of source control.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Check database connectivity |
| `GET` | `/api/documents` | List documents and chunk indexing counts |
| `POST` | `/api/documents` | Upload PDF, DOCX, TXT, or Markdown |
| `DELETE` | `/api/documents/{id}` | Delete a document and its chunks |
| `POST` | `/api/chat` | Ask a question with `{"question":"..."}` |
| `POST` | `/api/documents/{id}/reindex` | Rebuild embeddings for a document |

Existing API request and response shapes are preserved. `/api/documents/{id}/reindex` remains available for the existing interface.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | required | Neon pooled PostgreSQL URL used by the web app |
| `DATABASE_URL_UNPOOLED` | required for migrations | Neon direct PostgreSQL URL used by Alembic |
| `GEMINI_API_KEY` | empty | Gemini Developer API key |
| `GEMINI_CHAT_MODEL` | `gemini-3.8-flash` | Gemini response model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Embedding model used for all new vectors |
| `GEMINI_EMBEDDING_DIMENSIONS` | `768` | Must match the initial `vector(768)` schema |
| `APP_ACCESS_TOKEN` | empty | Optional shared access token |
| `MAX_UPLOAD_MB` | `20` | Maximum upload size |
| `CHUNK_SIZE` | `1100` | Approximate character chunk limit |
| `CHUNK_OVERLAP` | `160` | Character overlap between adjacent chunks |
| `RETRIEVAL_LIMIT` | `5` | Maximum source chunks per answer |
| `MAX_CONTEXT_CHARS` | `14000` | Maximum excerpt context sent to Gemini |
| `EMBEDDING_BATCH_SIZE` | `32` | Chunks per embedding request |

Embedding 2 is Google’s current multimodal embedding model. For this text RAG pipeline, each chunk is sent as a separate Content object because multiple raw parts can be aggregated into one vector. Document and query inputs use Google’s recommended asymmetric retrieval prefixes. Google recommends output sizes of 768, 1536, or 3072; this schema fixes 768. Changing dimensions or embedding models requires re-embedding every stored chunk; vectors from different embedding models must not be compared together. The `embedding_model` column records which model produced each stored vector. See [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings).

## Render deployment

`render.yaml` describes one free Python web service. It runs Alembic migrations during the build and starts Uvicorn for requests. Set `DATABASE_URL`, `DATABASE_URL_UNPOOLED`, and `GEMINI_API_KEY` in Render when creating the service. Render creates `APP_ACCESS_TOKEN`; retrieve that value from the service environment and enter it in the app’s login dialog. The web process itself keeps no document files, so Neon holds durable document and vector data across app restarts.

Render Free web services spin down after 15 minutes without inbound traffic and take about a minute to wake. Their filesystem is ephemeral, but this app stores persistent data in Neon. Neon and Gemini free access have quotas and terms that can change. Gemini’s current price list shows free-tier access for Gemini 3.8 Flash and Gemini Embedding 2 text inputs; free-tier content may be used to improve Google products. Gemini receives extracted document chunks for embeddings and selected excerpts for answers, so do not upload sensitive material unless those terms are acceptable. Check [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing), [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), and [Render Free limitations](https://render.com/docs/free). No paid service is required by this code, but providers control free-tier availability and quotas.

The deployment still needs a GitHub repository connected to Render. This workspace currently has no Git remote configured, so it is ready to publish but cannot deploy itself to Render yet.

## Current limits and next work

- Scanned PDF OCR is not included; image-only PDFs may produce no chunks.
- Authentication remains one shared token; there are no users, roles, or document ownership boundaries.
- Citation numbers outside the returned source list are removed, but citation support is not independently fact-checked.
- Upload bytes are processed in memory and are not retained. Extracted text and chunks are stored in Neon.
- Automated unit tests cover chunking, source context limits, citation bounds, and hybrid ranking. Live Gemini quality and multi-document retrieval still need an evaluation corpus and labeled questions.
- Production follow-up should add per-user authorization, request rate limits, robust ingestion job handling, operational metrics, and an evaluation set before exposing the app broadly.
