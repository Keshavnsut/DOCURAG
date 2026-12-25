# DocuRAG

DocuRAG is a source-grounded document Q&A app. FastAPI serves the existing browser UI and API. Neon PostgreSQL stores document text and metadata, with pgvector for semantic search and PostgreSQL full-text search as a keyword path. FastEmbed creates vectors locally on the web service; Groq generates answers from retrieved excerpts.

## Architecture

```text
PDF / DOCX / TXT / MD
  -> validate and extract text
  -> clean and chunk with page metadata
  -> local FastEmbed model BAAI/bge-small-en-v1.5 (384 dimensions)
  -> Neon PostgreSQL: source text, metadata, vector, and generated tsvector

Question
  -> local query embedding
  -> pgvector cosine search + PostgreSQL full-text search
  -> reciprocal-rank fusion
  -> Groq answer with numbered source excerpts
```

The app uses a small SQLAlchemy connection pool and expects `DATABASE_URL` to be Neon’s pooled connection string. Alembic uses `DATABASE_URL_UNPOOLED` for schema changes. The database schema is versioned under `migrations/`; application startup does not create or alter tables. The schema uses a 384 dimensional pgvector column, a cosine HNSW index, a GIN full-text index, foreign keys with cascading deletion, and transaction-scoped writes.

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

Set `GROQ_API_KEY` to enable Groq-generated answers. FastEmbed downloads its public ONNX model on the first upload, reindex, or chat request that needs vectors; document text is embedded on the service and is not sent to an embedding API. If model loading or inference fails, uploads and questions fall back to PostgreSQL full-text retrieval. Groq receives the question and selected source excerpts to generate each answer. Keep database and Groq credentials out of source control.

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
| `GROQ_API_KEY` | empty | Groq API key |
| `GROQ_CHAT_MODEL` | `openai/gpt-oss-20b` | Groq chat model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local CPU embedding model |
| `EMBEDDING_DIMENSIONS` | `384` | Must match the `vector(384)` schema |
| `APP_ACCESS_TOKEN` | empty | Optional shared access token |
| `MAX_UPLOAD_MB` | `20` | Maximum upload size |
| `CHUNK_SIZE` | `1100` | Approximate character chunk limit |
| `CHUNK_OVERLAP` | `160` | Character overlap between adjacent chunks |
| `RETRIEVAL_LIMIT` | `5` | Maximum source chunks per answer |
| `MAX_CONTEXT_CHARS` | `14000` | Maximum excerpt context sent to Groq |
| `EMBEDDING_BATCH_SIZE` | `8` | Local chunks per inference batch |

The local BGE model emits 384-dimensional vectors. Changing embedding models requires re-embedding every stored chunk; vectors from different embedding models must not be compared together. The `embedding_model` column records which model produced each stored vector. FastEmbed uses ONNX Runtime and does not need a GPU or the large PyTorch runtime; see the [FastEmbed project](https://github.com/qdrant/fastembed).

Migration `0002_groq_vectors` cleared vectors created by Gemini. Migration `0003_fastembed_384` changes the pgvector column to 384 dimensions and clears any vectors created by the previous provider. After deployment, use each document's **Index** button to rebuild its local semantic vectors. Documents remain searchable by keywords until reindexed.

## Render deployment

`render.yaml` describes one free Python web service. It runs Alembic migrations during the build and starts Uvicorn for requests. Set `DATABASE_URL`, `DATABASE_URL_UNPOOLED`, and `GROQ_API_KEY` in Render when creating the service. The default blueprint does not set `APP_ACCESS_TOKEN`, so API routes are public. Add a non-empty `APP_ACCESS_TOKEN` in Render to require the shared token. Neon holds durable document text and vectors across app restarts.

Render Free web services have 512 MB RAM, spin down after 15 minutes without inbound traffic, and take about a minute to wake. Their filesystem is ephemeral, so the local FastEmbed model may need to download again after a restart or redeploy. Lazy loading, one inference thread, and an 8-item batch limit reduce memory use, though model initialization and inference may still be slow or exceed the free instance's resources. See [Render Free limitations](https://render.com/docs/free) and the [FastEmbed project](https://github.com/qdrant/fastembed). Groq plan limits and pricing can change; check [Groq's current models and rates](https://console.groq.com/docs/models) and [rate limits](https://console.groq.com/docs/rate-limits). No paid service is required by this code, but provider quotas and free hosting availability can change.

## Current limits and next work

- Scanned PDF OCR is not included; image-only PDFs may produce no chunks.
- The default local BGE model is English-focused. Multilingual collections may need a different local embedding model and a full reindex.
- There are no user accounts, roles, or document ownership boundaries. Without `APP_ACCESS_TOKEN`, document listing, uploads, deletion, and chat are public.
- Citation numbers outside the returned source list are removed, but citation support is not independently fact-checked.
- Upload bytes are processed in memory and are not retained. Extracted text and chunks are stored in Neon.
- Automated unit tests cover chunking, source context limits, citation bounds, and hybrid ranking. Live Groq quality and multi-document retrieval still need an evaluation corpus and labeled questions.
- Production follow-up should add per-user authorization, request rate limits, robust ingestion job handling, operational metrics, and an evaluation set before exposing the app broadly.
