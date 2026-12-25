"""Switch the pgvector column to local FastEmbed vectors."""

from alembic import op

revision = "0003_fastembed_384"
down_revision = "0002_groq_vectors"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_chunks_embedding_hnsw")
    op.execute("UPDATE chunks SET embedding = NULL, embedding_model = NULL")
    op.execute("ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(384) USING NULL::vector(384)")
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw ON chunks "
        "USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_chunks_embedding_hnsw")
    op.execute("ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(768) USING NULL::vector(768)")
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw ON chunks "
        "USING hnsw (embedding vector_cosine_ops)"
    )
