"""Opt-in tests against the linked Neon database; all inserted rows are deleted."""

import hashlib
import os
import uuid

import pytest

from app import db
from app.config import get_settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_NEON_INTEGRATION") != "1",
    reason="Set RUN_NEON_INTEGRATION=1 to run the safe, temporary Neon checks.",
)


def test_neon_insert_full_text_vector_retrieval_and_cascade_delete():
    settings = get_settings()
    db.configure(settings)
    suffix = uuid.uuid4().hex
    filename = f"docurag-eval-{suffix}.txt"
    contents = [
        "Solar panels produce direct-current electricity; an inverter changes it to alternating-current power for home appliances.",
        "Lithium iron phosphate batteries store surplus rooftop solar energy for evening use.",
        "A heat pump moves thermal energy from outside to inside using a refrigerant cycle and compressor.",
        "Multifactor authentication requires a password and a one-time code to protect account sign-in.",
    ]
    vectors = []
    for index in range(len(contents)):
        vector = [0.0] * db.EMBEDDING_DIMENSIONS
        vector[index] = 1.0
        vectors.append(vector)
    chunks = [
        {"ordinal": index + 1, "content": content, "page_number": None}
        for index, content in enumerate(contents)
    ]
    document_id = None
    try:
        document_id = db.create_document(
            filename,
            hashlib.sha256(suffix.encode()).hexdigest(),
            0,
            chunks,
            embeddings=vectors,
            embedding_model="test-fixture",
        )
        cases = [
            ("inverter alternating current", 1),
            ("lithium phosphate batteries", 2),
            ("heat pump refrigerant cycle", 3),
            ("multifactor authentication one-time code", 4),
        ]
        reciprocal_ranks = []
        recalls_at_3 = []
        for question, expected_ordinal in cases:
            ranked = db.keyword_search(question, 3)
            ranked_ordinals = [row["ordinal"] for row in ranked]
            reciprocal_ranks.append(
                1 / (ranked_ordinals.index(expected_ordinal) + 1) if expected_ordinal in ranked_ordinals else 0
            )
            recalls_at_3.append(expected_ordinal in ranked_ordinals)

            semantic = db.semantic_search(vectors[expected_ordinal - 1], 1)
            assert semantic[0]["ordinal"] == expected_ordinal

        recall_at_3 = sum(recalls_at_3) / len(cases)
        mean_reciprocal_rank = sum(reciprocal_ranks) / len(cases)
        print(f"synthetic Neon fixture: recall@3={recall_at_3:.2f}, MRR={mean_reciprocal_rank:.2f}")
        assert recall_at_3 == 1.0
        assert mean_reciprocal_rank > 0
        assert len(db.get_document_chunks(document_id)) == len(contents)
    finally:
        if document_id is not None:
            assert db.delete_document(document_id)
            assert db.get_document_chunks(document_id) == []
