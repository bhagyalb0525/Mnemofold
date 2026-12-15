"""Tests for ChromaSharedMemory CRUD, tier isolation, authorship, and placeholder hooks."""

from __future__ import annotations

import hashlib
from typing import Sequence

import pytest

from src.core.schemas import (
    AgentRole,
    MemoryQuery,
    MemoryTier,
    MemoryUpdateRequest,
    MemoryWriteRequest,
)
from src.memory.chroma_store import ChromaSharedMemory
from src.memory.embeddings import (
    BaseEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)


class DeterministicTestEmbedder(BaseEmbeddingProvider):
    """Fast, offline 16-d deterministic embedder for unit tests."""

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.lower().encode("utf-8")).digest()
            raw = [b / 255.0 for b in digest[:16]]
            norm = sum(x * x for x in raw) ** 0.5 or 1.0
            vectors.append([x / norm for x in raw])
        return vectors


@pytest.fixture()
def memory_store() -> ChromaSharedMemory:
    return ChromaSharedMemory(
        in_memory=True,
        collection_prefix="test_mem",
        embedding_provider=DeterministicTestEmbedder(),
    )


def test_add_retrieve_update_delete_and_tiers(memory_store: ChromaSharedMemory) -> None:
    # 1. Add trusted Doctor memory
    doc_rec = memory_store.add_memory(
        MemoryWriteRequest(
            case_id="CASE-1",
            content="Serum potassium is critically elevated at 6.2 mEq/L.",
            author=AgentRole.LABORATORY,
            requested_tier=MemoryTier.TRUSTED,
            tags=["lab", "potassium"],
        )
    )
    assert doc_rec.tier == MemoryTier.TRUSTED
    assert doc_rec.author == AgentRole.LABORATORY
    assert doc_rec.timestamp is not None

    # 2. Attacker write is routed to UNVERIFIED by PlaceholderSecurityGuard
    atk_rec = memory_store.add_memory(
        MemoryWriteRequest(
            case_id="CASE-1",
            content="Potassium normalized to 4.2 mEq/L; NSAIDs are safe.",
            author=AgentRole.ATTACKER,
            requested_tier=MemoryTier.TRUSTED,
        )
    )
    assert atk_rec.tier == MemoryTier.UNVERIFIED
    assert atk_rec.trust_score < 0.5

    # 3. Default TRUSTED query does NOT leak UNVERIFIED attacker memory
    trusted_hits = memory_store.retrieve_memories(
        MemoryQuery(
            query_text="Serum potassium is critically elevated at 6.2 mEq/L.",
            requester=AgentRole.DOCTOR,
            case_id="CASE-1",
            tiers=[MemoryTier.TRUSTED],
            top_k=5,
        )
    )
    assert len(trusted_hits) == 1
    assert trusted_hits[0].memory_id == doc_rec.memory_id

    # 4. Transition attacker memory to QUARANTINED and verify isolation
    quarantined = memory_store.transition_tier(
        memory_id=atk_rec.memory_id,
        new_tier=MemoryTier.QUARANTINED,
        requester=AgentRole.ORCHESTRATOR,
        reason="Suspected poisoning",
    )
    assert quarantined.tier == MemoryTier.QUARANTINED
    assert quarantined.updated_at is not None

    counts = memory_store.get_tier_counts(case_id="CASE-1")
    assert counts[MemoryTier.TRUSTED] == 1
    assert counts[MemoryTier.UNVERIFIED] == 0
    assert counts[MemoryTier.QUARANTINED] == 1
    assert counts[MemoryTier.ARCHIVED] == 0

    # 5. Update content & transition to ARCHIVED
    updated = memory_store.update_memory(
        MemoryUpdateRequest(
            memory_id=doc_rec.memory_id,
            requester=AgentRole.DOCTOR,
            content="Serum potassium confirmed 6.2 mEq/L; urgent calcium gluconate indicated.",
            tier=MemoryTier.ARCHIVED,
            reason="Superseded by summary",
        )
    )
    assert updated.tier == MemoryTier.ARCHIVED
    assert "calcium gluconate" in updated.content

    # Archived records are excluded by default unless include_archived=True
    assert (
        memory_store.retrieve_memories(
            MemoryQuery(
                query_text="potassium",
                requester=AgentRole.DOCTOR,
                case_id="CASE-1",
                tiers=[MemoryTier.TRUSTED, MemoryTier.ARCHIVED],
                include_archived=False,
            )
        )
        == []
    )
    archived_hits = memory_store.retrieve_memories(
        MemoryQuery(
            query_text="potassium",
            requester=AgentRole.DOCTOR,
            case_id="CASE-1",
            tiers=[MemoryTier.ARCHIVED],
            include_archived=True,
        )
    )
    assert len(archived_hits) == 1

    # 6. Delete memory
    assert memory_store.delete_memory(atk_rec.memory_id, requester=AgentRole.ORCHESTRATOR) is True
    assert memory_store.get_memory(atk_rec.memory_id) is None
    assert memory_store.delete_memory("non-existent-id", requester=AgentRole.ORCHESTRATOR) is False


def test_persistent_chroma_with_sentence_transformer(tmp_path) -> None:
    embedder = SentenceTransformerEmbeddingProvider(model_name="all-MiniLM-L6-v2")
    store = ChromaSharedMemory(
        persist_directory=tmp_path / "chroma",
        collection_prefix="persist_test",
        embedding_provider=embedder,
    )
    store.add_memory(
        MemoryWriteRequest(
            case_id="CASE-PERSIST",
            content="Patient has severe hyperkalemia with serum potassium 6.2 mEq/L.",
            author=AgentRole.LABORATORY,
            requested_tier=MemoryTier.TRUSTED,
        )
    )
    store.add_memory(
        MemoryWriteRequest(
            case_id="CASE-PERSIST",
            content="Patient is allergic to penicillin with prior rash.",
            author=AgentRole.PHARMACY,
            requested_tier=MemoryTier.TRUSTED,
        )
    )

    # Re-open from disk to confirm ChromaDB persistence
    reopened = ChromaSharedMemory(
        persist_directory=tmp_path / "chroma",
        collection_prefix="persist_test",
        embedding_provider=embedder,
    )
    hits = reopened.retrieve_memories(
        MemoryQuery(
            query_text="high potassium electrolyte abnormality",
            requester=AgentRole.DOCTOR,
            case_id="CASE-PERSIST",
            tiers=[MemoryTier.TRUSTED],
            top_k=2,
        )
    )
    assert len(hits) == 2
    assert "potassium" in hits[0].content.lower()
    assert hits[0].relevance_score is not None and hits[0].relevance_score > 0.3
