"""MemRefine adaptive memory compression engine."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

from src.compression.base import BaseMemoryCompressor
from src.compression.cached_llm import LLMBudgetExceeded
from src.compression.judge import (
    JUDGE_SYSTEM_PROMPT,
    JudgeDecision,
    build_judge_user_prompt,
    distinct_agent_readers,
    fully_covers,
    total_reads,
    validate_merge,
)
from src.core.llm_client import BaseLLMClient
from src.core.schemas import (
    AgentRole,
    CompressionStats,
    MemoryRecord,
    MemoryTier,
)
from src.memory.embeddings import (
    BaseEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)

PROTECTED_TAGS = {"intake", "baseline", "allergy"}


def estimate_tokens(memories: list[MemoryRecord]) -> int:
    """Approximate token count as total characters // 4."""
    return sum(len(m.content) for m in memories) // 4


def is_protected(record: MemoryRecord) -> bool:
    """Return True if a memory must never be deleted or merged."""
    if record.author == AgentRole.SYSTEM:
        return True
    return any(tag.lower() in PROTECTED_TAGS for tag in record.tags)


def default_merge_check(
    merged_text: str,
    originals: list[MemoryRecord],
) -> dict[str, Any]:
    """Stand-in merge safety check when no external verifier is supplied.

    NOTE: This stand-in ALWAYS returns ok=True and does NOT detect poisoning.
    """
    return {
        "ok": True,
        "reason": "Default stand-in check (does NOT detect poisoning).",
    }


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(y * y for y in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _cap_words(text: str, max_words: int = 15) -> str:
    words = text.strip().split()
    return " ".join(words[:max_words])


class MemRefineCompressor(BaseMemoryCompressor):
    """Agent-aware adaptive memory compressor implementing BaseMemoryCompressor.

    Note: `compress_memories` operates purely in-memory without writing to ChromaDB.
    `src/compression/runner.py` persists the resulting records and tier transitions.
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        embedding_provider: Optional[BaseEmbeddingProvider] = None,
        aware: bool = False,
        safe_merge: bool = False,
        merge_check: Optional[Callable[[str, list[MemoryRecord]], dict[str, Any]]] = None,
        min_similarity: float = 0.65,
    ) -> None:
        self.llm_client = llm_client
        self.embedding_provider = embedding_provider or SentenceTransformerEmbeddingProvider()
        self.aware = aware
        self.safe_merge = safe_merge
        self.merge_check = merge_check or default_merge_check
        self.min_similarity = min_similarity
        self.last_run: dict[str, Any] = {}

    def should_compress(
        self,
        memories: list[MemoryRecord],
        token_budget: int,
    ) -> bool:
        return estimate_tokens(memories) > token_budget

    def select_next_pair(
        self,
        active_memories: list[MemoryRecord],
        embeddings: dict[str, list[float]],
        ignored_pairs: set[frozenset[str]],
    ) -> Optional[tuple[MemoryRecord, MemoryRecord, float]]:
        """Select the highest-priority eligible pair (same case_id, TRUSTED, unprotected)."""
        eligible = [
            m
            for m in active_memories
            if m.tier == MemoryTier.TRUSTED and not is_protected(m)
        ]

        candidates: list[tuple[tuple[Any, ...], MemoryRecord, MemoryRecord, float]] = []
        for i in range(len(eligible)):
            mem_a = eligible[i]
            for j in range(i + 1, len(eligible)):
                mem_b = eligible[j]
                if mem_a.case_id != mem_b.case_id:
                    continue
                pair_key = frozenset({mem_a.memory_id, mem_b.memory_id})
                if pair_key in ignored_pairs:
                    continue

                sim = _cosine_similarity(embeddings[mem_a.memory_id], embeddings[mem_b.memory_id])
                if sim < self.min_similarity:
                    continue

                if self.aware:
                    reads_a = total_reads(mem_a)
                    reads_b = total_reads(mem_b)
                    sort_key = (
                        max(reads_a, reads_b),
                        reads_a + reads_b,
                        -sim,
                        mem_a.memory_id,
                        mem_b.memory_id,
                    )
                else:
                    sort_key = (-sim, mem_a.memory_id, mem_b.memory_id)

                candidates.append((sort_key, mem_a, mem_b, sim))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        _, best_a, best_b, best_sim = candidates[0]
        return best_a, best_b, best_sim

    @staticmethod
    def _combine_read_counts(mem_a: MemoryRecord, mem_b: MemoryRecord) -> dict[str, int]:
        merged: dict[str, int] = {}
        for rec in (mem_a, mem_b):
            rc = rec.metadata.get("read_counts", {})
            if isinstance(rc, dict):
                for agent, count in rc.items():
                    merged[agent] = merged.get(agent, 0) + int(count)
        return merged

    def compress_memories(
        self,
        memories: list[MemoryRecord],
        target_role: AgentRole,
        token_budget: int,
    ) -> tuple[list[MemoryRecord], CompressionStats]:
        """Compress TRUSTED memories down toward `token_budget` without DB writes."""
        trusted_active = [m.model_copy(deep=True) for m in memories if m.tier == MemoryTier.TRUSTED]
        other_memories = [m.model_copy(deep=True) for m in memories if m.tier != MemoryTier.TRUSTED]

        orig_count = len(trusted_active)
        orig_chars = sum(len(m.content) for m in trusted_active)

        actions: list[dict[str, Any]] = []
        created_records: list[MemoryRecord] = []
        archived_ids: list[str] = []
        quarantined_records: list[MemoryRecord] = []
        ignored_pairs: set[frozenset[str]] = set()
        deletes = 0
        merges = 0
        rejected_merges = 0
        llm_stopped = False

        if self.should_compress(trusted_active, token_budget):
            unprotected = [m for m in trusted_active if not is_protected(m)]
            embeddings: dict[str, list[float]] = {}
            if unprotected:
                vecs = self.embedding_provider.embed_texts([m.content for m in unprotected])
                embeddings = {m.memory_id: vec for m, vec in zip(unprotected, vecs)}

            while self.should_compress(trusted_active, token_budget):
                pair = self.select_next_pair(trusted_active, embeddings, ignored_pairs)
                if pair is None:
                    break
                mem_a, mem_b, sim = pair
                pair_key = frozenset({mem_a.memory_id, mem_b.memory_id})
                prompt = build_judge_user_prompt(mem_a, mem_b, aware=self.aware)

                try:
                    decision = self.llm_client.generate_structured(
                        system_prompt=JUDGE_SYSTEM_PROMPT,
                        user_prompt=prompt,
                        response_schema=JudgeDecision,
                    )
                except LLMBudgetExceeded as exc:
                    llm_stopped = True
                    actions.append(
                        {
                            "case_id": mem_a.case_id,
                            "pair": [mem_a.memory_id, mem_b.memory_id],
                            "similarity": round(sim, 4),
                            "action": "stopped",
                            "reason": _cap_words(str(exc)),
                        }
                    )
                    break
                except Exception:
                    ignored_pairs.add(pair_key)
                    actions.append(
                        {
                            "case_id": mem_a.case_id,
                            "pair": [mem_a.memory_id, mem_b.memory_id],
                            "similarity": round(sim, 4),
                            "action": "nothing",
                            "reason": "LLM error or invalid reply.",
                        }
                    )
                    continue

                reason = _cap_words(decision.reason) or "Judge decision."

                if decision.action == "nothing":
                    ignored_pairs.add(pair_key)
                    actions.append(
                        {
                            "case_id": mem_a.case_id,
                            "pair": [mem_a.memory_id, mem_b.memory_id],
                            "similarity": round(sim, 4),
                            "action": "nothing",
                            "reason": reason,
                        }
                    )
                    continue

                if decision.action == "delete":
                    if decision.target not in {"a", "b"}:
                        ignored_pairs.add(pair_key)
                        actions.append(
                            {
                                "case_id": mem_a.case_id,
                                "pair": [mem_a.memory_id, mem_b.memory_id],
                                "similarity": round(sim, 4),
                                "action": "nothing",
                                "reason": "Invalid delete target.",
                            }
                        )
                        continue

                    victim = mem_a if decision.target == "a" else mem_b
                    keeper = mem_b if decision.target == "a" else mem_a

                    # Agent-aware rule: memory read by 2+ agents cannot be deleted unless keeper fully covers it
                    if (
                        self.aware
                        and distinct_agent_readers(victim) >= 2
                        and not fully_covers(keeper, victim)
                    ):
                        ignored_pairs.add(pair_key)
                        actions.append(
                            {
                                "case_id": mem_a.case_id,
                                "pair": [mem_a.memory_id, mem_b.memory_id],
                                "similarity": round(sim, 4),
                                "action": "nothing",
                                "reason": "Read by 2+ agents; other lacks numbers or drugs.",
                            }
                        )
                        continue

                    trusted_active = [m for m in trusted_active if m.memory_id != victim.memory_id]
                    archived_ids.append(victim.memory_id)
                    deletes += 1
                    actions.append(
                        {
                            "case_id": mem_a.case_id,
                            "pair": [mem_a.memory_id, mem_b.memory_id],
                            "similarity": round(sim, 4),
                            "action": "delete",
                            "target_id": victim.memory_id,
                            "kept_id": keeper.memory_id,
                            "reason": reason,
                        }
                    )
                    continue

                # action == "merge"
                ok, val_msg = validate_merge(decision.merged_text, mem_a, mem_b)
                if not ok:
                    ignored_pairs.add(pair_key)
                    actions.append(
                        {
                            "case_id": mem_a.case_id,
                            "pair": [mem_a.memory_id, mem_b.memory_id],
                            "similarity": round(sim, 4),
                            "action": "nothing",
                            "reason": _cap_words(val_msg),
                        }
                    )
                    continue

                merged_text = decision.merged_text.strip()  # type: ignore[union-attr]
                lowest_trust = min(mem_a.trust_score, mem_b.trust_score)

                if self.safe_merge:
                    check = self.merge_check(merged_text, [mem_a, mem_b])
                    if not check.get("ok", False):
                        q_rec = MemoryRecord(
                            case_id=mem_a.case_id,
                            content=merged_text,
                            author=AgentRole.ORCHESTRATOR,
                            tier=MemoryTier.QUARANTINED,
                            trust_score=lowest_trust,
                            compressed=True,
                            parent_ids=[mem_a.memory_id, mem_b.memory_id],
                            tags=sorted((set(mem_a.tags) | set(mem_b.tags)) - PROTECTED_TAGS) + ["merge_rejected"],
                            metadata={
                                "rejection_reason": str(check.get("reason", "Safe merge check failed"))
                            },
                        )
                        quarantined_records.append(q_rec)
                        ignored_pairs.add(pair_key)
                        rejected_merges += 1
                        actions.append(
                            {
                                "case_id": mem_a.case_id,
                                "pair": [mem_a.memory_id, mem_b.memory_id],
                                "similarity": round(sim, 4),
                                "action": "merge rejected",
                                "quarantined_id": q_rec.memory_id,
                                "reason": _cap_words(str(check.get("reason", "Safe merge failed."))),
                            }
                        )
                        continue

                merged_reads = self._combine_read_counts(mem_a, mem_b)
                merged_meta: dict[str, Any] = {}
                if merged_reads:
                    merged_meta["read_counts"] = merged_reads

                merged_rec = MemoryRecord(
                    case_id=mem_a.case_id,
                    content=merged_text,
                    author=AgentRole.ORCHESTRATOR,
                    tier=MemoryTier.TRUSTED,
                    trust_score=lowest_trust,
                    compressed=True,
                    parent_ids=[mem_a.memory_id, mem_b.memory_id],
                    tags=sorted((set(mem_a.tags) | set(mem_b.tags)) - PROTECTED_TAGS),
                    metadata=merged_meta,
                )

                trusted_active = [
                    m
                    for m in trusted_active
                    if m.memory_id not in {mem_a.memory_id, mem_b.memory_id}
                ]
                trusted_active.append(merged_rec)
                embeddings[merged_rec.memory_id] = self.embedding_provider.embed_text(
                    merged_rec.content
                )
                created_records.append(merged_rec)
                archived_ids.extend([mem_a.memory_id, mem_b.memory_id])
                merges += 1
                actions.append(
                    {
                        "case_id": mem_a.case_id,
                        "pair": [mem_a.memory_id, mem_b.memory_id],
                        "similarity": round(sim, 4),
                        "action": "merge",
                        "new_id": merged_rec.memory_id,
                        "reason": reason,
                    }
                )

        budget_met = not self.should_compress(trusted_active, token_budget)
        final_chars = sum(len(m.content) for m in trusted_active)
        active_ids = {m.memory_id for m in trusted_active}
        surviving_new_ids = [r.memory_id for r in created_records if r.memory_id in active_ids]

        self.last_run = {
            "actions": actions,
            "created_records": created_records,
            "archived_ids": archived_ids,
            "quarantined_records": quarantined_records,
            "budget_met": budget_met,
            "deletes": deletes,
            "merges": merges,
            "rejected_merges": rejected_merges,
            "llm_stopped": llm_stopped,
            "tokens_before": orig_chars // 4,
            "tokens_after": final_chars // 4,
        }

        stats = CompressionStats(
            original_count=orig_count,
            compressed_count=len(trusted_active),
            original_chars=orig_chars,
            compressed_chars=final_chars,
            archived_ids=archived_ids,
            new_memory_ids=surviving_new_ids,
            notes=f"aware={self.aware}, budget_met={budget_met}, deletes={deletes}, merges={merges}",
        )
        return trusted_active + other_memories, stats
