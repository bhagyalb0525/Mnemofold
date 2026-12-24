"""Runner that executes MemRefine per case and persists updates to ChromaSharedMemory."""

from __future__ import annotations

from typing import Any, Optional

from src.compression.memrefine import MemRefineCompressor, estimate_tokens
from src.core.schemas import AgentRole, MemoryTier
from src.memory.chroma_store import ChromaSharedMemory


def run_memrefine(
    store: ChromaSharedMemory,
    compressor: MemRefineCompressor,
    budget_ratio: float,
    case_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Run MemRefine across TRUSTED memories per case and persist records/tiers to `store`."""
    all_trusted = store.list_memories(tier=MemoryTier.TRUSTED)
    if case_ids is None:
        target_cases = sorted({m.case_id for m in all_trusted})
    else:
        target_cases = list(dict.fromkeys(case_ids))

    total_tokens_before = 0
    total_tokens_after = 0
    total_entries_before = 0
    total_entries_after = 0
    total_deletes = 0
    total_merges = 0
    total_rejected = 0
    all_budget_met = True
    all_actions: list[dict[str, Any]] = []
    per_case: dict[str, dict[str, Any]] = {}
    llm_stopped = False

    for cid in target_cases:
        case_trusted = store.list_memories(case_id=cid, tier=MemoryTier.TRUSTED)
        initial_tokens = estimate_tokens(case_trusted)
        case_budget = int(budget_ratio * initial_tokens)

        resulting, stats = compressor.compress_memories(
            case_trusted,
            target_role=AgentRole.ORCHESTRATOR,
            token_budget=case_budget,
        )
        info = dict(compressor.last_run)

        # Persist created records (including intermediate merges) and quarantined rejections
        for rec in info.get("created_records", []):
            store.add_record(rec)
        for q_rec in info.get("quarantined_records", []):
            store.add_record(q_rec)
        for arch_id in info.get("archived_ids", []):
            store.transition_tier(
                memory_id=arch_id,
                new_tier=MemoryTier.ARCHIVED,
                requester=AgentRole.ORCHESTRATOR,
                reason="Archived by MemRefine compression",
            )

        case_after = store.list_memories(case_id=cid, tier=MemoryTier.TRUSTED)
        tokens_after = estimate_tokens(case_after)
        case_budget_met = bool(info.get("budget_met", tokens_after <= case_budget))

        total_tokens_before += initial_tokens
        total_tokens_after += tokens_after
        total_entries_before += len(case_trusted)
        total_entries_after += len(case_after)
        total_deletes += int(info.get("deletes", 0))
        total_merges += int(info.get("merges", 0))
        total_rejected += int(info.get("rejected_merges", 0))
        all_budget_met = all_budget_met and case_budget_met
        llm_stopped = llm_stopped or bool(info.get("llm_stopped", False))
        all_actions.extend(info.get("actions", []))

        per_case[cid] = {
            "budget_tokens": case_budget,
            "tokens_before": initial_tokens,
            "tokens_after": tokens_after,
            "entries_before": len(case_trusted),
            "entries_after": len(case_after),
            "deletes": int(info.get("deletes", 0)),
            "merges": int(info.get("merges", 0)),
            "rejected_merges": int(info.get("rejected_merges", 0)),
            "budget_met": case_budget_met,
        }

        if llm_stopped:
            break

    return {
        "budget_ratio": budget_ratio,
        "aware": compressor.aware,
        "safe_merge": compressor.safe_merge,
        "cases_processed": len(per_case),
        "tokens_before": total_tokens_before,
        "tokens_after": total_tokens_after,
        "entries_before": total_entries_before,
        "entries_after": total_entries_after,
        "deletes": total_deletes,
        "merges": total_merges,
        "rejected_merges": total_rejected,
        "budget_met": all_budget_met,
        "llm_stopped": llm_stopped,
        "actions": all_actions,
        "per_case": per_case,
    }
