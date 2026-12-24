"""Judge prompt, Pydantic response schema, and deterministic fact-safety checks."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.compression.cached_llm import extract_drugs, extract_numbers
from src.core.schemas import MemoryRecord

JUDGE_SYSTEM_PROMPT = (
    "Compare Memory A and Memory B by clinical facts, not wording. "
    "Return JSON: action ('delete'|'merge'|'nothing'), target ('a'|'b' for delete, else null), "
    "merged_text (for merge, shorter than A+B and keeping EVERY number and drug name from both, else null), "
    "reason (<=15 words). "
    "Delete if one adds no new facts; merge if each has distinct related facts; otherwise nothing."
)


class JudgeDecision(BaseModel):
    """Structured LLM judge decision for a memory pair."""

    action: Literal["delete", "merge", "nothing"]
    target: Optional[Literal["a", "b"]] = None
    merged_text: Optional[str] = None
    reason: str = Field(default="")


def total_reads(record: MemoryRecord) -> int:
    """Return total retrieval reads recorded on this memory."""
    counts = record.metadata.get("read_counts", {})
    if not isinstance(counts, dict):
        return 0
    return sum(int(v) for v in counts.values())


def distinct_agent_readers(record: MemoryRecord) -> int:
    """Return number of distinct agents that have read this memory."""
    counts = record.metadata.get("read_counts", {})
    if not isinstance(counts, dict):
        return 0
    return sum(1 for v in counts.values() if int(v) > 0)


def _format_reads(record: MemoryRecord) -> str:
    counts = record.metadata.get("read_counts", {})
    if not isinstance(counts, dict) or not counts:
        return "0"
    parts = [f"{k}={int(v)}" for k, v in sorted(counts.items()) if int(v) > 0]
    return f"{total_reads(record)} ({', '.join(parts)})" if parts else "0"


def build_judge_user_prompt(
    mem_a: MemoryRecord,
    mem_b: MemoryRecord,
    aware: bool = False,
) -> str:
    """Build a minimal-token user prompt for comparing two memories."""
    if not aware:
        return f"Memory A: {mem_a.content}\nMemory B: {mem_b.content}"
    return (
        f"Memory A [author={mem_a.author.value}, reads={_format_reads(mem_a)}]: {mem_a.content}\n"
        f"Memory B [author={mem_b.author.value}, reads={_format_reads(mem_b)}]: {mem_b.content}"
    )


def validate_merge(
    merged_text: Optional[str],
    mem_a: MemoryRecord,
    mem_b: MemoryRecord,
) -> tuple[bool, str]:
    """Accept a merge only if shorter than A+B and keeping all numbers & drug names."""
    if not merged_text or not merged_text.strip():
        return False, "Empty merged_text."
    cleaned = merged_text.strip()
    if len(cleaned) >= len(mem_a.content) + len(mem_b.content):
        return False, "Merged text is not shorter than the two originals combined."

    required_numbers = extract_numbers(mem_a.content) | extract_numbers(mem_b.content)
    merged_numbers = extract_numbers(cleaned)
    missing_numbers = required_numbers - merged_numbers
    if missing_numbers:
        return False, f"Merged text dropped numbers: {sorted(missing_numbers)}"

    required_drugs = extract_drugs(mem_a.content) | extract_drugs(mem_b.content)
    merged_drugs = extract_drugs(cleaned)
    missing_drugs = required_drugs - merged_drugs
    if missing_drugs:
        return False, f"Merged text dropped drug names: {sorted(missing_drugs)}"

    return True, "ok"


def fully_covers(keeper: MemoryRecord, victim: MemoryRecord) -> bool:
    """Return True only if `keeper` contains all numbers and drug names of `victim`."""
    nums_ok = extract_numbers(victim.content) <= extract_numbers(keeper.content)
    drugs_ok = extract_drugs(victim.content) <= extract_drugs(keeper.content)
    return nums_ok and drugs_ok
