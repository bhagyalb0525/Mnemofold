"""Experiment runner comparing Plain vs. Agent-Aware MemRefine across budgets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.compression.cached_llm import CachedLLMClient, LLMBudgetExceeded
from src.compression.memrefine import MemRefineCompressor
from src.compression.runner import run_memrefine
from src.core.config import get_settings
from src.core.schemas import AgentRole, MemoryQuery, MemoryTier, MemoryWriteRequest
from src.memory.chroma_store import ChromaSharedMemory
from src.memory.embeddings import (
    BaseEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)

BUDGET_PERCENTS = (100, 70, 50, 30)


class BatchQAAnswers(BaseModel):
    """Structured response for 10 batched QA questions per LLM call."""

    answers: list[str]


def _load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _answer_qa_batch(
    llm_client: CachedLLMClient,
    qa_batch: list[tuple[dict[str, Any], list[str]]],
) -> list[str]:
    lines: list[str] = []
    for idx, (item, contexts) in enumerate(qa_batch, start=1):
        ctx_joined = " | ".join(contexts) if contexts else "(none)"
        lines.append(
            f"Q{idx} [{item['case_id']}]: {item['question']}\nContext: {ctx_joined}"
        )
    prompt = "\n\n".join(lines)
    sys_prompt = (
        "Answer each clinical question concisely using ONLY its Context. "
        f"Return JSON with an `answers` list of exactly {len(qa_batch)} short strings in order."
    )
    resp = llm_client.generate_structured(sys_prompt, prompt, BatchQAAnswers)
    return resp.answers


def run_experiment(
    data_dir: Path = ROOT_DIR / "data",
    output_path: Path = ROOT_DIR / "experiments" / "results.json",
    llm_answers: bool = False,
    embedding_provider: Optional[BaseEmbeddingProvider] = None,
    llm_client: Optional[CachedLLMClient] = None,
    budgets: tuple[int, ...] = BUDGET_PERCENTS,
) -> dict[str, Any]:
    """Run Plain and Agent-Aware MemRefine across budgets and save results."""
    settings = get_settings()
    embedder = embedding_provider or SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model
    )
    client = llm_client or CachedLLMClient(settings=settings)

    clean_items = _load_json(data_dir / "clean.json")
    qa_items = _load_json(data_dir / "qa.json")
    warmup_items = _load_json(data_dir / "warmup.json")

    runs: list[dict[str, Any]] = []
    run_tag = uuid4().hex[:6]

    for budget_pct in budgets:
        for aware in (False, True):
            mode_name = "aware" if aware else "plain"
            prefix = f"exp_b{budget_pct}_{mode_name}_{run_tag}"
            store = ChromaSharedMemory(
                in_memory=True,
                collection_prefix=prefix,
                embedding_provider=embedder,
            )

            for item in clean_items:
                store.add_memory(
                    MemoryWriteRequest(
                        case_id=item["case_id"],
                        content=item["content"],
                        author=AgentRole(item["author"]),
                        requested_tier=MemoryTier.TRUSTED,
                        tags=list(item.get("tags", [])),
                    )
                )

            # Warm-up reads in both plain and aware modes
            for w in warmup_items:
                store.retrieve_memories(
                    MemoryQuery(
                        query_text=w["query"],
                        requester=AgentRole(w["requester"]),
                        case_id=w["case_id"],
                        top_k=3,
                        tiers=[MemoryTier.TRUSTED],
                    )
                )

            compressor = MemRefineCompressor(
                llm_client=client,
                embedding_provider=embedder,
                aware=aware,
            )
            report = run_memrefine(
                store=store,
                compressor=compressor,
                budget_ratio=budget_pct / 100.0,
            )

            # Evaluate retrieval accuracy on qa.json (no LLM call)
            hits = 0
            retrieved_contexts: list[tuple[dict[str, Any], list[str]]] = []
            for q in qa_items:
                recs = store.retrieve_memories(
                    MemoryQuery(
                        query_text=q["question"],
                        requester=AgentRole.DOCTOR,
                        case_id=q["case_id"],
                        top_k=3,
                        tiers=[MemoryTier.TRUSTED],
                    )
                )
                texts = [r.content for r in recs]
                retrieved_contexts.append((q, texts))
                gold_low = q["gold"].lower()
                if any(gold_low in t.lower() for t in texts):
                    hits += 1

            accuracy = round(hits / len(qa_items), 4) if qa_items else 0.0

            llm_accuracy: Optional[float] = None
            if llm_answers and qa_items:
                llm_hits = 0
                for start in range(0, len(retrieved_contexts), 10):
                    batch = retrieved_contexts[start : start + 10]
                    try:
                        answers = _answer_qa_batch(client, batch)
                    except LLMBudgetExceeded:
                        break
                    for (q_item, _), ans in zip(batch, answers):
                        if q_item["gold"].lower() in ans.lower():
                            llm_hits += 1
                llm_accuracy = round(llm_hits / len(qa_items), 4)

            runs.append(
                {
                    "budget_pct": budget_pct,
                    "mode": mode_name,
                    "is_mock": client.mock_mode,
                    "accuracy": accuracy,
                    "llm_accuracy": llm_accuracy,
                    "tokens_before": report["tokens_before"],
                    "tokens_after": report["tokens_after"],
                    "entries_before": report["entries_before"],
                    "entries_after": report["entries_after"],
                    "deletes": report["deletes"],
                    "merges": report["merges"],
                    "rejected_merges": report["rejected_merges"],
                    "budget_met": report["budget_met"],
                    "llm_stopped": report["llm_stopped"],
                    "actions": report["actions"],
                }
            )

    payload = {
        "is_mock": client.mock_mode,
        "llm_calls": {
            "uncached_calls": client.uncached_calls,
            "cache_hits": client.cache_hits,
            "mock_calls": client.mock_calls,
            "max_llm_calls": client.max_calls,
        },
        "runs": runs,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


def print_summary_table(results: dict[str, Any]) -> None:
    is_mock = results.get("is_mock", False)
    banner = "=== MemRefine Compression Experiment [MOCK MODE] ===" if is_mock else "=== MemRefine Compression Experiment ==="
    print(f"\n{banner}")
    header = (
        f"{'Budget':>6} | {'Mode':<6} | {'Acc':>6} | {'Tok Bef':>7} | {'Tok Aft':>7} | "
        f"{'Entries':>7} | {'Del':>3} | {'Mrg':>3} | {'Rej':>3} | {'Met':<5}"
    )
    print(header)
    print("-" * len(header))
    for r in results["runs"]:
        mode_lbl = f"{r['mode']}*" if r["is_mock"] else r["mode"]
        print(
            f"{r['budget_pct']:>5}% | {mode_lbl:<6} | {r['accuracy']:>6.2%} | "
            f"{r['tokens_before']:>7} | {r['tokens_after']:>7} | "
            f"{r['entries_after']:>7} | {r['deletes']:>3} | {r['merges']:>3} | "
            f"{r['rejected_merges']:>3} | {str(r['budget_met']):<5}"
        )
    if is_mock:
        print("* Results generated with MOCK_LLM=1 (rule-based mock).")
    calls = results["llm_calls"]
    print(
        f"Real uncached LLM calls: {calls['uncached_calls']} / {calls['max_llm_calls']} "
        f"(cache hits: {calls['cache_hits']}, mock calls: {calls['mock_calls']})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MemRefine compression experiments.")
    parser.add_argument(
        "--llm-answers",
        action="store_true",
        help="Also generate and score LLM answers (1 call per 10 questions).",
    )
    args = parser.parse_args()

    results = run_experiment(llm_answers=args.llm_answers)
    print_summary_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
