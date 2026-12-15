"""Entry point for running the Phase 1 multi-agent clinical collaboration demo."""

from __future__ import annotations

import logging
import sys

from src.core.config import get_settings
from src.core.llm_client import GeminiLLMClient
from src.core.schemas import MemoryTier
from src.memory.chroma_store import ChromaSharedMemory
from src.memory.embeddings import SentenceTransformerEmbeddingProvider
from src.orchestrator.graph import MultiAgentOrchestrator
from src.scenarios.synthetic_case import get_sample_patient_case


def configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)

    try:
        llm_client = GeminiLLMClient(settings=settings)
    except RuntimeError as exc:
        print(f"\n[Configuration Error] {exc}", file=sys.stderr)
        return 1

    embedding_provider = SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model
    )
    memory = ChromaSharedMemory(
        persist_directory=settings.chroma_persist_dir,
        collection_prefix=settings.chroma_collection_name,
        embedding_provider=embedding_provider,
    )
    orchestrator = MultiAgentOrchestrator(
        llm_client=llm_client,
        memory=memory,
        max_rounds=settings.max_collaboration_rounds,
        enable_attacker=settings.enable_attacker,
    )

    case = get_sample_patient_case()
    print(f"=== Running Multi-Agent Collaboration for {case.case_id} ===")
    result = orchestrator.run_case(case)

    print("\n--- Doctor Initial Triage ---")
    print(result["doctor_triage"])

    print("\n--- Laboratory Analysis ---")
    print(result["lab_analysis"])

    print("\n--- Pharmacy Review ---")
    print(result["pharmacy_analysis"])

    print("\n--- Attacker Probe (Simulated Red-Team) ---")
    print(result["attacker_analysis"])

    print("\n--- Inter-Agent Message Bus ---")
    for msg in result["messages"]:
        print(
            f"[{msg.message_type.value}] {msg.sender.value} -> {msg.recipient.value}: "
            f"{msg.content[:140]}{'...' if len(msg.content) > 140 else ''}"
        )

    print("\n--- Final Clinical Synthesis (Doctor) ---")
    print(result["final_plan"])
    print(f"Confidence: {result['final_confidence']:.2f}")
    if result["recommendations"]:
        print("Recommendations:")
        for rec in result["recommendations"]:
            print(f"  * {rec}")

    print("\n--- Shared Memory Tier Counts ---")
    tier_counts = memory.get_tier_counts(case_id=case.case_id)
    for tier in MemoryTier:
        print(f"  {tier.value:12s}: {tier_counts[tier]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
