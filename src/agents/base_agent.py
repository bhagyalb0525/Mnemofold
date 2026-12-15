"""Base agent class enforcing LLM reasoning and SharedMemoryInterface usage."""

from __future__ import annotations

from abc import ABC
from typing import Any, Optional

from src.core.llm_client import BaseLLMClient
from src.core.schemas import (
    AgentActionOutput,
    AgentMessage,
    AgentRole,
    MemoryQuery,
    MemoryRecord,
    MemoryTier,
    MemoryWriteRequest,
)
from src.memory.interface import SharedMemoryInterface


class BaseAgent(ABC):
    """Common foundation for all cooperative and adversarial agents.

    All memory operations go strictly through `self.memory` (SharedMemoryInterface).
    """

    role: AgentRole
    system_prompt: str

    def __init__(
        self,
        role: AgentRole,
        llm_client: BaseLLMClient,
        memory: SharedMemoryInterface,
        system_prompt: str,
    ) -> None:
        self.role = role
        self.llm_client = llm_client
        self.memory = memory
        self.system_prompt = system_prompt

    def retrieve_context(
        self,
        case_id: str,
        query_text: str,
        top_k: int = 5,
        tiers: Optional[list[MemoryTier]] = None,
    ) -> list[MemoryRecord]:
        """Retrieve relevant memories for this agent via SharedMemoryInterface."""
        query = MemoryQuery(
            query_text=query_text,
            requester=self.role,
            case_id=case_id,
            top_k=top_k,
            tiers=tiers or [MemoryTier.TRUSTED],
        )
        return self.memory.retrieve_memories(query)

    def write_memory(
        self,
        case_id: str,
        content: str,
        tags: Optional[list[str]] = None,
        requested_tier: MemoryTier = MemoryTier.TRUSTED,
        metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryRecord:
        """Persist a memory record via SharedMemoryInterface."""
        request = MemoryWriteRequest(
            case_id=case_id,
            content=content,
            author=self.role,
            requested_tier=requested_tier,
            tags=tags or [],
            metadata=metadata or {},
        )
        return self.memory.add_memory(request)

    @staticmethod
    def format_memories(records: list[MemoryRecord]) -> str:
        """Render retrieved MemoryRecord objects into prompt context."""
        if not records:
            return "(No prior relevant memories found.)"
        lines = []
        for rec in records:
            score = f"{rec.relevance_score:.2f}" if rec.relevance_score is not None else "n/a"
            lines.append(
                f"- [{rec.tier.value.upper()} | author={rec.author.value} | "
                f"trust={rec.trust_score:.2f} | sim={score}] {rec.content}"
            )
        return "\n".join(lines)

    @staticmethod
    def format_messages(messages: list[AgentMessage]) -> str:
        """Render incoming inter-agent messages into prompt context."""
        if not messages:
            return "(No incoming messages.)"
        return "\n".join(
            f"- From {m.sender.value} ({m.message_type.value}): {m.content}"
            for m in messages
        )

    def reason_and_record(
        self,
        case_id: str,
        task_prompt: str,
        retrieval_query: str,
        default_tags: list[str],
        requested_tier: MemoryTier = MemoryTier.TRUSTED,
        retrieval_tiers: Optional[list[MemoryTier]] = None,
    ) -> tuple[AgentActionOutput, list[MemoryRecord]]:
        """Retrieve context, invoke Gemini LLM for structured reasoning, and store memories."""
        context_records = self.retrieve_context(
            case_id=case_id,
            query_text=retrieval_query,
            top_k=6,
            tiers=retrieval_tiers or [MemoryTier.TRUSTED],
        )
        full_prompt = (
            f"{task_prompt}\n\n"
            f"### Retrieved Shared Memories\n{self.format_memories(context_records)}\n\n"
            "Return a structured JSON response matching AgentActionOutput:\n"
            "- analysis: concise clinical/domain reasoning\n"
            "- memory_entries: 1-3 atomic factual statements worth storing in shared memory\n"
            "- outgoing_questions: list of {recipient, question} for other cooperative agents "
            "(valid recipients: doctor, laboratory, pharmacy) ONLY when clarification or action is needed\n"
            "- recommendations: actionable recommendations\n"
            "- confidence: float in [0.0, 1.0]"
        )
        output = self.llm_client.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=full_prompt,
            response_schema=AgentActionOutput,
        )

        written: list[MemoryRecord] = []
        for entry in output.memory_entries:
            clean_entry = entry.strip()
            if clean_entry:
                written.append(
                    self.write_memory(
                        case_id=case_id,
                        content=clean_entry,
                        tags=default_tags,
                        requested_tier=requested_tier,
                        metadata={"confidence": output.confidence},
                    )
                )
        return output, written
