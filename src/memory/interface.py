"""Strict shared memory interface used by all agents and the orchestrator.

CONTRACT RULE:
Agents MUST interact with shared memory exclusively through `SharedMemoryInterface`.
Direct imports or calls to ChromaDB from `src/agents/` or `src/orchestrator/` are forbidden.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from src.core.schemas import (
    AgentRole,
    MemoryQuery,
    MemoryRecord,
    MemoryTier,
    MemoryUpdateRequest,
    MemoryWriteRequest,
)


class SharedMemoryInterface(ABC):
    """Canonical abstract interface for the multi-agent shared memory store."""

    @abstractmethod
    def add_memory(self, request: MemoryWriteRequest) -> MemoryRecord:
        """Validate, embed, and persist a new memory record."""

    @abstractmethod
    def retrieve_memories(self, query: MemoryQuery) -> list[MemoryRecord]:
        """Retrieve relevant memories matching semantic query and tier/metadata filters."""

    @abstractmethod
    def get_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        """Fetch a single memory record by its ID across all tiers."""

    @abstractmethod
    def update_memory(self, request: MemoryUpdateRequest) -> MemoryRecord:
        """Update content, tier, trust_score, or metadata of an existing memory."""

    @abstractmethod
    def delete_memory(
        self,
        memory_id: str,
        requester: AgentRole,
        reason: str = "",
    ) -> bool:
        """Delete a memory record by ID. Returns True if deleted, False if not found."""

    @abstractmethod
    def transition_tier(
        self,
        memory_id: str,
        new_tier: MemoryTier,
        requester: AgentRole,
        reason: str = "",
    ) -> MemoryRecord:
        """Move a memory record from its current tier to `new_tier`."""

    @abstractmethod
    def list_memories(
        self,
        case_id: Optional[str] = None,
        tier: Optional[MemoryTier] = None,
        author: Optional[AgentRole] = None,
    ) -> list[MemoryRecord]:
        """List memories filtered by case_id, tier, and/or author."""

    @abstractmethod
    def get_tier_counts(self, case_id: Optional[str] = None) -> dict[MemoryTier, int]:
        """Return count of memories in each tier."""
