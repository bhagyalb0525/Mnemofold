"""MemRefine Adaptive Memory Compression contract and placeholder.

STATUS: PLACEHOLDER INTERFACE ONLY.
Member 2 will implement Agent-Aware Adaptive Memory Compression (MemRefine)
by subclassing `BaseMemoryCompressor` without breaking this contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.core.schemas import AgentRole, CompressionStats, MemoryRecord


class BaseMemoryCompressor(ABC):
    """Abstract contract for agent-aware adaptive memory compression."""

    @abstractmethod
    def should_compress(
        self,
        memories: list[MemoryRecord],
        token_budget: int,
    ) -> bool:
        """Determine whether the retrieved/stored memory set exceeds the budget."""

    @abstractmethod
    def compress_memories(
        self,
        memories: list[MemoryRecord],
        target_role: AgentRole,
        token_budget: int,
    ) -> tuple[list[MemoryRecord], CompressionStats]:
        """Compress memories tailored to `target_role` within `token_budget`."""


class PlaceholderMemoryCompressor(BaseMemoryCompressor):
    """[PLACEHOLDER] No-op compressor until MemRefine is implemented by Member 2."""

    def should_compress(
        self,
        memories: list[MemoryRecord],
        token_budget: int,
    ) -> bool:
        return False

    def compress_memories(
        self,
        memories: list[MemoryRecord],
        target_role: AgentRole,
        token_budget: int,
    ) -> tuple[list[MemoryRecord], CompressionStats]:
        total_chars = sum(len(m.content) for m in memories)
        stats = CompressionStats(
            original_count=len(memories),
            compressed_count=len(memories),
            original_chars=total_chars,
            compressed_chars=total_chars,
            notes="Placeholder pass-through (MemRefine not yet implemented).",
        )
        return memories, stats
