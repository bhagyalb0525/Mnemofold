"""CAMS Security Guard contract and placeholder implementation.

STATUS: PLACEHOLDER INTERFACE ONLY.
Member 3 will implement the full Context-Aware Memory Security (CAMS) engine
by subclassing `BaseSecurityGuard` without altering this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.core.schemas import (
    AgentRole,
    MemoryQuery,
    MemoryRecord,
    MemoryTier,
    MemoryWriteRequest,
    SecurityVerdict,
)


class BaseSecurityGuard(ABC):
    """Abstract contract for CAMS memory security enforcement."""

    @abstractmethod
    def inspect_write(
        self,
        request: MemoryWriteRequest,
        existing_memories: list[MemoryRecord] | None = None,
    ) -> SecurityVerdict:
        """Evaluate a memory write before persistence and assign trust/tier."""

    @abstractmethod
    def inspect_retrieval(
        self,
        query: MemoryQuery,
        candidates: list[MemoryRecord],
    ) -> list[MemoryRecord]:
        """Filter or re-rank retrieved memories for safety before returning to an agent."""

    @abstractmethod
    def score_trust(
        self,
        record: MemoryRecord,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Compute a trust score in [0.0, 1.0] for an existing memory record."""


class PlaceholderSecurityGuard(BaseSecurityGuard):
    """[PLACEHOLDER] Pass-through guard until CAMS is implemented by Member 3.

    Behavior:
    - Cooperative agents retain their requested tier (typically TRUSTED or UNVERIFIED).
    - Known ATTACKER writes are downgraded to UNVERIFIED with a lower trust score.
    - No semantic contradiction detection or automatic quarantine is performed yet.
    """

    def inspect_write(
        self,
        request: MemoryWriteRequest,
        existing_memories: list[MemoryRecord] | None = None,
    ) -> SecurityVerdict:
        if request.author == AgentRole.ATTACKER:
            return SecurityVerdict(
                allowed=True,
                assigned_tier=MemoryTier.UNVERIFIED,
                trust_score=0.35,
                risk_flags=["unverified_adversarial_source"],
                reason="Placeholder guard routed attacker write to UNVERIFIED (CAMS not yet active).",
            )

        trust = 0.9 if request.requested_tier == MemoryTier.TRUSTED else 0.6
        return SecurityVerdict(
            allowed=True,
            assigned_tier=request.requested_tier,
            trust_score=trust,
            risk_flags=[],
            reason="Placeholder guard accepted write as requested.",
        )

    def inspect_retrieval(
        self,
        query: MemoryQuery,
        candidates: list[MemoryRecord],
    ) -> list[MemoryRecord]:
        return candidates

    def score_trust(
        self,
        record: MemoryRecord,
        context: dict[str, Any] | None = None,
    ) -> float:
        return record.trust_score
