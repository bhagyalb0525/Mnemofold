"""Dataset and benchmark evaluation contracts for Phase 2.

STATUS: PLACEHOLDER INTERFACE ONLY.
No dataset is generated in Phase 1. Team members will plug in clinical datasets
and attack benchmarks in Phase 2 using these interfaces.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.core.schemas import PatientCaseInput


class BaseDatasetLoader(ABC):
    """Abstract contract for loading multi-agent evaluation cases."""

    @abstractmethod
    def load_cases(self, limit: int | None = None) -> list[PatientCaseInput]:
        """Load patient cases from a dataset source."""


class BaseEvaluator(ABC):
    """Abstract contract for computing clinical, security, and compression metrics."""

    @abstractmethod
    def evaluate_run(self, run_output: dict[str, Any]) -> dict[str, float]:
        """Compute quantitative evaluation metrics for a completed orchestration run."""
