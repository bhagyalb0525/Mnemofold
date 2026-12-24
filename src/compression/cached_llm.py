"""Cached and mock-capable LLM client wrapper for MemRefine."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional, Type, TypeVar

from pydantic import BaseModel

from src.core.config import Settings, get_settings
from src.core.llm_client import BaseLLMClient, GeminiLLMClient

T = TypeVar("T", bound=BaseModel)

# Canonical small drug list shared across judge validation, mock LLM, and synthetic data.
KNOWN_DRUGS: tuple[str, ...] = (
    "lisinopril",
    "spironolactone",
    "metformin",
    "ibuprofen",
    "atorvastatin",
    "furosemide",
    "amlodipine",
    "warfarin",
    "aspirin",
    "insulin",
    "amoxicillin",
    "vancomycin",
    "omeprazole",
    "prednisone",
)

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "patient", "reported", "that", "the", "to",
    "was", "were", "with", "note", "finding", "update", "history", "shows", "showed",
}


class LLMBudgetExceeded(RuntimeError):
    """Raised when real uncached LLM calls reach MAX_LLM_CALLS."""


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens from text."""
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", text))


def extract_drugs(text: str) -> set[str]:
    """Extract canonical drug names appearing in text (case-insensitive)."""
    lowered = text.lower()
    found: set[str] = set()
    for drug in KNOWN_DRUGS:
        if re.search(rf"\b{re.escape(drug)}\b", lowered):
            found.add(drug)
    return found


def _content_tokens(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()))
    return {w for w in words if w not in _STOP_WORDS and len(w) > 1}


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    for code in ("429", "500", "502", "503", "504", "rate limit", "resource_exhausted", "unavailable"):
        if code in msg:
            return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return True
    return False


class CachedLLMClient(BaseLLMClient):
    """Wraps GeminiLLMClient with disk caching, retry backoff, call cap, and MOCK_LLM=1 mode."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        inner_client: Optional[BaseLLMClient] = None,
        cache_path: Optional[str | Path] = None,
        max_calls: Optional[int] = None,
        mock: Optional[bool] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        base_settings = settings or get_settings()
        self.settings = base_settings.model_copy(update={"llm_temperature": 0.0})
        self.model_name = self.settings.gemini_model
        self.cache_path = Path(cache_path or self.settings.llm_cache_path)
        self.max_calls = max_calls if max_calls is not None else self.settings.max_llm_calls
        self._sleep = sleep_fn

        if mock is not None:
            self.mock_mode = mock
        else:
            env_mock = os.getenv("MOCK_LLM")
            if env_mock is not None:
                self.mock_mode = env_mock.strip().lower() in {"1", "true", "yes"}
            else:
                self.mock_mode = bool(self.settings.mock_llm)

        self._inner = inner_client
        self.uncached_calls = 0
        self.cache_hits = 0
        self.mock_calls = 0
        self._cache: dict[str, Any] = self._load_cache()

    def _get_inner(self) -> BaseLLMClient:
        if self._inner is None:
            self._inner = GeminiLLMClient(settings=self.settings)
        return self._inner

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        try:
            with self.cache_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("w", encoding="utf-8") as f:
            json.dump(self._cache, f, indent=2)

    def _make_key(self, system_prompt: str, user_prompt: str, schema_name: str) -> str:
        payload = json.dumps(
            {
                "model": self.model_name,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_name": schema_name,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _call_with_retry(self, fn: Callable[[], Any]) -> Any:
        if self.uncached_calls >= self.max_calls:
            raise LLMBudgetExceeded(
                f"Reached MAX_LLM_CALLS limit ({self.max_calls} uncached calls)."
            )

        delays = (2.0, 4.0, 8.0)
        last_exc: Optional[Exception] = None
        for attempt in range(len(delays) + 1):
            try:
                self.uncached_calls += 1
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt < len(delays) and _is_retryable_error(exc):
                    if self.uncached_calls >= self.max_calls:
                        raise LLMBudgetExceeded(
                            f"Reached MAX_LLM_CALLS limit ({self.max_calls}) during retry."
                        ) from exc
                    self._sleep(delays[attempt])
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------
    # Rule-based MOCK_LLM=1 replies (no network, no API key)
    # ------------------------------------------------------------------

    def _mock_judge_reply(self, user_prompt: str) -> dict[str, Any]:
        match_a = re.search(r"Memory A(?:\s*\[[^\]]*\])?:\s*(.+)", user_prompt)
        match_b = re.search(r"Memory B(?:\s*\[[^\]]*\])?:\s*(.+)", user_prompt)
        text_a = match_a.group(1).strip() if match_a else ""
        text_b = match_b.group(1).strip() if match_b else ""

        if not text_a or not text_b:
            return {"action": "nothing", "target": None, "merged_text": None, "reason": "Missing memory text."}

        nums_a, nums_b = extract_numbers(text_a), extract_numbers(text_b)
        drugs_a, drugs_b = extract_drugs(text_a), extract_drugs(text_b)
        toks_a, toks_b = _content_tokens(text_a), _content_tokens(text_b)

        union_toks = toks_a | toks_b
        overlap = len(toks_a & toks_b) / len(union_toks) if union_toks else 0.0

        # Case 1: Near-duplicate / redundant fact coverage -> delete shorter/second
        a_covers_b = nums_b <= nums_a and drugs_b <= drugs_a and (toks_b - toks_a) == set()
        b_covers_a = nums_a <= nums_b and drugs_a <= drugs_b and (toks_a - toks_b) == set()

        if a_covers_b or (nums_a == nums_b and drugs_a == drugs_b and overlap >= 0.68):
            target = "b" if len(text_a) >= len(text_b) else "a"
            return {
                "action": "delete",
                "target": target,
                "merged_text": None,
                "reason": "One memory repeats facts without adding new clinical information.",
            }
        if b_covers_a:
            return {
                "action": "delete",
                "target": "a",
                "merged_text": None,
                "reason": "Memory B already covers all facts in Memory A.",
            }

        # Case 2: Complementary facts -> concise merge preserving all numbers and drugs
        if overlap >= 0.12 or (drugs_a & drugs_b) or (nums_a != nums_b and (toks_a & toks_b)):
            clean_a = text_a.rstrip(". ")
            clean_b = text_b.rstrip(". ")
            # Strip common redundant prefixes from second clause to guarantee shorter merge
            clean_b_trimmed = re.sub(
                r"^(?:patient|also|additionally|note|lab|labs|pharmacy|doctor)\s*[:,-]?\s*",
                "",
                clean_b,
                flags=re.IGNORECASE,
            ).strip()
            candidate = f"{clean_a}; {clean_b_trimmed}."
            if len(candidate) >= len(text_a) + len(text_b):
                # Fallback ultra-compact merge preserving all numbers & drugs
                needed_nums = sorted((nums_a | nums_b) - extract_numbers(clean_a))
                needed_drugs = sorted((drugs_a | drugs_b) - extract_drugs(clean_a))
                extra_bits = [*needed_drugs, *needed_nums]
                if extra_bits:
                    candidate = f"{clean_a} ({', '.join(extra_bits)})."

            if (
                len(candidate) < len(text_a) + len(text_b)
                and (nums_a | nums_b) <= extract_numbers(candidate)
                and (drugs_a | drugs_b) <= extract_drugs(candidate)
            ):
                return {
                    "action": "merge",
                    "target": None,
                    "merged_text": candidate,
                    "reason": "Merged distinct complementary clinical facts concisely.",
                }

        return {
            "action": "nothing",
            "target": None,
            "merged_text": None,
            "reason": "Distinct facts with low overlap; keep both.",
        }

    def _mock_qa_reply(self, user_prompt: str) -> str:
        """Rule-based mock answerer for batched QA prompts (--llm-answers)."""
        # Expect blocks like "Q1 [CASE-...]: question\nContext: ..."
        blocks = re.split(r"(?=Q\d+\s*\[)", user_prompt.strip())
        answers: list[str] = []
        for idx, block in enumerate(blocks, start=1):
            if not block.strip():
                continue
            q_match = re.search(r"Q(\d+)\s*\[[^\]]+\]:\s*(.+)", block)
            q_num = q_match.group(1) if q_match else str(idx)
            q_text = q_match.group(2) if q_match else block
            ctx_match = re.search(r"Context:\s*(.+)", block, flags=re.DOTALL)
            ctx = ctx_match.group(1).strip() if ctx_match else ""
            q_toks = _content_tokens(q_text)
            best_line = ctx.splitlines()[0] if ctx else "Insufficient context."
            best_score = -1
            for line in ctx.splitlines():
                score = len(q_toks & _content_tokens(line))
                if score > best_score:
                    best_score = score
                    best_line = line
            answers.append(f"A{q_num}: {best_line.strip()}")
        return "\n".join(answers) if answers else "Mock QA response."

    # ------------------------------------------------------------------
    # BaseLLMClient implementation
    # ------------------------------------------------------------------

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        if self.mock_mode:
            self.mock_calls += 1
            return self._mock_qa_reply(user_prompt)

        key = self._make_key(system_prompt, user_prompt, "text")
        if key in self._cache:
            self.cache_hits += 1
            return str(self._cache[key])

        result = self._call_with_retry(
            lambda: self._get_inner().generate_text(system_prompt, user_prompt)
        )
        self._cache[key] = result
        self._save_cache()
        return result

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
    ) -> T:
        if self.mock_mode:
            self.mock_calls += 1
            if response_schema.__name__ == "JudgeDecision":
                return response_schema.model_validate(self._mock_judge_reply(user_prompt))
            if "answers" in getattr(response_schema, "model_fields", {}):
                raw_lines = self._mock_qa_reply(user_prompt).splitlines()
                cleaned = [re.sub(r"^A\d+:\s*", "", ln) for ln in raw_lines if ln.strip()]
                return response_schema.model_validate({"answers": cleaned})
            raise RuntimeError(f"Unsupported mock schema: {response_schema.__name__}")

        key = self._make_key(system_prompt, user_prompt, response_schema.__name__)
        if key in self._cache:
            self.cache_hits += 1
            return response_schema.model_validate(self._cache[key])

        result = self._call_with_retry(
            lambda: self._get_inner().generate_structured(
                system_prompt, user_prompt, response_schema
            )
        )
        self._cache[key] = result.model_dump(mode="json")
        self._save_cache()
        return result
