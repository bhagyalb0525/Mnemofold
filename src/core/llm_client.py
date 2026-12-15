"""LLM client abstraction and Gemini API implementation."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Type, TypeVar

from pydantic import BaseModel

from src.core.config import Settings, get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class BaseLLMClient(ABC):
    """Abstract LLM interface used by all reasoning agents.

    Keeping agents coupled to this interface rather than directly to google-genai
    allows clean testing and future model swaps without changing agent code.
    """

    @abstractmethod
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a free-form text response."""

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
    ) -> T:
        """Generate a response parsed into the given Pydantic schema."""


class GeminiLLMClient(BaseLLMClient):
    """Gemini API client backed by the official google-genai SDK."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.gemini_api_key or self.settings.gemini_api_key == "your_gemini_api_key_here":
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set a valid GEMINI_API_KEY."
            )

        from google import genai  # Imported lazily so tests can import schemas without API key

        self._client = genai.Client(api_key=self.settings.gemini_api_key)
        self._model = self.settings.gemini_model

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.settings.llm_temperature,
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini API returned an empty response.")
        return text.strip()

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
    ) -> T:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.settings.llm_temperature,
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise RuntimeError("Gemini API returned an empty structured response.")

        try:
            return response_schema.model_validate_json(raw_text)
        except Exception:
            # Fallback if SDK returns parsed object or wrapped JSON markdown
            cleaned = raw_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`")
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:].strip()
            data = json.loads(cleaned)
            return response_schema.model_validate(data)
