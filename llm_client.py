"""Універсальний OpenAI-сумісний LLM-клієнт (Ollama, Gemini, OpenAI, OpenRouter)."""

from __future__ import annotations

import logging
from typing import Any

from openai import OpenAI

from config import LLMSettings, get_llm_settings

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Виникає, коли LLM-провайдер вимкнений, не налаштований або недоступний."""


class LLMClient:
    """Обгортка над OpenAI-сумісним Chat Completions API для мультиагентної системи."""

    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or get_llm_settings()
        self._client: OpenAI | None = None

        if self.settings.enabled:
            self._client = OpenAI(
                api_key=self.settings.api_key,
                base_url=self.settings.base_url,
                timeout=self.settings.timeout_sec,
                max_retries=1,
            )

    @property
    def enabled(self) -> bool:
        return self._client is not None and self.settings.enabled

    def chat(
        self,
        *,
        model: str,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.2,
        max_tokens: int = 320,
        json_mode: bool = False,
    ) -> str:
        """Виконує запит до LLM і повертає текстову відповідь."""
        if not self.enabled or self._client is None:
            raise LLMUnavailableError(
                f"LLM вимкнений або не заданий API-ключ для провайдера '{self.settings.provider}'."
            )

        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            completion: Any = self._client.chat.completions.create(**kwargs)
            content = (completion.choices[0].message.content or "").strip()
            if not content:
                raise LLMUnavailableError(f"Модель '{model}' повернула порожню відповідь.")
            return content
        except LLMUnavailableError:
            raise
        except Exception as exc:
            logger.warning(
                "Помилка виклику LLM (%s / %s): %s",
                self.settings.provider,
                model,
                exc,
            )
            raise LLMUnavailableError(str(exc)) from exc
