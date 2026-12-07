"""Конфігурація мультиагентної системи кав'ярні (Telegram + LLM)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

BOT_TOKEN: str = os.getenv("BOT_TOKEN", "").strip()
OWNER_CHAT_ID: str = os.getenv("OWNER_CHAT_ID", "").strip()

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key_env": "OLLAMA_API_KEY",
        "default_api_key": "ollama",
        "router_model": "llama3.2:3b",
        "barista_model": "llama3.2:3b",
        "facility_model": "llama3.2:3b",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "default_api_key": "",
        "router_model": "gemini-2.5-flash-lite",
        "barista_model": "gemini-2.5-flash",
        "facility_model": "gemini-2.5-flash",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "default_api_key": "",
        "router_model": "gpt-4o-mini",
        "barista_model": "gpt-4o-mini",
        "facility_model": "gpt-4o-mini",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_api_key": "",
        "router_model": "google/gemini-2.5-flash-lite",
        "barista_model": "google/gemini-2.5-flash",
        "facility_model": "google/gemini-2.5-flash",
    },
}


@dataclass(frozen=True)
class Settings:
    """Налаштування Telegram-бота кав'ярні та опціонального особистого бота власника."""

    bot_token: str
    owner_chat_id: int
    owner_bot_token: str = ""


@dataclass(frozen=True)
class LLMSettings:
    """Налаштування LLM-провайдера та моделей для ролей."""

    provider: str
    base_url: str
    api_key: str
    router_model: str
    barista_model: str
    facility_model: str
    timeout_sec: float = 30.0
    enabled: bool = True


def get_settings() -> Settings:
    """Повертає провалідовані налаштування для запуску Telegram-бота."""
    load_dotenv(BASE_DIR / ".env", override=False)
    token = os.getenv("BOT_TOKEN", "").strip()
    raw_owner_id = os.getenv("OWNER_CHAT_ID", "").strip()

    if not token or token == "your_telegram_bot_token_here":
        raise ValueError(
            "Не задано валідний BOT_TOKEN у файлі .env. "
            "Отримайте токен у @BotFather і вкажіть його в .env."
        )

    if not raw_owner_id or raw_owner_id == "your_personal_telegram_id_here":
        raise ValueError(
            "Не задано валідний OWNER_CHAT_ID у файлі .env. "
            "Вкажіть числовий Telegram ID власника кав'ярні."
        )

    try:
        owner_chat_id = int(raw_owner_id)
    except ValueError as exc:
        raise ValueError(
            f"OWNER_CHAT_ID має бути цілим числом, отримано: {raw_owner_id!r}"
        ) from exc

    owner_bot_token = os.getenv("OWNER_BOT_TOKEN", "").strip()
    if owner_bot_token == "your_personal_owner_bot_token_here":
        owner_bot_token = ""

    return Settings(
        bot_token=token,
        owner_chat_id=owner_chat_id,
        owner_bot_token=owner_bot_token,
    )


def get_llm_settings(provider_override: str | None = None) -> LLMSettings:
    """Повертає конфігурацію LLM-провайдера та моделей для кожної ролі."""
    load_dotenv(BASE_DIR / ".env", override=False)
    provider = (provider_override or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()

    if provider in ("none", "rules", "off", "disabled"):
        return LLMSettings(
            provider="rules",
            base_url="",
            api_key="",
            router_model="rule-based",
            barista_model="rule-based",
            facility_model="rule-based",
            enabled=False,
        )

    preset = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["ollama"])
    base_url = os.getenv("LLM_BASE_URL", "").strip() or preset["base_url"]
    api_key = (
        os.getenv("LLM_API_KEY", "").strip()
        or os.getenv(preset["api_key_env"], "").strip()
        or preset["default_api_key"]
    )

    router_model = os.getenv("ROUTER_MODEL", "").strip() or preset["router_model"]
    barista_model = os.getenv("BARISTA_MODEL", "").strip() or preset["barista_model"]
    facility_model = os.getenv("FACILITY_MODEL", "").strip() or preset["facility_model"]

    raw_timeout = os.getenv("LLM_TIMEOUT_SEC", "30").strip()
    try:
        timeout_sec = float(raw_timeout)
    except ValueError:
        timeout_sec = 30.0

    enabled = bool(api_key)
    return LLMSettings(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        router_model=router_model,
        barista_model=barista_model,
        facility_model=facility_model,
        timeout_sec=timeout_sec,
        enabled=enabled,
    )
