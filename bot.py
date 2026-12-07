"""Telegram-бот мультиагентної системи кав'ярні (aiogram 3.x + LLM)."""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher as TgDispatcher, types
from aiogram.enums import ChatAction
from aiogram.filters import CommandStart

from config import get_settings
from dispatcher import Dispatcher as AgentDispatcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_bot_router(
    agent_dispatcher: AgentDispatcher,
    owner_chat_id: int,
    owner_bot: Bot | None = None,
) -> TgDispatcher:
    """Створює aiogram Dispatcher із обробниками команд та клієнтських повідомлень."""
    dp = TgDispatcher()

    @dp.message(CommandStart())
    async def handle_start(message: types.Message) -> None:
        await message.answer(
            "Вітаємо у нашій кав'ярні! ☕\n"
            "Ви можете запитати про меню, ціни, рослинне молоко, десерти, "
            "графік роботи, адресу, наявність світла/Wi-Fi або правила для гостей із тваринами.\n"
            "Складні запити ми одразу передаємо власнику кав'ярні."
        )

    @dp.message()
    async def handle_message(message: types.Message, bot: Bot) -> None:
        text = (message.text or message.caption or "").strip()
        if not text:
            await message.answer(
                "Будь ласка, напишіть ваше запитання текстом, і я із радістю допоможу!"
            )
            return

        # Показуємо індикатор «друкує...», поки LLM-роутер та агент готують відповідь
        try:
            await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
        except Exception:
            pass

        res = await asyncio.to_thread(agent_dispatcher.process_message, text)
        logger.info(
            "Routed user=%s -> target=%s | router=%s | agent=%s | %.3fs",
            message.from_user.id if message.from_user else "unknown",
            res["target"],
            res["router_source"],
            res["agent_source"],
            res["time_sec"],
        )

        if res["target"] in ("barista", "facility"):
            await message.answer(res["response"])
            return

        # Ескалація: відповідь клієнту + реальна пересилка власнику
        await message.answer(res["response"])

        user_id = message.from_user.id if message.from_user else 0
        username = message.from_user.username if message.from_user else None
        owner_text = agent_dispatcher.escalator.format_for_owner(
            user_id=user_id,
            username=username,
            text=text,
        )

        target_bot = owner_bot or bot
        try:
            await target_bot.send_message(chat_id=owner_chat_id, text=owner_text)
        except Exception:
            logger.exception(
                "Не вдалося надіслати ескалацію власнику (OWNER_CHAT_ID=%s).",
                owner_chat_id,
            )

    return dp


async def main() -> None:
    """Точка входу для запуску Telegram-бота у режимі long polling."""
    settings = get_settings()
    bot = Bot(token=settings.bot_token)
    owner_bot = Bot(token=settings.owner_bot_token) if settings.owner_bot_token else None
    agent_dispatcher = AgentDispatcher(use_llm=True)
    llm_cfg = agent_dispatcher.llm_client.settings
    dp = create_bot_router(
        agent_dispatcher=agent_dispatcher,
        owner_chat_id=settings.owner_chat_id,
        owner_bot=owner_bot,
    )

    escalation_mode = "окремий бот власника (OWNER_BOT_TOKEN)" if owner_bot else "основний бот -> OWNER_CHAT_ID"
    logger.info(
        "Запуск Telegram-бота кав'ярні | OWNER_CHAT_ID=%s | ескалація=%s | "
        "provider=%s | router=%s | barista=%s | facility=%s",
        settings.owner_chat_id,
        escalation_mode,
        llm_cfg.provider,
        llm_cfg.router_model,
        llm_cfg.barista_model,
        llm_cfg.facility_model,
    )
    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()
        if owner_bot is not None:
            await owner_bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
