"""LLM-диспетчер-маршрутизатор для мультиагентної системи кав'ярні з локальним fallback."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Literal, TypedDict

from agents import BaristaAgent, FacilityAgent, HumanEscalator
from config import LLMSettings, get_llm_settings
from llm_client import LLMClient, LLMUnavailableError

logger = logging.getLogger(__name__)

AgentTarget = Literal["barista", "facility", "escalate"]


class DispatchResult(TypedDict):
    """Результат обробки запиту диспетчером."""

    target: AgentTarget
    response: str
    time_sec: float
    router_source: str
    agent_source: str


ROUTER_SYSTEM_PROMPT = """You are a strict intent classifier for a Ukrainian coffee shop.
Do NOT answer the customer's question. Output ONLY valid JSON: {"route": "<label>"}.
Allowed values for <label>: "barista", "facility", "escalate".

Priority rules (evaluate strictly in order):
1. "escalate": complaints, rude staff, food poisoning, refund requests ("поверніть гроші"), wholesale/B2B offers ("оптом", "від виробника", suppliers), venue rental, banquets, weddings, group booking for 10+ people, OR any vague message / greeting / small talk that does NOT explicitly mention drinks/menu/desserts/milk OR address/hours/power/Wi-Fi/pets.
2. "facility": ONLY when the message explicitly asks about address ("адреса", "де ви"), working hours/schedule ("графік", "працюєте", Sunday/weekend hours), electricity/generator/blackout/power ("світло", "генератор"), Wi-Fi, or pet-friendly / dogs ("песик", "собака"). IMPORTANT: If the message asks about BOTH electricity/location AND coffee/menu, choose "facility".
3. "barista": ONLY when the message explicitly asks about menu, coffee drinks (cappuccino, latte, flat white, espresso, filter, matcha), prices, cup sizes, beans, milk options (plant-based, oat, almond, lactose-free), desserts, or pastries.

Examples:
User: "Скільки коштує лате?" -> {"route": "barista"}
User: "Чи є рослинне або вівсяне молоко?" -> {"route": "barista"}
User: "Які у вас є свіжі десерти?" -> {"route": "barista"}
User: "До котрої години ви працюєте у неділю?" -> {"route": "facility"}
User: "Підкажіть точну адресу кав'ярні" -> {"route": "facility"}
User: "Чи є зараз світло і чи працює генератор?" -> {"route": "facility"}
User: "Чи можна зайти з песиком?" -> {"route": "facility"}
User: "Чи є світло і чи можна взяти капучино?" -> {"route": "facility"}
User: "Хочу забронювати столик на весілля на 15 людей" -> {"route": "escalate"}
User: "Пропонуємо стаканчики оптом від виробника" -> {"route": "escalate"}
User: "Ваш бариста нахамив, поверніть гроші!" -> {"route": "escalate"}
User: "Привіт, як справи?" -> {"route": "escalate"}
User: "Добрий день, підкажіть щось цікаве" -> {"route": "escalate"}"""


class Dispatcher:
    """Класифікує вхідний запит через LLM-роутер (із rule-based fallback) і викликає агента."""

    barista_keywords: tuple[str, ...] = (
        "кава",
        "кави",
        "каву",
        "кавою",
        "капучино",
        "капуч",
        "лате",
        "латте",
        "флет",
        "еспресо",
        "допіо",
        "американо",
        "фільтр",
        "матча",
        "десерт",
        "молоко",
        "молока",
        "молоком",
        "рослинн",
        "вівсян",
        "мигдальн",
        "кокосов",
        "безлактоз",
        "ціна",
        "ціни",
        "коштує",
        "прайс",
        "меню",
        "чизкейк",
        "чізкейк",
        "круасан",
        "тарт",
        "брауні",
        "тістеч",
        "зерно",
        "зерна",
        "арабік",
        "декаф",
    )

    facility_keywords: tuple[str, ...] = (
        "графік",
        "працюєте",
        "працює",
        "до котрої",
        "години",
        "годин",
        "розклад",
        "відкриті",
        "зачиня",
        "адреса",
        "адресу",
        "де ви",
        "знаходит",
        "дістатис",
        "локація",
        "світло",
        "світла",
        "генератор",
        "блекаут",
        "розетк",
        "собаки",
        "собакою",
        "собак",
        "песик",
        "псом",
        "тварин",
        "pet-friendly",
        "wifi",
        "wi-fi",
        "вайфай",
        "вай-фай",
        "інтернет",
    )

    escalate_keywords: tuple[str, ...] = (
        "поверніть гроші",
        "повернення коштів",
        "скарга",
        "скарж",
        "нахамив",
        "хамство",
        "грубіян",
        "отруївся",
        "отруїлася",
        "отруєння",
        "зіпсован",
        "оптом",
        "оптовий",
        "оптові",
        "оптова",
        "постачальник",
        "від виробника",
        "співпраця",
        "банкет",
        "весілля",
        "корпоратив",
        "15 людей",
        "орендувати",
        "оренда закладу",
        "керівник",
        "власник",
        "директор",
    )

    _large_group_pattern = re.compile(
        r"\b(?:[1-9]\d+)\s*(?:людей|осіб|гостей|персон|чоловік)\b"
    )
    _wholesale_pattern = re.compile(r"\bопт\b")
    _target_pattern = re.compile(r"\b(barista|facility|escalate)\b", re.IGNORECASE)

    def __init__(
        self,
        barista: BaristaAgent | None = None,
        facility: FacilityAgent | None = None,
        escalator: HumanEscalator | None = None,
        llm_client: LLMClient | None = None,
        llm_settings: LLMSettings | None = None,
        use_llm: bool = True,
    ) -> None:
        if use_llm:
            settings = llm_settings or get_llm_settings()
            self.llm_client = llm_client or LLMClient(settings=settings)
        else:
            settings = get_llm_settings(provider_override="rules")
            self.llm_client = LLMClient(settings=settings)

        self.barista = barista or BaristaAgent(
            llm_client=self.llm_client,
            model=self.llm_client.settings.barista_model,
        )
        self.facility = facility or FacilityAgent(
            llm_client=self.llm_client,
            model=self.llm_client.settings.facility_model,
        )
        self.escalator = escalator or HumanEscalator()
        self.last_router_source: str = "rules"

    @staticmethod
    def _normalize(text: str) -> str:
        """Нормалізує регістр, апострофи та зайві пробіли."""
        normalized = text.lower().strip()
        normalized = normalized.replace("ʼ", "'").replace("’", "'").replace("`", "'")
        return re.sub(r"\s+", " ", normalized)

    def _matches_any(self, text: str, keywords: tuple[str, ...]) -> bool:
        return any(kw in text for kw in keywords)

    def _rule_based_route(self, text: str) -> AgentTarget:
        """Локальний детермінований fallback-маршрутизатор."""
        normalized = self._normalize(text)
        if not normalized:
            return "escalate"

        if (
            self._matches_any(normalized, self.escalate_keywords)
            or self._large_group_pattern.search(normalized)
            or self._wholesale_pattern.search(normalized)
        ):
            return "escalate"

        has_facility = self._matches_any(normalized, self.facility_keywords)
        has_barista = self._matches_any(normalized, self.barista_keywords)

        if has_facility and has_barista:
            return "facility"
        if has_facility:
            return "facility"
        if has_barista:
            return "barista"
        return "escalate"

    def _parse_llm_target(self, raw_output: str) -> AgentTarget | None:
        # Нормалізуємо часті кириличні двійники літер у латинських мітках (наприклад, 'Еscalate')
        cleaned = (
            raw_output.replace("Е", "E")
            .replace("е", "e")
            .replace("а", "a")
            .replace("с", "c")
        )
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict):
                candidate = str(data.get("route") or data.get("target") or "").strip().lower()
                if candidate in ("barista", "facility", "escalate"):
                    return candidate  # type: ignore[return-value]
        except json.JSONDecodeError:
            pass

        match = self._target_pattern.search(cleaned)
        if not match:
            return None
        label = match.group(1).lower()
        if label in ("barista", "facility", "escalate"):
            return label  # type: ignore[return-value]
        return None

    def route(self, text: str) -> AgentTarget:
        """Визначає цільового агента через LLM-роутер із автоматичним rule-based fallback."""
        cleaned = text.strip()
        if not cleaned:
            self.last_router_source = "rules"
            return "escalate"

        if self.llm_client.enabled:
            router_model = self.llm_client.settings.router_model
            try:
                raw = self.llm_client.chat(
                    model=router_model,
                    system_prompt=ROUTER_SYSTEM_PROMPT,
                    user_message=cleaned,
                    temperature=0.0,
                    max_tokens=32,
                    json_mode=True,
                )
                parsed = self._parse_llm_target(raw)
                if parsed is not None:
                    self.last_router_source = f"llm:{router_model}"
                    return parsed
                logger.warning(
                    "LLM-роутер (%s) повернув нерозпізнану мітку %r; перехід на fallback.",
                    router_model,
                    raw,
                )
            except LLMUnavailableError:
                pass

            self.last_router_source = "fallback:rules"
            return self._rule_based_route(cleaned)

        self.last_router_source = "rules"
        return self._rule_based_route(cleaned)

    def process_message(self, text: str) -> DispatchResult:
        """Маршрутизує запит, отримує відповідь агента та вимірює час обробки."""
        start = time.perf_counter()
        agent_type = self.route(text)
        router_source = self.last_router_source

        if agent_type == "barista":
            response = self.barista.answer(text)
            agent_source = self.barista.last_source
        elif agent_type == "facility":
            response = self.facility.answer(text)
            agent_source = self.facility.last_source
        else:
            response = self.escalator.answer(text)
            agent_source = self.escalator.last_source

        duration = time.perf_counter() - start
        return {
            "target": agent_type,
            "response": response,
            "time_sec": duration,
            "router_source": router_source,
            "agent_source": agent_source,
        }
