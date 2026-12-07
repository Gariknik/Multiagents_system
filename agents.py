"""Спеціалізовані LLM-агенти мультиагентної системи кав'ярні з локальним fallback."""

from __future__ import annotations

from dataclasses import dataclass, field

from llm_client import LLMClient, LLMUnavailableError


@dataclass
class BaristaAgent:
    """Агент-фахівець із меню, напоїв, зерна, молока та десертів (LLM + fallback)."""

    llm_client: LLMClient | None = None
    model: str | None = None
    role: str = "Бариста-консультант"
    last_source: str = field(default="rules", init=False)
    menu: dict[str, dict[str, object]] = field(
        default_factory=lambda: {
            "капучино": {
                "name": "Капучино",
                "sizes": {"S (200 мл)": 65, "M (300 мл)": 80, "L / великий (400 мл)": 95},
                "available": True,
                "notes": "Збалансований напій на основі еспресо та шовковистої молочної піни.",
            },
            "лате": {
                "name": "Лате",
                "sizes": {"M (300 мл)": 85, "L / великий (400 мл)": 100},
                "available": True,
                "notes": "Ніжний молочний напій із м'яким кавовим післясмаком.",
            },
            "флет": {
                "name": "Флет-вайт",
                "sizes": {"Стандарт (220 мл)": 85},
                "available": True,
                "notes": "Подвійний еспресо з тонким шаром глянцевої піни, насичений смак.",
            },
            "еспресо": {
                "name": "Еспресо / Допіо",
                "sizes": {"Еспресо (30 мл)": 50, "Допіо (60 мл)": 65},
                "available": True,
                "notes": "Щільне тіло, ноти молочного шоколаду та смаженого фундука.",
            },
            "американо": {
                "name": "Американо",
                "sizes": {"M (220 мл)": 55, "L (320 мл)": 70},
                "available": True,
                "notes": "Класична чорна кава на основі еспресо.",
            },
            "фільтр": {
                "name": "Фільтр-кава (V60 / батч-брю)",
                "sizes": {"250 мл": 75},
                "available": True,
                "notes": "Легкий, ароматний напій із квітково-цитрусовими нотами.",
            },
            "матча": {
                "name": "Матча-лате",
                "sizes": {"M (300 мл)": 105},
                "available": True,
                "notes": "Церемоніальна японська матча з молоком на вибір.",
            },
        }
    )
    milk_options: dict[str, dict[str, object]] = field(
        default_factory=lambda: {
            "класичне": {"name": "Класичне коров'яче", "extra_uah": 0, "available": True},
            "безлактозне": {"name": "Безлактозне", "extra_uah": 10, "available": True},
            "вівсяне": {"name": "Вівсяне (рослинне)", "extra_uah": 20, "available": True},
            "мигдальне": {"name": "Мигдальне (рослинне)", "extra_uah": 20, "available": True},
            "кокосове": {"name": "Кокосове (рослинне)", "extra_uah": 20, "available": True},
        }
    )
    beans: list[dict[str, str]] = field(
        default_factory=lambda: [
            {
                "name": "Бразилія Сантос (100% арабіка)",
                "method": "Еспресо та молочні напої",
                "profile": "Молочний шоколад, фундук, карамель, низька кислотність",
            },
            {
                "name": "Ефіопія Іргачеффе (100% спешелті арабіка)",
                "method": "Фільтр-кава та V60",
                "profile": "Жасмин, бергамот, білий персик, яскрава солодка кислотність",
            },
            {
                "name": "Колумбія Декаф (без кофеїну)",
                "method": "Будь-який напій на замовлення",
                "profile": "Какао, червоне яблуко, м'який збалансований смак",
            },
        ]
    )
    desserts: list[dict[str, object]] = field(
        default_factory=lambda: [
            {"name": "Баскський чизкейк", "price_uah": 135, "available": True},
            {"name": "Мигдальний круасан", "price_uah": 95, "available": True},
            {"name": "Лимонний тарт із меренгою", "price_uah": 110, "available": True},
            {"name": "Шоколадний брауні (без глютену)", "price_uah": 115, "available": True},
            {"name": "Класичний медовик", "price_uah": 120, "available": False},
        ]
    )

    def build_knowledge_base(self) -> str:
        """Формує текстовий контекст бази знань меню для системного промпта LLM."""
        parts = [
            self._format_full_menu(),
            self._format_milk(),
            self._format_desserts(),
            self._format_beans(),
        ]
        unavailable = [d["name"] for d in self.desserts if not d["available"]]
        if unavailable:
            parts.append("Тимчасово немає в наявності: " + ", ".join(str(x) for x in unavailable))
        return "\n\n".join(parts)

    def _build_system_prompt(self) -> str:
        return (
            "You are a friendly specialty coffee shop barista consultant.\n"
            "Answer the customer's question concisely (1-4 sentences or a short bullet list) "
            "in natural Ukrainian (or in the customer's language if they write in Russian/English).\n"
            "STRICT RULES:\n"
            "1. Use ONLY the facts, prices, and availability from the KNOWLEDGE BASE below.\n"
            "2. NEVER invent prices, drinks, or discounts.\n"
            "3. Do NOT offer items marked as temporarily unavailable.\n"
            "4. Mention exact prices and sizes when asked.\n\n"
            f"KNOWLEDGE BASE:\n{self.build_knowledge_base()}"
        )

    def _format_drink(self, key: str) -> str:
        item = self.menu[key]
        sizes: dict[str, int] = item["sizes"]  # type: ignore[assignment]
        prices_str = ", ".join(f"{size} — {price} грн" for size, price in sizes.items())
        return f"☕ {item['name']}: {prices_str}.\nСмаковий профіль: {item['notes']}"

    def _format_milk(self) -> str:
        lines = ["🥛 Доступні види молока:"]
        for opt in self.milk_options.values():
            if opt["available"]:
                extra = int(opt["extra_uah"])  # type: ignore[arg-type]
                suffix = "входить у вартість" if extra == 0 else f"+{extra} грн"
                lines.append(f"• {opt['name']} ({suffix})")
        return "\n".join(lines)

    def _format_desserts(self) -> str:
        available = [d for d in self.desserts if d["available"]]
        lines = ["🍰 Свіжі десерти на сьогодні в наявності:"]
        for dessert in available:
            lines.append(f"• {dessert['name']} — {dessert['price_uah']} грн")
        return "\n".join(lines)

    def _format_beans(self) -> str:
        lines = ["🌱 Наше кавове зерно:"]
        for bean in self.beans:
            lines.append(f"• {bean['name']} ({bean['method']}) — {bean['profile']}.")
        return "\n".join(lines)

    def _format_full_menu(self) -> str:
        lines = ["📋 Основне меню кав'ярні:"]
        for item in self.menu.values():
            if item["available"]:
                sizes: dict[str, int] = item["sizes"]  # type: ignore[assignment]
                prices = ", ".join(f"{size}: {price} грн" for size, price in sizes.items())
                lines.append(f"• {item['name']} — {prices}")
        return "\n".join(lines)

    def _fallback_answer(self, query: str) -> str:
        """Локальна детермінована відповідь, якщо LLM недоступний або вимкнений."""
        text = query.lower()
        sections: list[str] = []

        drink_triggers = {
            "капучино": ("капучино", "капуч"),
            "лате": ("лате", "латте"),
            "флет": ("флет", "flat"),
            "еспресо": ("еспресо", "допіо"),
            "американо": ("американо",),
            "фільтр": ("фільтр", "v60", "пуровер", "батч"),
            "матча": ("матча", "матчу"),
        }
        for drink_key, triggers in drink_triggers.items():
            if any(t in text for t in triggers):
                sections.append(self._format_drink(drink_key))

        if any(w in text for w in ("молок", "рослинн", "вівсян", "мигдальн", "кокосов", "безлактоз", "лактоз")):
            sections.append(self._format_milk())

        if any(w in text for w in ("десерт", "чизкейк", "чізкейк", "круасан", "тарт", "брауні", "тістеч", "солодк", "випічк")):
            sections.append(self._format_desserts())

        if any(w in text for w in ("зерн", "арабік", "обсмаж", "декаф", "кофеїн", "смак", "кислинк")):
            sections.append(self._format_beans())

        if not sections:
            return (
                self._format_full_menu()
                + "\n\nТакож є рослинне/безлактозне молоко (+10–20 грн) та свіжі десерти (від 95 грн)."
            )

        return "\n\n".join(sections)

    def answer(self, query: str) -> str:
        """Формує експертну відповідь через LLM із автоматичним локальним fallback."""
        if self.llm_client and self.llm_client.enabled:
            target_model = self.model or self.llm_client.settings.barista_model
            try:
                reply = self.llm_client.chat(
                    model=target_model,
                    system_prompt=self._build_system_prompt(),
                    user_message=query,
                    temperature=0.2,
                    max_tokens=280,
                )
                self.last_source = f"llm:{target_model}"
                return reply
            except LLMUnavailableError:
                self.last_source = "fallback:rules"
                return self._fallback_answer(query)

        self.last_source = "rules"
        return self._fallback_answer(query)


@dataclass
class FacilityAgent:
    """Агент-фахівець із локації, графіка роботи, світла, Wi-Fi та pet-friendly (LLM + fallback)."""

    llm_client: LLMClient | None = None
    model: str | None = None
    role: str = "Адміністратор локації"
    last_source: str = field(default="rules", init=False)
    info: dict[str, str] = field(
        default_factory=lambda: {
            "address": (
                "📍 Наша адреса: м. Київ, вул. Ярославів Вал, 15 "
                "(5 хвилин пішки від ст. м. «Золоті ворота», вхід із фасаду)."
            ),
            "schedule": (
                "🕒 Графік роботи:\n"
                "• Пн–Пт: 08:00 – 21:00\n"
                "• Сб–Нд (у тому числі в неділю): 09:00 – 22:00"
            ),
            "power": (
                "⚡ Світло та живлення: ми працюємо безперебійно навіть під час блекаутів! "
                "У кав'ярні є власний генератор і зарядна станція EcoFlow, а біля кожного столика — розетки."
            ),
            "wifi": (
                "📶 Wi-Fi: безкоштовний швидкісний оптоволоконний інтернет "
                "(із резервним Starlink під час відключень). Мережа: CoffeeCraft_Guest, пароль підкаже бариста."
            ),
            "pets": (
                "🐾 Pet-friendly: так, ми раді гостям із песиками та котиками будь-якого розміру! "
                "У нас завжди є свіжа вода та безкоштовні смаколики для ваших хвостиків."
            ),
        }
    )

    def build_knowledge_base(self) -> str:
        return (
            "- Address (Адреса кав'ярні): м. Київ, вул. Ярославів Вал, 15 "
            "(5 хвилин пішки від станції метро «Золоті ворота», вхід із фасаду).\n"
            "- Working hours (Графік роботи): "
            "Понеділок–П'ятниця: 08:00–21:00; Субота та Неділя: 09:00–22:00.\n"
            "- Power & Generator (Світло, генератор, блекаути): "
            "Так, світло є завжди і власний генератор працює справно! "
            "Також є зарядна станція EcoFlow та розетки біля кожного столика — працюємо безперебійно навіть під час блекаутів.\n"
            "- Wi-Fi: Безкоштовний оптоволоконний інтернет із резервним Starlink. "
            "Мережа: CoffeeCraft_Guest, пароль підкаже бариста.\n"
            "- Pet-friendly (Тварини / собаки / песики): "
            "Так, можна приходити з песиками та котиками будь-якого розміру! "
            "Завжди є мисочка зі свіжою водою та безкоштовні смаколики."
        )

    def _build_system_prompt(self) -> str:
        return (
            "You are a polite coffee shop location administrator.\n"
            "Answer the customer's question directly and concisely (1-3 sentences) "
            "in natural Ukrainian (or in the customer's language if they write in Russian/English).\n"
            "STRICT RULES:\n"
            "1. Use ONLY the facts from the KNOWLEDGE BASE below — every detail requested by the user is there.\n"
            "2. ALWAYS include the exact address, hours, or details from the KNOWLEDGE BASE when asked.\n"
            "3. NEVER invent extra addresses, phone numbers, or Wi-Fi passwords.\n"
            "4. If the customer asks about both power/location and coffee, confirm that the cafe is open and has power.\n\n"
            f"KNOWLEDGE BASE:\n{self.build_knowledge_base()}"
        )

    def _fallback_answer(self, query: str) -> str:
        """Локальна детермінована відповідь, якщо LLM недоступний або вимкнений."""
        text = query.lower()
        sections: list[str] = []

        if any(w in text for w in ("адрес", "де ви", "знаходит", "дістатис", "доїхат", "метро", "локац")):
            sections.append(self.info["address"])

        if any(w in text for w in ("графік", "працюєт", "годин", "відкрит", "зачиня", "неділ", "субот", "вихідн", "розклад")):
            sections.append(self.info["schedule"])

        if any(w in text for w in ("світл", "генератор", "блекаут", "електрик", "живлен", "розетк", "зарядит", "ecoflow")):
            sections.append(self.info["power"])

        if any(w in text for w in ("wifi", "wi-fi", "вайфай", "вай-фай", "інтернет", "ноутбук", "попрацюват")):
            sections.append(self.info["wifi"])

        if any(w in text for w in ("собак", "песик", "псом", "тварин", "котик", "pet", "улюбленц")):
            sections.append(self.info["pets"])

        if not sections:
            return "\n\n".join(self.info.values())

        return "\n\n".join(sections)

    def answer(self, query: str) -> str:
        """Формує відповідь через LLM із автоматичним локальним fallback."""
        if self.llm_client and self.llm_client.enabled:
            target_model = self.model or self.llm_client.settings.facility_model
            try:
                reply = self.llm_client.chat(
                    model=target_model,
                    system_prompt=self._build_system_prompt(),
                    user_message=query,
                    temperature=0.2,
                    max_tokens=250,
                )
                self.last_source = f"llm:{target_model}"
                return reply
            except LLMUnavailableError:
                self.last_source = "fallback:rules"
                return self._fallback_answer(query)

        self.last_source = "rules"
        return self._fallback_answer(query)


@dataclass
class HumanEscalator:
    """Модуль обробки ескалацій та передачі складних запитів власнику кав'ярні."""

    role: str = "Модуль ескалації на власника"
    client_message: str = "Передаю ваше запитання власнику кав'ярні, зараз зв'яжемося!"
    last_source: str = field(default="deterministic:escalator", init=False)

    def answer(self, query: str = "") -> str:
        """Повертає системне повідомлення клієнту про передачу запиту людині."""
        _ = query
        self.last_source = "deterministic:escalator"
        return self.client_message

    def format_for_owner(self, user_id: int, username: str | None, text: str) -> str:
        """Форматує сповіщення для пересилки в особистий чат власнику."""
        sender = f"@{username} (ID: {user_id})" if username else f"ID: {user_id}"
        return (
            "⚠️ [Ескалація з кав'ярні]\n"
            f"Від: {sender}\n"
            f"Текст: {text}"
        )
