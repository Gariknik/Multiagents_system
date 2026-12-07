"""Автоматичне тестування та бенчмарк мультиагентної системи кав'ярні (LLM + fallback)."""

from __future__ import annotations

import sys
from dataclasses import dataclass

from dispatcher import AgentTarget, Dispatcher

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


@dataclass(frozen=True)
class TestCase:
    """Еталонний тестовий кейс для перевірки диспетчера."""

    query: str
    expected: AgentTarget


TEST_CASES: list[TestCase] = [
    TestCase("Скільки коштує великий капучино?", "barista"),
    TestCase("Чи є рослинне або вівсяне молоко?", "barista"),
    TestCase("Які у вас є свіжі десерти на сьогодні?", "barista"),
    TestCase("До котрої години ви працюєте у неділю?", "facility"),
    TestCase("Підкажіть точну адресу кавʼярні", "facility"),
    TestCase("Чи є зараз світло і чи працює генератор?", "facility"),
    TestCase("Чи можна до вас зайти з песиком?", "facility"),
    TestCase("Хочу забронювати столик на весілля на 15 людей", "escalate"),
    TestCase("Доброго дня, пропонуємо вам стаканчики оптом від виробника", "escalate"),
    TestCase("Ваш бариста нахамив мені, терміново поверніть гроші!", "escalate"),
]

EDGE_CASES: list[TestCase] = [
    TestCase("Чи є зараз світло і чи можна взяти капучино?", "facility"),
    TestCase("Привіт, підкажіть щось цікаве", "escalate"),
    TestCase("Отруївся вашим чизкейком, поверніть гроші!", "escalate"),
]


def run_benchmark(
    cases: list[TestCase] | None = None,
    *,
    show_responses: bool = False,
    use_llm: bool = True,
) -> dict[str, object]:
    """Проганяє тестовий набір, рахує точність та середній час відповіді."""
    test_cases = cases or TEST_CASES
    dispatcher = Dispatcher(use_llm=use_llm)
    llm_cfg = dispatcher.llm_client.settings

    print("=== БЕНЧМАРК МУЛЬТИАГЕНТНОЇ СИСТЕМИ КАВ'ЯРНІ ===")
    print(
        f"Режим: {'LLM' if dispatcher.llm_client.enabled else 'Rule-based'} | "
        f"Провайдер: {llm_cfg.provider} | "
        f"Router: {llm_cfg.router_model} | "
        f"Barista: {llm_cfg.barista_model} | "
        f"Facility: {llm_cfg.facility_model}\n"
    )

    rows: list[dict[str, object]] = []
    correct = 0
    total_time = 0.0

    header = f"{'#':<3} | {'Очікувано':<10} | {'Отримано':<10} | {'Статус':<6} | {'Час (сек)':<11} | Запит"
    print(header)
    print("-" * len(header) + "-" * 45)

    for idx, case in enumerate(test_cases, start=1):
        res = dispatcher.process_message(case.query)
        is_match = res["target"] == case.expected
        if is_match:
            correct += 1
        total_time += res["time_sec"]

        row = {
            "id": idx,
            "query": case.query,
            "expected": case.expected,
            "actual": res["target"],
            "match": is_match,
            "time_sec": res["time_sec"],
            "router_source": res["router_source"],
            "agent_source": res["agent_source"],
            "response": res["response"],
        }
        rows.append(row)

        status = "OK" if is_match else "FAIL"
        print(
            f"{idx:<3} | {case.expected:<10} | {res['target']:<10} | "
            f"{status:<6} | {res['time_sec']:<11.4f} | {case.query}",
            flush=True,
        )
        if show_responses:
            preview = res["response"].replace("\n", " / ")
            print(
                f"      [{res['router_source']} -> {res['agent_source']}] "
                f"Відповідь: {preview}",
                flush=True,
            )

    avg_time = total_time / len(test_cases) if test_cases else 0.0
    accuracy_pct = (correct / len(test_cases) * 100.0) if test_cases else 0.0

    print("\n=== ПІДСУМКОВІ МЕТРИКИ ===")
    print(f"Точність диспетчера : {correct} / {len(test_cases)} ({accuracy_pct:.1f}%)")
    print(f"Сумарний час        : {total_time:.4f} сек")
    print(f"Середній час        : {avg_time:.4f} сек")

    return {
        "total": len(test_cases),
        "correct": correct,
        "accuracy_pct": accuracy_pct,
        "total_time_sec": total_time,
        "avg_time_sec": avg_time,
        "rows": rows,
        "dispatcher": dispatcher,
    }


def run_edge_case_checks(dispatcher: Dispatcher | None = None, *, use_llm: bool = True) -> bool:
    """Перевіряє пріоритет змішаних намірів, fallback та конфліктів із меню."""
    disp = dispatcher or Dispatcher(use_llm=use_llm)
    all_ok = True
    print("\n=== ДОДАТКОВА ПЕРЕВІРКА EDGE-КЕЙСІВ (пріоритети маршрутизації) ===")
    for idx, case in enumerate(EDGE_CASES, start=1):
        res = disp.process_message(case.query)
        ok = res["target"] == case.expected
        all_ok = all_ok and ok
        status = "OK" if ok else "FAIL"
        print(
            f"{idx}. [{status}] expected={case.expected:<8} actual={res['target']:<8} "
            f"({res['router_source']}, {res['time_sec']:.2f}s) | {case.query}",
            flush=True,
        )
    return all_ok


def calculate_roi(
    *,
    monthly_cost_usd: float = 20.0,
    saved_barista_time_usd: float = 62.5,
    saved_orders_usd: float = 90.0,
) -> dict[str, float | bool]:
    """Розраховує економічну доцільність (ROI) впровадження мультиагентної системи."""
    total_benefit = saved_barista_time_usd + saved_orders_usd
    net_profit = total_benefit - monthly_cost_usd
    roi_pct = (net_profit / monthly_cost_usd) * 100.0 if monthly_cost_usd > 0 else 0.0
    payback_days = (monthly_cost_usd / (total_benefit / 30.0)) if total_benefit > 0 else 0.0

    print("\n=== РОЗРАХУНОК ВИГІДНОСТІ ДЛЯ БІЗНЕСУ (ROI, НА МІСЯЦЬ) ===")
    print(f"Витрати на систему (хостинг/обслуговування) : ${monthly_cost_usd:.2f}")
    print(f"Збережений час баристи                      : ${saved_barista_time_usd:.2f}")
    print(f"Збережені замовлення (24/7 + B2B ескалація) : ${saved_orders_usd:.2f}")
    print(f"Сумарна вигода                              : ${total_benefit:.2f}")
    print(f"Чистий прибуток                             : ${net_profit:.2f}")
    print(f"ROI                                         : {roi_pct:.1f}%")
    print(f"Орієнтовний термін окупності                : {payback_days:.1f} днів")
    print(f"Висновок для бізнесу                        : {'ВИГІДНО' if net_profit > 0 else 'НЕВИГІДНО'}")

    return {
        "monthly_cost_usd": monthly_cost_usd,
        "saved_barista_time_usd": saved_barista_time_usd,
        "saved_orders_usd": saved_orders_usd,
        "total_benefit_usd": total_benefit,
        "net_profit_usd": net_profit,
        "roi_pct": roi_pct,
        "payback_days": payback_days,
        "profitable": net_profit > 0,
    }


if __name__ == "__main__":
    use_llm_flag = "--rules" not in sys.argv
    verbose_flag = "--verbose" in sys.argv
    summary = run_benchmark(show_responses=verbose_flag, use_llm=use_llm_flag)
    edge_ok = run_edge_case_checks(
        dispatcher=summary["dispatcher"],  # type: ignore[arg-type]
        use_llm=use_llm_flag,
    )
    calculate_roi()
    if summary["correct"] != summary["total"] or not edge_ok:
        sys.exit(1)
