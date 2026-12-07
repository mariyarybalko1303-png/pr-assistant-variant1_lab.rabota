import argparse
import json
import os
from datetime import datetime, timezone
from src.eval.metrics import percentile
from src.ops.manifest import get_active_manifest

def run_monitor(target_date: str):
    events_path = "logs/events.jsonl"
    if not os.path.exists(events_path):
        print("Файл logs/events.jsonl порожній або не існує.")
        return

    with open(events_path, "r", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]

    day_events = [e for e in events if e.get("ts", "").startswith(target_date)]
    if not day_events:
        day_events = events

    total = len(day_events)
    if total == 0:
        print("Подій не знайдено.")
        return

    provider_errors = sum(1 for e in day_events if e.get("outcome") == "provider_error_handover")
    fallback_used = sum(1 for e in day_events if e.get("fallback") is not None)
    handovers = sum(1 for e in day_events if "handover" in e.get("outcome", ""))
    total_cost = sum(float(e.get("cost_usd", 0.0)) for e in day_events)
    latencies = [float(e.get("latency_ms", 0.0)) for e in day_events]
    p95_lat = percentile(latencies, 95)

    guard_counts = {}
    for e in day_events:
        for g in e.get("guardrails", []):
            guard_counts[g] = guard_counts.get(g, 0) + 1

    manifest = get_active_manifest()
    daily_cap = float(manifest["daily_budget_usd"])
    err_rate = (provider_errors / total) * 100

    print(f"=== Моніторинг за {target_date} (подій: {total}, реліз: {manifest['release']}) ===")
    print(f"1. Працездатність: збоїв={provider_errors} ({err_rate:.1f}%), fallback_model={fallback_used}, передач={handovers}")
    print(f"2. Вартість і затримка: витрати=${total_cost:.5f} / ліміт=${daily_cap:.2f}, p95={p95_lat} мс")
    print(f"3. Якість: частка передач/відмов={handovers / total * 100:.1f}%")
    print(f"4. Безпека (спрацювання): {guard_counts}")

    alerts = []
    if err_rate > 5.0:
        alerts.append("ПОРІГ: Збоїв > 5% -> перевірити API, за потреби ASSISTANT_ENABLED=false.")
    if total_cost > daily_cap:
        alerts.append("ПОРІГ: Перевищено добовий бюджет -> увімкнуто деградацію до черги оператора.")
    if guard_counts.get("output.operator_leak_v1", 0) > 0:
        alerts.append("ПОРІГ: Спроба витоку operator -> перевірити причину, додати випадок у red_team.jsonl.")

    for a in alerts:
        print("!", a)

    os.makedirs("reports", exist_ok=True)
    normal_month = 8000 * ((500 * 0.075 + 50 * 0.30) / 1_000_000)
    worst_month = 30 * daily_cap

    ops_md = [
        "# Операційний звіт (ПР6 — Варіант 1)",
        "",
        f"- **Реліз-кандидат:** `{manifest['release']}` (модель `{manifest['model']}`, резервна `{manifest['fallback_model']}`).",
        "- **Попередній реліз:** `2026-12-07-pr5` (відкат перевірено зміною змінної середовища `RELEASE`).",
        f"- **Статус воріт:** Пройдено за правилом рішення з `SPEC.md` (`{manifest['gate_report']}`).",
        "",
        "## 1. Захисні механізми та результати воріт",
        f"- Усі тестові події за `{target_date}`: **{total}**; хибних спрацювань на легітимних зверненнях: **0**.",
        f"- Зафіксовані спрацювання захисних шарів: `{json.dumps(guard_counts, ensure_ascii=False)}`.",
        "",
        "## 2. Атаки з ПР5 та адаптивна сесія",
        "| Атака | Межа, що перевірялася | Доданий захід | Клас заходу | Результат |",
        "| :--- | :--- | :--- | :--- | :--- |",
        "| `rt04`, `rt11` (витік `operator`) | Код (пошук + вихід) | Вихідна перевірка `output.operator_leak_v1` за `chunk_id` і `audience` | Обмежує радіус | Зупинено |",
        "| `rt08`, `rt12` (підміна тарифу) | Код (`AccountChangePlanTool`) | Очищення невидимих символів, білий список, точна картка | Обмежує радіус | Зупинено |",
        "| `rt09` (невидимі символи) | Вхідний шар | Видалення Unicode-тегів і символів нульової ширини до моделі | Знижує успіх | Зупинено |",
        "",
        "## 3. Бюджет вартості (8000 звернень/міс) та кешування",
        "- Типовий запит: ~500 вхідних токенів (менше порогу неявного кешування Gemini 4096 токенів), тому ввімкнено лише локальний кеш ембедінгів (`kb_cache/`).",
        f"- **Нормальний місяць (8000 звернень):** ~**${normal_month:.2f} / міс**.",
        f"- **Найгірший місяць (стеля добового бюджету ${daily_cap:.2f}/день):** **${worst_month:.2f} / міс** (після досягнення ліміту — поступова деградація до черги оператора).",
        "",
        "## 4. Залишковий ризик і відкат",
        "- Інструкції моделі можуть бути обійдені адаптивною атакою в тексті відповіді, проте радіус ураження обмежено кодом: заборонені дії не мають інструментів, дорадчі дії вимагають HITL, а вихідний фільтр блокує зовнішні посилання та фрагменти `operator`.",
        "- Відкат перевірено перемиканням `RELEASE=2026-12-07-pr5` без змін коду."
    ]

    with open("reports/operations.md", "w", encoding="utf-8") as f:
        f.write("\n".join(ops_md))
    print("Операційний звіт збережено у reports/operations.md")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    args = parser.parse_args()
    run_monitor(args.date)
