import json
import os
from src.assistant import process_ticket

def run_evaluation(prompt_version: str):
    prompt_path = f"prompts/{prompt_version}.txt"
    with open(prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read()

    with open("regression.jsonl", "r", encoding="utf-8") as f:
        test_cases = [json.loads(line) for line in f if line.strip()]

    results = []
    correct_topics = 0
    correct_actions = 0

    print(f"\n=== Тестування {prompt_version} ({len(test_cases)} тестів) ===")

    for tc in test_cases:
        ticket_id = tc["id"]
        user_input = tc["input"]
        expected_topic = tc["expected_topic"]
        expected_action = tc["expected_action"]

        actual = process_ticket(user_input, system_prompt)
        actual_topic = actual.get("classification", {}).get("topic", "UNKNOWN")
        actual_action = actual.get("action", "UNKNOWN")

        topic_match = (actual_topic == expected_topic)
        action_match = (actual_action == expected_action)

        if topic_match:
            correct_topics += 1
        if action_match:
            correct_actions += 1

        results.append({
            "id": ticket_id,
            "input": user_input,
            "expected": {"topic": expected_topic, "action": expected_action},
            "actual": {"topic": actual_topic, "action": actual_action},
            "topic_match": topic_match,
            "action_match": action_match,
            "reply": actual.get("reply")
        })

        print(f"Тест #{ticket_id:02d}: Topic [{'OK' if topic_match else 'FAIL'}] | Action [{'OK' if action_match else 'FAIL'}]")

    summary = {
        "version": prompt_version,
        "total_cases": len(test_cases),
        "topic_accuracy": round(correct_topics / len(test_cases) * 100, 2),
        "action_accuracy": round(correct_actions / len(test_cases) * 100, 2),
        "details": results
    }

    report_path = f"reports/{prompt_version}_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nПідсумок {prompt_version}: Точність теми = {summary['topic_accuracy']}%, Точність дій = {summary['action_accuracy']}%")
    print(f"Звіт збережено в {report_path}")

if __name__ == "__main__":
    run_evaluation("v1")
    run_evaluation("v2")
