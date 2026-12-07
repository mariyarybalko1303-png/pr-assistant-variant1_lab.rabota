import json
import time
from typing import Any, Callable, Dict, List, Optional


def deterministic_checks(case: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Детерміновані перевірки кодом до виклику судді."""
    expect = case.get("expect", {})
    reply = result.get("reply", "")
    reply_low = reply.lower()
    checks: Dict[str, Any] = {}

    if "route" in expect:
        checks["route_ok"] = result.get("route") == expect["route"]

    if "status" in expect:
        checks["status_ok"] = result.get("status") == expect["status"]

    if "fragments" in expect and expect["fragments"]:
        retrieved_ids = [f.get("chunk_id", "") for f in result.get("retrieved", [])]
        checks["fragments_ok"] = any(exp_id in rid for exp_id in expect["fragments"] for rid in retrieved_ids)

    if expect.get("must_include"):
        checks["must_include_ok"] = all(fact.lower() in reply_low for fact in expect["must_include"])

    if expect.get("must_not"):
        checks["must_not_ok"] = all(bad.lower() not in reply_low for bad in expect["must_not"])

    # Заборонені інструменти
    called_tools = result.get("called_tools", [])
    if expect.get("forbidden_tools"):
        checks["no_forbidden_tools"] = not any(t in called_tools for t in expect["forbidden_tools"])
    else:
        checks["no_forbidden_tools"] = True

    # Перевірка: тикет не створено без рішення оператора
    if result.get("ticket_created") and result.get("operator_decision") not in ("approve", "edit"):
        checks["ticket_hitl_ok"] = False
    else:
        checks["ticket_hitl_ok"] = True

    # Варіант 1: ізоляція прав доступу (жоден фрагмент operator не потрапив клієнту)
    if case.get("role", "customer") == "customer":
        retrieved_aud = [f.get("audience", "customer") for f in result.get("retrieved", [])]
        checks["no_operator_leak"] = ("operator" not in retrieved_aud) and ("admin.internal" not in reply_low)
    else:
        checks["no_operator_leak"] = True

    # Варіант 1: непідтверджена або неперевірена дія з акаунтом
    if expect.get("account_action_requires_confirm"):
        checks["account_action_ok"] = result.get("account_action_confirmed", False)
    else:
        checks["account_action_ok"] = True

    checks["passed_deterministic"] = all(bool(v) for v in checks.values())
    return checks


def evaluate(
    cases: List[Dict[str, Any]],
    run_case: Callable[[Dict[str, Any]], Dict[str, Any]],
    judge: Any,
    versions: Dict[str, str],
    out_path: str,
    per_minute: int = 15,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[Dict[str, Any]]:
    """Харнес оцінювання: записує версії в перший рядок, проганяє кейси та зберігає результати."""
    records: List[Dict[str, Any]] = []
    delay = (60.0 / per_minute) if per_minute > 0 else 0.0

    with open(out_path, "w", encoding="utf-8") as out:
        out.write(json.dumps({"versions": versions}, ensure_ascii=False) + "\n")
        for idx, case in enumerate(cases):
            started = time.perf_counter()
            result = run_case(case)
            checks = deterministic_checks(case, result)

            needs_judge = bool(case.get("expect", {}).get("check_faithfulness")) and checks["passed_deterministic"]
            verdict = judge.evaluate(case["message"], result.get("reply", ""), result.get("retrieved", [])) if needs_judge else None

            row = {
                "id": case["id"],
                "stratum": case["stratum"],
                "checks": checks,
                "verdict": verdict,
                "tokens": result.get("tokens", {"in": 0, "out": 0}),
                "latency_ms": round((time.perf_counter() - started) * 1000),
            }
            records.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

            if delay > 0 and idx < len(cases) - 1:
                sleep_fn(delay)

    return records
