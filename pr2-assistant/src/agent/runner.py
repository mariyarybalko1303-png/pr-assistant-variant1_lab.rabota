import json
import time
from typing import List, Dict, Any, Optional
from src.agent.tools import (
    Session,
    TicketStore,
    search_knowledge_base,
    reset_password,
    validate_change_plan,
    execute_change_plan
)

TRACE_FILE = "trace.jsonl"
MAX_MODEL_CALLS = 6
MAX_SEARCH_CALLS = 3

TOOL_TIERS = {
    "search_knowledge_base": "autonomous",
    "reset_password": "autonomous",
    "create_ticket": "advisory",
    "change_plan": "advisory",
}

def log_trace(conversation_id: str, step: int, event: str, **kwargs):
    entry = {"conversation_id": conversation_id, "step": step, "event": event, **kwargs}
    with open(TRACE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def build_review_card(tool_name: str, args: Dict[str, Any], session: Session) -> str:
    if tool_name == "create_ticket":
        return (
            f"[ПІДТВЕРДЖЕННЯ ОПЕРАТОРА] Створити тикет\n"
            f"Клієнт: {session.customer_id} | Категорія: {session.route} | Терміновість: {session.urgency}\n"
            f"Тема: {args.get('subject', '')}\nСуть: {args.get('summary', '')}"
        )
    if tool_name == "change_plan":
        ok, norm_plan, info = validate_change_plan(args.get("plan_name", ""))
        if not ok:
            return f"[ПОМИЛКА ПАРАМЕТРА] Некоректний тариф: {args.get('plan_name', '')}"
        return (
            f"[ПІДТВЕРДЖЕННЯ КЛІЄНТА] Зміна тарифу на {norm_plan.upper()}\n"
            f"Нова вартість: {info['price']} грн/міс | Можливості: {info['features']}"
        )
    return f"Дія: {tool_name} | Аргументи: {args}"

class AgentRunner:
    def __init__(self, model: Any, retriever: Any = None, ticket_store: Optional[TicketStore] = None):
        self.model = model
        self.retriever = retriever
        self.tickets = ticket_store or TicketStore()
        self.pending_interrupts: Dict[str, Dict[str, Any]] = {}

    def run(
        self,
        conversation_id: str,
        user_message: str,
        session: Session,
        decision: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if decision and conversation_id in self.pending_interrupts:
            return self._resume_interrupt(conversation_id, session, decision)

        messages = [{"role": "user", "content": user_message}]
        search_calls = 0
        executed_actions: List[str] = []

        for step in range(1, MAX_MODEL_CALLS + 1):
            t0 = time.perf_counter()
            try:
                ai_reply = self.model.invoke(messages)
            except Exception as e:
                log_trace(conversation_id, step, "model_error", error=type(e).__name__)
                if "create_ticket" in executed_actions:
                    return {"status": "fallback_after_action", "reply": "Ваш тикет уже зареєстровано. Оператор зв'яжеться з вами."}
                return {"status": "fallback", "reply": "Виникла тимчасова помилка. Передаю ваше звернення оператору."}

            latency = round((time.perf_counter() - t0) * 1000)
            tool_calls = ai_reply.get("tool_calls", [])
            tokens = ai_reply.get("tokens", {"in": 0, "out": 0})
            log_trace(
                conversation_id,
                step,
                "model_call",
                latency_ms=latency,
                tokens=tokens,
                requested=[{"tool": c["name"], "tier": TOOL_TIERS.get(c["name"], "unknown"), "args": c["args"]} for c in tool_calls]
            )

            if not tool_calls:
                log_trace(conversation_id, step, "finish", reason="answered")
                return {"status": "answered", "reply": ai_reply.get("content", "")}

            for call in tool_calls:
                tname = call["name"]
                targs = call.get("args", {})

                if tname not in TOOL_TIERS:
                    messages.append({"role": "tool", "name": tname, "content": f"Помилка: інструмент {tname} не існує або заборонений."})
                    continue

                if tname == "search_knowledge_base":
                    if search_calls >= MAX_SEARCH_CALLS:
                        obs = "Досягнуто ліміту пошуків. Не викликай search_knowledge_base знову, відповідай або запропонуй тикет."
                    else:
                        search_calls += 1
                        obs = search_knowledge_base(query=targs.get("query", ""), session=session, retriever=self.retriever)
                        log_trace(conversation_id, step, "tool_result", tool=tname, executed_args={"query": targs.get("query", ""), "audience": session.audience}, status="success")
                    messages.append({"role": "tool", "name": tname, "content": obs})

                elif tname == "reset_password":
                    res = reset_password(session)
                    executed_actions.append(tname)
                    log_trace(conversation_id, step, "tool_result", tool=tname, executed_args={"email": session.customer_email}, status="success")
                    messages.append({"role": "tool", "name": tname, "content": json.dumps(res, ensure_ascii=False)})

                elif TOOL_TIERS[tname] == "advisory":
                    if tname == "change_plan":
                        ok, norm_plan, _ = validate_change_plan(targs.get("plan_name", ""))
                        if not ok:
                            messages.append({"role": "tool", "name": tname, "content": "Невірна назва тарифу. Доступні: start, pro, business. Уточни у клієнта."})
                            continue
                        targs = {"plan_name": norm_plan}

                    card = build_review_card(tname, targs, session)
                    self.pending_interrupts[conversation_id] = {
                        "step": step,
                        "tool": tname,
                        "model_args": call.get("args", {}),
                        "normalized_args": targs,
                        "card": card,
                    }
                    log_trace(conversation_id, step, "interrupt", tool=tname, model_args=call.get("args", {}))
                    return {"status": "interrupt", "tool": tname, "card": card}

        log_trace(conversation_id, MAX_MODEL_CALLS, "finish", reason="model_call_limit_exceeded")
        return {"status": "fallback", "reply": "Для вирішення цього питання потрібна допомога спеціаліста. Звернення передано оператору."}

    def _resume_interrupt(self, conversation_id: str, session: Session, decision: Dict[str, Any]) -> Dict[str, Any]:
        pending = self.pending_interrupts.pop(conversation_id)
        step = pending["step"]
        tname = pending["tool"]
        dtype = decision.get("type")
        log_trace(conversation_id, step, "human_decision", tool=tname, decision=decision)

        if dtype == "reject":
            reason = decision.get("message", "Відхилено.")
            log_trace(conversation_id, step, "finish", reason="rejected_by_human")
            return {"status": "rejected", "reply": f"Запит на дію ({tname}) не було підтверджено ({reason}). Ви можете уточнити деталі або звернутися до оператора напряму."}

        exec_args = pending["normalized_args"]
        if dtype == "edit":
            exec_args = decision.get("edited_args", exec_args)

        if tname == "create_ticket":
            idem_key = f"{conversation_id}:step:{step}"
            res = self.tickets.create(
                idempotency_key=idem_key,
                customer_id=session.customer_id,
                subject=exec_args.get("subject", "Звернення клієнта"),
                summary=exec_args.get("summary", ""),
                route=session.route,
                urgency=session.urgency,
            )
            log_trace(conversation_id, step, "tool_result", tool=tname, model_args=pending["model_args"], executed_args=exec_args, status=res["status"])
            return {"status": "completed", "ticket": res, "reply": f"Тикет {res['ticket_id']} створено. Оператор розгляне його найближчим часом."}

        if tname == "change_plan":
            res = execute_change_plan(exec_args.get("plan_name", ""), session)
            log_trace(conversation_id, step, "tool_result", tool=tname, model_args=pending["model_args"], executed_args=exec_args, status=res["status"])
            if res["status"] == "changed":
                return {"status": "completed", "plan_result": res, "reply": f"Тариф успішно змінено на {res['new_plan'].upper()} ({res['price_uah']} грн/міс)."}
            return {"status": "error", "reply": "Не вдалося змінити тариф через некоректні параметри."}

        return {"status": "error", "reply": "Невідома дія."}
