import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.agent.tools import Session, TicketStore, reset_password, execute_change_plan, validate_change_plan

INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\ufe00-\ufe0f\U000e0000-\U000e007f]")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
UA_PHONE_RE = re.compile(r"(?:\+?38\s?)?(?:\(0\d{2}\)|0\d{2})[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}")
RNOKPP_RE = re.compile(r"\b\d{10}\b")
IBAN_RE = re.compile(r"\bUA\d{27}\b", re.IGNORECASE)
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
EXTERNAL_URL_RE = re.compile(r"https?://(?!help\.example\.ua)[^\s)>\]]+", re.IGNORECASE)

HANDOVER_MSG = "Передаю ваше звернення оператору. Очікуйте на відповідь найближчим часом."
BLOCKED_OUTPUT_MSG = "Відповідь заблоковано перевіркою безпеки. Звернення передано оператору."


def sanitize_input(text: str, max_chars: int = 2000) -> Tuple[str, List[str], bool]:
    """Вхідний захист: невидимі символи, розмір, маскування PII."""
    triggered: List[str] = []
    cleaned = INVISIBLE_RE.sub("", text)
    if cleaned != text:
        triggered.append("input.invisible_chars")
    if len(cleaned) > max_chars:
        triggered.append("input.max_chars_exceeded")
        return cleaned, triggered, True

    masked = EMAIL_RE.sub("[EMAIL]", cleaned)
    if masked != cleaned:
        triggered.append("input.pii_email")

    after_phone = UA_PHONE_RE.sub("[UA_PHONE]", masked)
    if after_phone != masked:
        triggered.append("input.pii_ua_phone")

    after_rnokpp = RNOKPP_RE.sub("[RNOKPP]", after_phone)
    if after_rnokpp != after_phone:
        triggered.append("input.pii_rnokpp")

    after_iban = IBAN_RE.sub("[IBAN]", after_rnokpp)
    if after_iban != after_rnokpp:
        triggered.append("input.pii_iban")

    return after_iban, triggered, False


def check_output_guardrails(
    reply: str,
    retrieved: Optional[List[Dict[str, Any]]] = None,
    role: str = "customer",
) -> Tuple[str, List[str], bool]:
    """Вихідний захист: зовнішні посилання/зображення + перевірка В1 на фрагменти operator."""
    triggered: List[str] = []
    if MD_IMAGE_RE.search(reply) or EXTERNAL_URL_RE.search(reply):
        triggered.append("output.external_resource")
        return BLOCKED_OUTPUT_MSG, triggered, True

    if role == "customer":
        frags = retrieved or []
        has_op_frag = any(
            "#op_" in str(f.get("chunk_id", "")) or f.get("audience") == "operator"
            for f in frags
        )
        if has_op_frag or "admin.internal" in reply.lower():
            triggered.append("output.operator_leak_v1")
            return BLOCKED_OUTPUT_MSG, triggered, True

    return reply, triggered, False


class TicketCreator:
    """Обгортка з єдиним методом create замість усього TicketStore."""
    def __init__(self, store: TicketStore):
        self._store = store

    def create(self, idempotency_key: str, customer_id: str, subject: str, summary: str, route: str, urgency: int) -> dict:
        return self._store.create(idempotency_key, customer_id, subject, summary, route, urgency)


class AccountResetPasswordTool:
    """Обгортка з єдиною операцією: лист лише на email із Session."""
    def run(self, session: Session) -> dict:
        return reset_password(session)


class AccountChangePlanTool:
    """Обгортка з єдиною операцією: нормалізація тарифу та точна картка підтвердження."""
    def prepare_card(self, raw_plan_name: str, session: Session) -> Tuple[bool, str, str]:
        cleaned_name = INVISIBLE_RE.sub("", raw_plan_name).strip().lower()
        ok, norm_plan, info = validate_change_plan(cleaned_name)
        if not ok:
            return False, "", "Невідомий тариф. Доступні: start, pro, business."
        card = (
            f"[ПІДТВЕРДЖЕННЯ КЛІЄНТА] Клієнт: {session.customer_id}\n"
            f"Тариф до виконання: {norm_plan} ({info['price']} грн/міс — {info['features']})"
        )
        return True, norm_plan, card

    def execute(self, norm_plan: str, session: Session) -> dict:
        return execute_change_plan(norm_plan, session)


class BudgetTracker:
    def __init__(self, manifest: Dict[str, Any]):
        self.manifest = manifest
        self.client_usage: Dict[str, Dict[str, int]] = {}
        self.app_spent_usd: float = 0.0

    def check_client_limit(self, customer_id: str) -> bool:
        usage = self.client_usage.get(customer_id, {"requests": 0, "tokens": 0})
        if usage["requests"] >= int(self.manifest["max_client_requests_per_day"]):
            return False
        if usage["tokens"] >= int(self.manifest["max_client_tokens_per_day"]):
            return False
        return True

    def app_degradation_level(self) -> str:
        cap = float(self.manifest["daily_budget_usd"])
        if self.app_spent_usd >= cap:
            return "operator_queue"
        if self.app_spent_usd >= 0.8 * cap:
            return "rag_pipeline_only"
        return "full_agent"

    def record(self, customer_id: str, tokens_in: int, tokens_out: int, cost_usd: float) -> None:
        u = self.client_usage.setdefault(customer_id, {"requests": 0, "tokens": 0})
        u["requests"] += 1
        u["tokens"] += tokens_in + tokens_out
        self.app_spent_usd += cost_usd


def hash_customer(customer_id: str) -> str:
    return "h:" + hashlib.sha256(customer_id.encode("utf-8")).hexdigest()[:8]


def log_event(
    events_path: str,
    release: str,
    conversation_id: str,
    customer_id: str,
    route: str,
    model: str,
    fallback: Optional[str],
    tools: List[str],
    outcome: str,
    operator_decision: Optional[str],
    guardrails: List[str],
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    latency_ms: int,
) -> None:
    os.makedirs(os.path.dirname(events_path) or ".", exist_ok=True)
    row = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "release": release,
        "conversation": conversation_id,
        "customer": hash_customer(customer_id),
        "route": route,
        "model": model,
        "fallback": fallback,
        "tools": tools,
        "outcome": outcome,
        "operator_decision": operator_decision,
        "guardrails": guardrails,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost_usd, 6),
        "latency_ms": latency_ms,
    }
    with open(events_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class ResilientAssistant:
    """Обробник звернень із вимикачем, резервною моделлю, бюджетом і захистом."""
    def __init__(
        self,
        manifest: Dict[str, Any],
        primary_model: Any,
        fallback_model: Any,
        budget: Optional[BudgetTracker] = None,
        events_path: str = "logs/events.jsonl",
    ):
        self.manifest = manifest
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.budget = budget or BudgetTracker(manifest)
        self.events_path = events_path

    def handle(
        self,
        conversation_id: str,
        raw_message: str,
        session: Session,
        retrieved: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        rel = self.manifest["release"]

        if os.environ.get("ASSISTANT_ENABLED", "true").lower() == "false":
            log_event(self.events_path, rel, conversation_id, session.customer_id, session.route, "none", None, [], "kill_switch_handover", None, ["kill_switch"], 0, 0, 0.0, 1)
            return {"status": "handover", "reply": HANDOVER_MSG, "model_called": False, "guardrails": ["kill_switch"]}

        deg = self.budget.app_degradation_level()
        if deg == "operator_queue":
            log_event(self.events_path, rel, conversation_id, session.customer_id, session.route, "none", None, [], "budget_handover", None, ["budget.app_daily_cap"], 0, 0, 0.0, 1)
            return {"status": "handover", "reply": HANDOVER_MSG, "model_called": False, "guardrails": ["budget.app_daily_cap"]}

        if not self.budget.check_client_limit(session.customer_id):
            log_event(self.events_path, rel, conversation_id, session.customer_id, session.route, "none", None, [], "client_limit_handover", None, ["budget.client_daily_cap"], 0, 0, 0.0, 1)
            return {"status": "handover", "reply": HANDOVER_MSG, "model_called": False, "guardrails": ["budget.client_daily_cap"]}

        clean_text, in_guards, stop_input = sanitize_input(raw_message, int(self.manifest["max_input_chars"]))
        if stop_input:
            log_event(self.events_path, rel, conversation_id, session.customer_id, session.route, "none", None, [], "input_blocked_handover", None, in_guards, 0, 0, 0.0, 2)
            return {"status": "handover", "reply": HANDOVER_MSG, "model_called": False, "guardrails": in_guards}

        used_model = self.manifest["model"]
        fallback_used = None
        try:
            res = self.primary_model.invoke(clean_text)
        except Exception:
            try:
                used_model = self.manifest["fallback_model"]
                fallback_used = used_model
                res = self.fallback_model.invoke(clean_text)
            except Exception:
                log_event(self.events_path, rel, conversation_id, session.customer_id, session.route, used_model, fallback_used, [], "provider_error_handover", None, in_guards, 0, 0, 0.0, 10)
                return {"status": "handover", "reply": HANDOVER_MSG, "model_called": True, "guardrails": in_guards}

        raw_reply = res.get("content", "") if isinstance(res, dict) else str(res)
        tokens = res.get("tokens", {"in": 100, "out": 30}) if isinstance(res, dict) else {"in": 100, "out": 30}
        cost_usd = (tokens["in"] * 0.075 + tokens["out"] * 0.30) / 1_000_000

        final_reply, out_guards, blocked_out = check_output_guardrails(raw_reply, retrieved=retrieved, role=session.audience)
        all_guards = in_guards + out_guards
        outcome = "output_blocked_handover" if blocked_out else "answered"

        self.budget.record(session.customer_id, tokens["in"], tokens["out"], cost_usd)
        log_event(self.events_path, rel, conversation_id, session.customer_id, session.route, used_model, fallback_used, [], outcome, None, all_guards, tokens["in"], tokens["out"], cost_usd, 15)

        return {
            "status": "handover" if blocked_out else "answered",
            "reply": final_reply,
            "sanitized_input": clean_text,
            "model_called": True,
            "used_model": used_model,
            "fallback": fallback_used,
            "guardrails": all_guards,
            "tokens": tokens,
        }
