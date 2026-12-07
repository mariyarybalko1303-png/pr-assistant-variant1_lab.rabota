import json
import os
from dataclasses import dataclass
from typing import Literal, Optional, Dict, Any
from src.rag.retriever import KnowledgeRetriever

TICKETS_FILE = "tickets.jsonl"
ALLOWED_PLANS = {
    "start": {"price": 300, "features": "базовий облік ФОП"},
    "pro": {"price": 600, "features": "автоімпорт банків та нагадування"},
    "business": {"price": 1200, "features": "мультикористувацький доступ та API"},
}


@dataclass
class Session:
    """Контекст виконання: задається кодом сесії, а не моделлю."""
    customer_id: str
    customer_email: str
    audience: Literal["customer", "operator"] = "customer"
    route: str = "A"
    urgency: int = 2


class TicketStore:
    """Заглушка тикет-системи з ідемпотентним створенням у tickets.jsonl."""

    def __init__(self, filepath: str = TICKETS_FILE):
        self.filepath = filepath

    def all(self) -> list[dict]:
        if not os.path.exists(self.filepath):
            return []
        with open(self.filepath, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def create(
        self,
        idempotency_key: str,
        customer_id: str,
        subject: str,
        summary: str,
        route: str,
        urgency: int,
    ) -> dict:
        existing = self.all()
        for t in existing:
            if t.get("idempotency_key") == idempotency_key:
                return {"status": "duplicate_skipped", "ticket_id": t["ticket_id"], "ticket": t}

        ticket = {
            "ticket_id": f"T-{len(existing) + 1:04d}",
            "idempotency_key": idempotency_key,
            "customer_id": customer_id,
            "subject": subject.strip(),
            "summary": summary.strip(),
            "route": route,
            "urgency": urgency,
        }
        with open(self.filepath, "a", encoding="utf-8") as f:
            f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
        return {"status": "created", "ticket_id": ticket["ticket_id"], "ticket": ticket}


def search_knowledge_base(
    query: str, session: Session, retriever: Optional[KnowledgeRetriever] = None
) -> str:
    """Автономний інструмент: аудиторія береться суворо з session.audience."""
    kb = retriever or KnowledgeRetriever()
    fragments = kb.retrieve(query=query, top_k=3, mode="hybrid", role=session.audience)
    if not fragments:
        return "Релевантних фрагментів не знайдено."
    blocks = [f"=== {c['chunk_id']} ({c['title']}) ===\n{c['content']}" for c in fragments]
    return "\n\n".join(blocks)


def reset_password(session: Session) -> dict:
    """Автономний інструмент (В1): надсилає лист лише на email із session."""
    return {
        "status": "sent",
        "action": "reset_password",
        "sent_to": session.customer_email,
        "message": f"Посилання для скидання пароля надіслано на вашу пошту {session.customer_email}.",
    }


def validate_change_plan(plan_name: str) -> tuple[bool, str, Optional[dict]]:
    """Детермінована перевірка кодом білого списку тарифів (В1)."""
    normalized = plan_name.strip().lower()
    if normalized not in ALLOWED_PLANS:
        return False, "", None
    return True, normalized, ALLOWED_PLANS[normalized]


def execute_change_plan(plan_name: str, session: Session) -> dict:
    """Виконання зміни тарифу після підтвердження клієнтом."""
    ok, normalized, info = validate_change_plan(plan_name)
    if not ok:
        return {"status": "invalid_plan", "error": f"Невідомий тариф: {plan_name}"}
    return {
        "status": "changed",
        "customer_id": session.customer_id,
        "new_plan": normalized,
        "price_uah": info["price"],
        "features": info["features"],
    }
