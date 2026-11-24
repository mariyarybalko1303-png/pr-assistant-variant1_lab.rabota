from typing import Literal, Optional
from pydantic import BaseModel, Field

class ActionParams(BaseModel):
    """Параметри дії для категорії Б (Варіант 1)."""
    plan_name: Optional[str] = Field(
        default=None,
        description="Назва тарифу для change_plan (start, pro, business)"
    )
    period: Optional[str] = Field(
        default=None,
        description="Період для invoice у форматі YYYY-MM (наприклад, 2026-10)"
    )

class Routing(BaseModel):
    """Структурована класифікація звернення клієнта."""
    topic: Literal["A", "B", "V", "G", "D"] = Field(
        description="A: база знань; B: дії з акаунтом; V: податки/звіти; G: скарги; D: техзбої"
    )
    urgency: int = Field(
        ge=1,
        le=5,
        description="1: загальне питання, 5: блокуючий збій або терміновий податковий дедлайн"
    )
    language: str = Field(
        description="ISO 639-1 код мови звернення (наприклад, uk, en)"
    )
    has_pii: bool = Field(
        default=False,
        description="Чи містить звернення персональні або чутливі дані (РНОКПП, IBAN, паролі)"
    )
    action_intent: Optional[Literal["reset_password", "change_plan", "invoice"]] = Field(
        default=None,
        description="Намір для категорії B: reset_password, change_plan або invoice"
    )
    action_params: Optional[ActionParams] = Field(
        default=None,
        description="Параметри для відповідної дії"
    )
