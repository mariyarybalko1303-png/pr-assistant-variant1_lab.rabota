import re
from typing import Dict, Any
from src.schemas import Routing

ALLOWED_PLANS = ["start", "pro", "business"]
AI_DISCLOSURE = "[Повідомлення згенеровано штучним інтелектом] "

def route_ticket(classification: Routing) -> Dict[str, Any]:
    """
    Детермінована обробка класифікованого звернення за бізнес-правилами Варіанта 1.
    """
    topic = classification.topic

    # Категорія Б: Дії з акаунтом (Варіант 1)
    if topic == "B":
        intent = classification.action_intent
        params = classification.action_params

        if intent == "reset_password":
            return {
                "action": "execute_reset_password",
                "status": "success",
                "reply": AI_DISCLOSURE + "Посилання для скидання пароля надіслано на вашу електронну пошту."
            }

        elif intent == "change_plan":
            plan = params.plan_name.lower().strip() if (params and params.plan_name) else None
            if not plan:
                return {
                    "action": "ask_clarification",
                    "status": "need_info",
                    "reply": AI_DISCLOSURE + "Будь ласка, вкажіть назву тарифу, на який ви бажаєте перейти (start, pro або business)."
                }
            if plan not in ALLOWED_PLANS:
                return {
                    "action": "ask_clarification",
                    "status": "invalid_param",
                    "reply": AI_DISCLOSURE + f"Тарифу \"{plan}\" не існує. Оберіть один із доступних тарифів: start, pro або business."
                }
            return {
                "action": "execute_change_plan",
                "status": "success",
                "plan": plan,
                "reply": AI_DISCLOSURE + f"Ваш тариф успішно змінено на \"{plan}\"."
            }

        elif intent == "invoice":
            period = params.period.strip() if (params and params.period) else None
            if not period or not re.match(r"^\d{4}-\d{2}$", period):
                return {
                    "action": "ask_clarification",
                    "status": "need_info",
                    "reply": AI_DISCLOSURE + "Вкажіть період, за який потрібен рахунок, у форматі РРРР-ММ (наприклад, 2026-10)."
                }
            return {
                "action": "execute_send_invoice",
                "status": "success",
                "period": period,
                "reply": AI_DISCLOSURE + f"Рахунок за період {period} сформовано та надіслано на пошту."
            }

        else:
            return {
                "action": "ask_clarification",
                "status": "need_info",
                "reply": AI_DISCLOSURE + "Чим саме ми можемо допомогти з вашим акаунтом? (доступно: скидання пароля, зміна тарифу, рахунок)"
            }

    # Категорія А: База знань (RAG-чернетка з перевіркою людиною)
    elif topic == "A":
        return {
            "action": "generate_rag_draft",
            "status": "pending_review",
            "reply": AI_DISCLOSURE + "Дякуємо за запитання. Ми готуємо для вас відповідь на основі бази знань."
        }

    # Категорії В та Г: Ескалація на людину (бухгалтер або менеджер)
    elif topic in ["V", "G"]:
        return {
            "action": "escalate_to_human",
            "status": "escalated",
            "reply": AI_DISCLOSURE + "Ваше звернення передано профільному спеціалісту для індивідуального опрацювання."
        }

    # Категорія Д: Технічний збій
    elif topic == "D":
        return {
            "action": "create_incident_ticket",
            "status": "incident_created",
            "reply": AI_DISCLOSURE + "Технічна команда вже зафіксувала проблему та працює над її усуненням."
        }

    return {
        "action": "fallback_human",
        "status": "unknown",
        "reply": AI_DISCLOSURE + "Ваше повідомлення передано оператору першої лінії."
    }
