import os
import time
import json
from datetime import datetime
from dotenv import load_dotenv
from src.schemas import Routing
from src.router import route_ticket

load_dotenv()

MODEL_NAME = os.getenv("ASSISTANT_MODEL", "ollama:llama3.2")
TIMEOUT = int(os.getenv("ASSISTANT_TIMEOUT", "30"))
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LOG_FILE = "calls.jsonl"

def get_llm():
    """Ініціалізація LLM-провайдера згідно з конфігурацією .env."""
    if MODEL_NAME.startswith("google_genai:"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        actual_model = MODEL_NAME.split(":", 1)[1]
        api_key = os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(
            model=actual_model,
            google_api_key=api_key,
            temperature=0.0,
            timeout=TIMEOUT
        )
    else:
        from langchain_ollama import ChatOllama
        actual_model = MODEL_NAME.replace("ollama:", "")
        return ChatOllama(
            model=actual_model,
            base_url=OLLAMA_URL,
            temperature=0.0,
            timeout=TIMEOUT
        )

def log_call(latency_ms: float, status: str, tokens_in: int = 0, tokens_out: int = 0):
    """Безпечне журналювання метаданих без збереження PII."""
    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "latency_ms": round(latency_ms, 2),
        "status": status,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "model": MODEL_NAME
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

def process_ticket(user_message: str, system_prompt: str) -> dict:
    """Головна функція обробки повідомлення клієнта з fallback-захистом."""
    start_time = time.time()
    try:
        llm = get_llm()
        structured_llm = llm.with_structured_output(Routing)
        
        # Формування повідомлень
        messages = [
            ("system", system_prompt),
            ("user", user_message)
        ]
        
        classification: Routing = structured_llm.invoke(messages)
        latency = (time.time() - start_time) * 1000
        
        # Логуємо успішний виклик
        log_call(latency_ms=latency, status="success")
        
        # Маршрутизація кодом
        decision = route_ticket(classification)
        decision["classification"] = classification.model_dump()
        return decision
        
    except Exception as e:
        latency = (time.time() - start_time) * 1000
        log_call(latency_ms=latency, status=f"error: {type(e).__name__}")
        
        # Fallback на оператора відповідно до лекції 2
        return {
            "action": "fallback_human",
            "status": "system_error",
            "reply": "[Службове повідомлення] Сервіс тимчасово недоступний. Ваше звернення негайно передано оператору-людині.",
            "error_details": str(e)
        }
