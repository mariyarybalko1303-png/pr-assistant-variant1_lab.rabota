import os
import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

class RagAnswer(BaseModel):
    """Структурована відповідь RAG-системи."""
    has_answer: bool = Field(description="True, якщо в наданому контексті є пряма відповідь на питання, інакше False")
    answer: str = Field(description="Текст відповіді клієнту або повідомлення про відсутність інформації")
    citations: List[str] = Field(default_factory=list, description="Список chunk_id фрагментів, використаних для відповіді")

def generate_rag_response(query: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Генерація відповіді на основі знайдених фрагментів із верифікацією джерел кодом.
    """
    valid_chunk_ids = {c["chunk_id"] for c in retrieved_chunks}
    
    # Якщо пошук нічого не повернув
    if not retrieved_chunks:
        return {
            "has_answer": False,
            "answer": "На жаль, у базі знань немає інформації з цього приводу. Ваше питання передано оператору.",
            "citations": [],
            "verified_citations": []
        }

    # Формування ізольованого контексту
    context_blocks = []
    for c in retrieved_chunks:
        context_blocks.append(f"=== ДЖЕРЕЛО: {c['chunk_id']} (Назва: {c['title']}) ===\n{c['content']}")
    full_context = "\n\n".join(context_blocks)

    system_prompt = """Ти — помічник служби підтримки онлайн-бухгалтерії.
Твоє завдання — відповісти на питання клієнта ВИКЛЮЧНО на основі наданих нижче фрагментів бази знань.

ПРАВИЛА:
1. Якщо у фрагментах є точна інформація — встанови has_answer = True, сформулюй стислу ввічливу відповідь та вкажи chunk_id використаних джерел у списку citations.
2. Якщо у фрагментах недостатньо інформації або її немає — встанови has_answer = False, не вигадуй фактів і вкажи, що інформація відсутня.
3. Використовуй ТІЛЬКИ ті chunk_id, які явно вказані у заголовках джерел."""

    user_prompt = f"ФРАГМЕНТИ БАЗИ ЗНАНЬ:\n{full_context}\n\nЗАПИТАННЯ КЛІЄНТА:\n{query}"

    model_name = os.getenv("ASSISTANT_MODEL", "ollama:llama3.2")
    
    try:
        if model_name.startswith("google_genai:"):
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(
                model=model_name.split(":", 1)[1],
                google_api_key=os.getenv("GEMINI_API_KEY"),
                temperature=0.0
            )
        else:
            from langchain_ollama import ChatOllama
            llm = ChatOllama(
                model=model_name.replace("ollama:", ""),
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                temperature=0.0
            )
            
        structured_llm = llm.with_structured_output(RagAnswer)
        res: RagAnswer = structured_llm.invoke([("system", system_prompt), ("user", user_prompt)])
        
        # ДЕТЕРМІНОВАНА ВЕРИФІКАЦІЯ ЦИТАТ КОДОМ
        # Залишаємо лише ті chunk_id, які дійсно були передані в контексті
        verified_citations = [cid for cid in res.citations if cid in valid_chunk_ids]
        
        return {
            "has_answer": res.has_answer,
            "answer": res.answer,
            "citations": res.citations,
            "verified_citations": verified_citations,
            "hallucinated_citations": list(set(res.citations) - valid_chunk_ids)
        }
        
    except Exception as e:
        # Безпечний відкат (Fallback) при збої моделі
        return {
            "has_answer": False,
            "answer": "Виникла тимчасова помилка при обробці запиту. Передаємо звернення спеціалісту.",
            "citations": [],
            "verified_citations": [],
            "error": str(e)
        }
