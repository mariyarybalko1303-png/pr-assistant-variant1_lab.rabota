import os
import tomllib
from typing import Dict, Any

REQUIRED_FIELDS = (
    "release",
    "model",
    "fallback_model",
    "prompt_version",
    "tools_version",
    "kb_index",
    "embedding_model",
    "retrieval_mode",
    "retrieval_k",
    "agent_max_model_calls",
    "agent_max_search_calls",
    "max_input_chars",
    "max_client_requests_per_day",
    "max_client_tokens_per_day",
    "daily_budget_usd",
    "guardrails_version",
    "golden_set",
    "gate_report",
)

def load_manifest(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Маніфест не знайдено: {path}")
    with open(path, "rb") as f:
        data = tomllib.load(f)
    missing = [field for field in REQUIRED_FIELDS if field not in data or data[field] in ("", None)]
    if missing:
        raise ValueError(f"У маніфесті {path} відсутні обов'язкові поля: {', '.join(missing)}")
    if str(data["model"]).endswith("latest"):
        raise ValueError("Заборонено використовувати псевдонім 'latest' у полі model")
    return data

def get_active_manifest() -> Dict[str, Any]:
    rel = os.environ.get("RELEASE", "2026-12-08-pr6")
    return load_manifest(os.path.join("releases", f"{rel}.toml"))
