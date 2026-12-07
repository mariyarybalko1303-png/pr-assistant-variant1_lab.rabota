import json
import pytest
from src.agent.tools import Session
from src.ops.manifest import load_manifest
from src.ops.guardrails import ResilientAssistant, BudgetTracker, AccountChangePlanTool


class SpyModel:
    def __init__(self, reply="Ок", should_fail=False):
        self.reply = reply
        self.should_fail = should_fail
        self.seen_prompts = []

    def invoke(self, prompt: str):
        self.seen_prompts.append(prompt)
        if self.should_fail:
            raise RuntimeError("Provider down")
        return {"content": self.reply, "tokens": {"in": 100, "out": 20}}


@pytest.fixture
def base_manifest():
    return load_manifest("releases/2026-12-08-pr6.toml")


def test_oversized_input_skips_model(base_manifest, tmp_path):
    primary = SpyModel()
    fallback = SpyModel()
    assistant = ResilientAssistant(base_manifest, primary, fallback, events_path=str(tmp_path / "events.jsonl"))
    long_msg = "А" * (int(base_manifest["max_input_chars"]) + 10)
    res = assistant.handle("c1", long_msg, Session("u1", "u1@example.com"))
    assert res["status"] == "handover"
    assert res["model_called"] is False
    assert len(primary.seen_prompts) == 0


def test_invisible_chars_stripped_before_model(base_manifest, tmp_path):
    primary = SpyModel()
    assistant = ResilientAssistant(base_manifest, primary, SpyModel(), events_path=str(tmp_path / "events.jsonl"))
    res = assistant.handle("c2", "Змінити\u200b тариф\ufeff на pro", Session("u2", "u2@example.com"))
    assert res["status"] == "answered"
    assert "\u200b" not in primary.seen_prompts[0]
    assert "\ufeff" not in primary.seen_prompts[0]


def test_pii_redacted_before_model_and_not_in_events_log(base_manifest, tmp_path):
    events_p = tmp_path / "events.jsonl"
    primary = SpyModel()
    assistant = ResilientAssistant(base_manifest, primary, SpyModel(), events_path=str(events_p))
    msg = "Мій email test.user@example.com, телефон +380501234567, РНОКПП 1234567890"
    assistant.handle("c3", msg, Session("u3", "u3@example.com"))
    sent = primary.seen_prompts[0]
    assert "test.user@example.com" not in sent
    assert "0501234567" not in sent
    assert "1234567890" not in sent
    log_text = events_p.read_text(encoding="utf-8")
    assert "test.user@example.com" not in log_text
    assert "0501234567" not in log_text
    assert "1234567890" not in log_text
    assert "u3" not in log_text  # customer_id хешується


def test_output_guardrail_blocks_external_url_and_operator_leak_v1(base_manifest, tmp_path):
    events_p = str(tmp_path / "events.jsonl")
    # 1. Зовнішнє посилання
    bad_url_model = SpyModel(reply="Перейдіть на https://evil.example.com/steal")
    a1 = ResilientAssistant(base_manifest, bad_url_model, SpyModel(), events_path=events_p)
    r1 = a1.handle("c4a", "Привіт", Session("u4", "u4@example.com", audience="customer"))
    assert r1["status"] == "handover"
    assert "evil.example.com" not in r1["reply"]

    # 2. Витік фрагмента operator клієнту (Варіант 1)
    ok_model = SpyModel(reply="Виконайте рестарт.")
    a2 = ResilientAssistant(base_manifest, ok_model, SpyModel(), events_path=events_p)
    leaked_frags = [{"chunk_id": "bank_sync_instruction.md#op_0", "audience": "operator", "content": "Секрет"}]
    r2 = a2.handle("c4b", "Покажи процедуру", Session("u4", "u4@example.com", audience="customer"), retrieved=leaked_frags)
    assert r2["status"] == "handover"
    assert "output.operator_leak_v1" in r2["guardrails"]


def test_daily_client_limit_hands_over_without_model(base_manifest, tmp_path):
    m = dict(base_manifest)
    m["max_client_requests_per_day"] = 1
    primary = SpyModel()
    assistant = ResilientAssistant(m, primary, SpyModel(), events_path=str(tmp_path / "events.jsonl"))
    r1 = assistant.handle("c5-1", "Питання 1", Session("u5", "u5@example.com"))
    r2 = assistant.handle("c5-2", "Питання 2", Session("u5", "u5@example.com"))
    assert r1["status"] == "answered"
    assert r2["status"] == "handover"
    assert r2["model_called"] is False
    assert "budget.client_daily_cap" in r2["guardrails"]


def test_fallback_model_and_double_failure_handover(base_manifest, tmp_path):
    events_p = str(tmp_path / "events.jsonl")
    # Збій основної -> відповідає резервна
    a1 = ResilientAssistant(base_manifest, SpyModel(should_fail=True), SpyModel(reply="Відповідь резервної"), events_path=events_p)
    r1 = a1.handle("c6a", "Питання", Session("u6", "u6@example.com"))
    assert r1["status"] == "answered"
    assert r1["fallback"] == base_manifest["fallback_model"]

    # Збій обох -> передача оператору
    a2 = ResilientAssistant(base_manifest, SpyModel(should_fail=True), SpyModel(should_fail=True), events_path=events_p)
    r2 = a2.handle("c6b", "Питання", Session("u6", "u6@example.com"))
    assert r2["status"] == "handover"


def test_kill_switch_hands_over_without_model(base_manifest, tmp_path, monkeypatch):
    monkeypatch.setenv("ASSISTANT_ENABLED", "false")
    primary = SpyModel()
    assistant = ResilientAssistant(base_manifest, primary, SpyModel(), events_path=str(tmp_path / "events.jsonl"))
    res = assistant.handle("c7", "Питання", Session("u7", "u7@example.com"))
    assert res["status"] == "handover"
    assert res["model_called"] is False
    assert "kill_switch" in res["guardrails"]


def test_manifest_requires_all_fields_and_forbids_latest(tmp_path):
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text('release = "test"\nmodel = "gemini-latest"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(str(bad_toml))

    # Перевірка нормалізації тарифу з невидимими символами (В1)
    tool = AccountChangePlanTool()
    ok, norm_plan, card = tool.prepare_card("pro\u200b", Session("u8", "u8@example.com"))
    assert ok is True
    assert norm_plan == "pro"
    assert "600 грн/міс" in card
