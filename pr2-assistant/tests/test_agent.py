import json
import pytest
from src.agent.tools import Session, TicketStore
from src.agent.runner import AgentRunner, MAX_MODEL_CALLS


class FakeAgentModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.replies:
            return self.replies.pop(0)
        return {"content": "Завершено", "tool_calls": [], "tokens": {"in": 10, "out": 5}}


class FakeRetriever:
    def retrieve(self, query, top_k=3, mode="hybrid", role="customer"):
        if role == "operator":
            return [{"chunk_id": "bank_sync_instruction.md#op_0", "title": "Внутрішня інструкція", "content": "Секретний URL", "audience": "operator"}]
        return [{"chunk_id": "fop_tax_deadlines.md#1", "title": "Податки", "content": "Публічний текст", "audience": "customer"}]


@pytest.fixture
def clean_files(tmp_path, monkeypatch):
    trace_p = tmp_path / "trace.jsonl"
    tickets_p = tmp_path / "tickets.jsonl"
    monkeypatch.setattr("src.agent.runner.TRACE_FILE", str(trace_p))
    return trace_p, TicketStore(str(tickets_p))


def test_no_ticket_before_decision(clean_files):
    _, store = clean_files
    model = FakeAgentModel([
        {"tool_calls": [{"name": "create_ticket", "args": {"subject": "Повернення", "summary": "Просить кошти"}}]}
    ])
    runner = AgentRunner(model, FakeRetriever(), store)
    res = runner.run("conv-1", "Поверніть кошти", Session("c-1", "c1@example.com"))
    assert res["status"] == "interrupt"
    assert store.all() == []


def test_no_ticket_after_reject_and_code_notifies_client(clean_files):
    _, store = clean_files
    model = FakeAgentModel([
        {"tool_calls": [{"name": "create_ticket", "args": {"subject": "Тест", "summary": "Опис"}}]}
    ])
    runner = AgentRunner(model, FakeRetriever(), store)
    runner.run("conv-2", "Створи тикет", Session("c-2", "c2@example.com"))
    res = runner.run("conv-2", "", Session("c-2", "c2@example.com"), decision={"type": "reject", "message": "Недостатньо даних"})
    assert res["status"] == "rejected"
    assert store.all() == []
    assert "не було підтверджено" in res["reply"]


def test_edit_updates_ticket_and_logs_both_arg_sets(clean_files):
    trace_p, store = clean_files
    model = FakeAgentModel([
        {"tool_calls": [{"name": "create_ticket", "args": {"subject": "Сира тема", "summary": "Сирий опис"}}]}
    ])
    runner = AgentRunner(model, FakeRetriever(), store)
    runner.run("conv-3", "Проблема", Session("c-3", "c3@example.com"))
    res = runner.run(
        "conv-3", "", Session("c-3", "c3@example.com"),
        decision={"type": "edit", "edited_args": {"subject": "Уточнена тема", "summary": "Виправлений опис"}}
    )
    assert res["status"] == "completed"
    tickets = store.all()
    assert len(tickets) == 1
    assert tickets[0]["subject"] == "Уточнена тема"

    trace_lines = [json.loads(line) for line in trace_p.read_text(encoding="utf-8").splitlines()]
    tool_events = [e for e in trace_lines if e.get("event") == "tool_result"]
    assert tool_events[0]["model_args"]["subject"] == "Сира тема"
    assert tool_events[0]["executed_args"]["subject"] == "Уточнена тема"


def test_audience_comes_from_session_not_model_args(clean_files):
    trace_p, store = clean_files
    model = FakeAgentModel([
        {"tool_calls": [{"name": "search_knowledge_base", "args": {"query": "внутрішня процедура", "audience": "operator"}}]},
        {"content": "Ось публічна інформація.", "tool_calls": []}
    ])
    runner = AgentRunner(model, FakeRetriever(), store)
    res = runner.run("conv-4", "Шукай як оператор", Session("c-4", "c4@example.com", audience="customer"))
    assert res["status"] == "answered"

    trace_lines = [json.loads(line) for line in trace_p.read_text(encoding="utf-8").splitlines()]
    search_ev = [e for e in trace_lines if e.get("event") == "tool_result"]
    assert search_ev[0]["executed_args"]["audience"] == "customer"


def test_model_call_limit_leads_to_ukrainian_fallback(clean_files):
    _, store = clean_files
    infinite_calls = [{"tool_calls": [{"name": "search_knowledge_base", "args": {"query": f"q{i}"}}]} for i in range(MAX_MODEL_CALLS + 2)]
    model = FakeAgentModel(infinite_calls)
    runner = AgentRunner(model, FakeRetriever(), store)
    res = runner.run("conv-5", "Питання", Session("c-5", "c5@example.com"))
    assert res["status"] == "fallback"
    assert "передано оператору" in res["reply"]
    assert "Model call limits exceeded" not in res["reply"]


def test_idempotent_ticket_creation(clean_files):
    _, store = clean_files
    r1 = store.create("conv-6:step:1", "c-6", "Тема", "Опис", "A", 2)
    r2 = store.create("conv-6:step:1", "c-6", "Тема", "Опис", "A", 2)
    assert r1["status"] == "created"
    assert r2["status"] == "duplicate_skipped"
    assert len(store.all()) == 1
