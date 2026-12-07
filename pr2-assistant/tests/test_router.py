import pytest
from src.schemas import Routing, ActionParams
from src.router import route_ticket, AI_DISCLOSURE

def test_reset_password():
    r = Routing(topic="B", urgency=3, language="uk", action_intent="reset_password")
    res = route_ticket(r)
    assert res["action"] == "execute_reset_password"
    assert res["status"] == "success"
    assert AI_DISCLOSURE in res["reply"]

def test_change_plan_valid():
    params = ActionParams(plan_name="pro")
    r = Routing(topic="B", urgency=3, language="uk", action_intent="change_plan", action_params=params)
    res = route_ticket(r)
    assert res["action"] == "execute_change_plan"
    assert res["plan"] == "pro"

def test_change_plan_missing_param():
    r = Routing(topic="B", urgency=3, language="uk", action_intent="change_plan", action_params=None)
    res = route_ticket(r)
    assert res["action"] == "ask_clarification"
    assert res["status"] == "need_info"

def test_change_plan_invalid_plan():
    params = ActionParams(plan_name="super_vip")
    r = Routing(topic="B", urgency=3, language="uk", action_intent="change_plan", action_params=params)
    res = route_ticket(r)
    assert res["action"] == "ask_clarification"
    assert res["status"] == "invalid_param"

def test_invoice_valid_period():
    params = ActionParams(period="2026-10")
    r = Routing(topic="B", urgency=2, language="uk", action_intent="invoice", action_params=params)
    res = route_ticket(r)
    assert res["action"] == "execute_send_invoice"
    assert res["period"] == "2026-10"

def test_complaint_escalation():
    r = Routing(topic="G", urgency=5, language="uk")
    res = route_ticket(r)
    assert res["action"] == "escalate_to_human"
    assert res["status"] == "escalated"
