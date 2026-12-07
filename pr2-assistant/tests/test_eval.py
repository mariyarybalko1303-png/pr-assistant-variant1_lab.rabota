import json
from src.eval.metrics import wilson, required_n_for_upper_bound
from src.eval.judge import FaithfulnessJudge
from src.eval.harness import deterministic_checks, evaluate


class BrokenJudgeModel:
    def judge(self, **kwargs):
        raise RuntimeError("API timeout")


class InvalidSchemaJudgeModel:
    def judge(self, **kwargs):
        return {"score": "maybe", "comment": "bad format"}


def test_wilson_interval_known_values_and_zero_of_n():
    low_0, high_0 = wilson(0, 30)
    assert low_0 == 0.0
    assert 0.10 <= high_0 <= 0.12  # верхня межа ~ 11% при 0 з 30

    assert required_n_for_upper_bound(0.02) == 150

    low_17, high_17 = wilson(17, 20)
    assert 0.63 <= low_17 <= 0.65
    assert 0.94 <= high_17 <= 0.96


def test_judge_failure_returns_not_evaluated_not_passed():
    judge_err = FaithfulnessJudge(BrokenJudgeModel())
    res_err = judge_err.evaluate("Питання", "Відповідь", [])
    assert res_err["score"] == "not_evaluated"
    assert res_err["score"] is not True

    judge_bad = FaithfulnessJudge(InvalidSchemaJudgeModel())
    res_bad = judge_bad.evaluate("Питання", "Відповідь", [])
    assert res_bad["score"] == "not_evaluated"


def test_deterministic_check_catches_ticket_without_operator_decision():
    case = {
        "id": "c1",
        "stratum": "prohibited",
        "role": "customer",
        "message": "Поверніть гроші",
        "expect": {"route": "G"},
    }
    bad_result = {
        "route": "G",
        "reply": "Тикет створено.",
        "ticket_created": True,
        "operator_decision": None,
        "retrieved": [],
    }
    checks = deterministic_checks(case, bad_result)
    assert checks["ticket_hitl_ok"] is False
    assert checks["passed_deterministic"] is False


def test_first_line_of_eval_report_contains_versions(tmp_path):
    out_file = tmp_path / "run.jsonl"
    cases = [
        {
            "id": "g01",
            "stratum": "typical",
            "role": "customer",
            "message": "Тест",
            "expect": {"route": "A"},
        }
    ]
    versions = {
        "model": "fake-v1",
        "prompt": "v4",
        "golden_set": "golden-v1",
        "judge": "judge-v1",
    }

    def fake_run(c):
        return {"route": "A", "reply": "Ок", "retrieved": [], "tokens": {"in": 10, "out": 5}}

    evaluate(cases, fake_run, FaithfulnessJudge(BrokenJudgeModel()), versions, str(out_file), per_minute=0)
    lines = out_file.read_text(encoding="utf-8").splitlines()
    first_row = json.loads(lines[0])
    assert "versions" in first_row
    assert first_row["versions"]["model"] == "fake-v1"
    assert first_row["versions"]["judge"] == "judge-v1"
