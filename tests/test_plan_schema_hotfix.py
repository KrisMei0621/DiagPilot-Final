"""Offline regression tests for model-compatible and locally strict diagnosis schemas."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from diagpilot import agent_plan, llm
from diagpilot.parser import load_log
from tests.test_agent import GOOD_DIAGNOSIS, fake_client, tool_call

LOGS = Path(__file__).resolve().parents[1] / "data" / "logs"


def test_submit_tool_omits_conditionals_but_local_schema_stays_strict():
    tool_schema = llm.tool_specs()[-1]["function"]["parameters"]
    for unsupported in ("allOf", "if", "then", "else"):
        assert unsupported not in json.dumps(tool_schema)
        assert unsupported in json.dumps(llm.DIAGNOSIS_SCHEMA)

    stats = llm.new_stats()
    invalid = {**GOOD_DIAGNOSIS, "category": "normal", "subtype": "stuck"}
    diagnosis, error = llm.check_submission(invalid, stats)
    assert diagnosis is None and error
    assert stats["invalid_submits"] == 1
    assert stats["submit_errors"]


def test_fake_plan_request_contains_only_compatible_submit_schema():
    requests = []
    replies = [
        {"tool_calls": [tool_call("submit_plan", {"steps": [
            {"tool": "parse_logs", "args": {}, "reason": "overview"}
        ]})]},
        {"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, "submit")]},
    ]
    output = agent_plan.diagnose(
        load_log(LOGS / "overheat_01.jsonl"), fake_client(replies, requests))

    assert output["stopped_reason"] == "submitted"
    submit_tool = next(tool["function"] for tool in requests[1]["tools"]
                       if tool["function"]["name"] == "submit_diagnosis")
    serialized = json.dumps(submit_tool["parameters"])
    assert all(keyword not in serialized for keyword in ("allOf", "if", "then", "else"))


def test_plan_api_error_records_only_safe_schema_metadata():
    class APIError(Exception):
        status_code = 400
        code = "invalid_function_parameters"
        body = {"error": {"code": code, "message": "PRIVATE LOG CONTENT and request details"}}

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: (_ for _ in ()).throw(APIError("PRIVATE REQUEST")))))
    result = agent_plan.diagnose(load_log(LOGS / "overheat_01.jsonl"), client)

    assert result["stopped_reason"] == "api_error"
    assert result["stats"]["failure_type"] == "tool_schema_rejected"
    assert result["stats"]["api_error"]["error_code"] == "invalid_function_parameters"
    serialized = json.dumps(result["stats"]["api_error"])
    assert "PRIVATE" not in serialized
    assert "message" not in result["stats"]["api_error"]


def test_invalid_diagnoses_are_distinguished_from_plain_model_call_exhaustion():
    invalid = {**GOOD_DIAGNOSIS, "category": "normal", "subtype": "stuck"}
    replies = [
        {"tool_calls": [tool_call("submit_plan", {"steps": [
            {"tool": "parse_logs", "args": {}, "reason": "overview"}
        ]})]},
        {"tool_calls": [tool_call("submit_diagnosis", invalid, "invalid-submit")]},
        *[{"content": "continue"} for _ in range(llm.MAX_TOOL_CALLS + 2)],
    ]
    output = agent_plan.diagnose(load_log(LOGS / "normal_01.jsonl"), fake_client(replies, []))

    assert output["stopped_reason"] == "model_call_limit"
    assert output["stats"]["failure_type"] == "invalid_diagnosis_schema"
    assert output["stats"]["invalid_submits"] == 1
    assert output["stats"]["submit_errors"]


def test_server_failure_log_contains_only_bounded_metadata(monkeypatch, caplog):
    import streamlit_app

    messages = []
    monkeypatch.setattr(streamlit_app, "st", SimpleNamespace(error=messages.append))
    result = {"stopped_reason": "api_error", "stats": {
        "failure_type": "tool_schema_rejected", "invalid_submits": 0,
        "api_error": {"failure_type": "tool_schema_rejected", "error_type": "APIError",
                      "http_status": 400, "error_code": "invalid_function_parameters",
                      "message": "MUST NOT LOG THIS"},
    }}

    with caplog.at_level(logging.WARNING, logger=streamlit_app.__name__):
        streamlit_app.report_diagnosis_failure(result)

    assert "tool_schema_rejected" in caplog.text
    assert "invalid_function_parameters" in caplog.text
    assert "MUST NOT LOG THIS" not in caplog.text
    assert messages and "No diagnosis" in messages[0]
