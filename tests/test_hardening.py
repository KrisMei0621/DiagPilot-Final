"""Offline regression tests for final hardening changes."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from diagpilot import agent_plan, agent_react, baseline, followup, llm
from diagpilot.evaluate import check_evidence
from diagpilot.parser import LogTooLargeError, load_log
from tests.test_agent import GOOD_DIAGNOSIS, fake_client, tool_call
import streamlit_app

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "data" / "logs"


@pytest.mark.parametrize("category,subtype,valid", [
    ("sensor_fault", "dropout", True),
    ("sensor_fault", "stuck", True),
    ("normal", None, True),
    ("overheating", None, True),
    ("unexpected_reset", None, True),
    ("insufficient_evidence", None, True),
    ("normal", "stuck", False),
    ("overheating", "dropout", False),
    ("sensor_fault", None, False),
])
def test_diagnosis_schema_subtype_combinations(category, subtype, valid):
    payload = {**GOOD_DIAGNOSIS, "category": category, "subtype": subtype}
    assert llm.DIAGNOSIS_VALIDATOR.is_valid(payload) is valid


def test_parser_accepts_boundary_and_rejects_next_line(tmp_path, monkeypatch):
    sample = next(line for line in (LOGS / "normal_01.jsonl").read_text().splitlines()
                  if json.loads(line).get("type") == "sample")
    monkeypatch.setattr("diagpilot.parser.MAX_LINES", 3)
    boundary = tmp_path / "boundary.jsonl"
    boundary.write_text("\n".join([sample, sample, sample]), encoding="utf-8")
    assert len(load_log(boundary).samples) == 1
    too_many = tmp_path / "too-many.jsonl"
    too_many.write_text("\n".join([sample, sample, sample, sample]), encoding="utf-8")
    with pytest.raises(LogTooLargeError):
        load_log(too_many)


def test_empty_and_invalid_jsonl_have_no_valid_records(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text("{broken\nnot json\n", encoding="utf-8")
    assert load_log(empty).samples == []
    assert load_log(invalid).samples == [] and len(load_log(invalid).skipped) == 2


@pytest.mark.parametrize("agent", [agent_react, agent_plan])
def test_agent_model_messages_do_not_expose_fault_label_filename(tmp_path, agent):
    source = (LOGS / "overheat_01.jsonl").read_text(encoding="utf-8")
    path = tmp_path / "overheat_01.jsonl"
    path.write_text(source, encoding="utf-8")
    log = load_log(path)
    requests = []
    if agent is agent_react:
        replies = [
            {"tool_calls": [tool_call("parse_logs", {})]},
            {"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, "call_2")]},
        ]
    else:
        replies = [
            {"tool_calls": [tool_call("submit_plan", {"steps": [{"tool": "parse_logs", "args": {}, "reason": "overview"}]})]},
            {"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, "call_2")]},
        ]
    client = fake_client(replies, requests)
    agent.diagnose(log, client, question="Please inspect overheat_01.jsonl")
    sent = json.dumps(requests)
    assert "overheat_01.jsonl" not in sent
    assert "uploaded-log" in sent


def test_followup_scrubs_filename_from_context_question_and_history():
    log = load_log(LOGS / "overheat_01.jsonl")
    messages = followup.build_messages(
        log, baseline.diagnose(log)["diagnosis"],
        [{"tool": "parse_logs", "result": {"previous_log_name": "overheat_01.jsonl"}}],
        [{"role": "user", "content": "I uploaded overheat_01.jsonl"}],
        "Why does overheat_01.jsonl look hot?",
    )
    assert "overheat_01.jsonl" not in json.dumps(messages)
    assert "uploaded-log" in json.dumps(messages)


def test_tool_overview_uses_neutral_log_id():
    result = baseline.diagnose(load_log(LOGS / "overheat_01.jsonl"))
    overview = next(row["result"] for row in result["trace"] if row["tool"] == "parse_logs")
    assert overview["log_id"] == "uploaded-log"
    assert "log_name" not in overview


def test_evidence_check_reports_pointer_only_and_rejects_malformed_reference():
    log = load_log(LOGS / "normal_01.jsonl")
    evidence = [{"boot_id": log.samples[0]["boot_id"], "seq": log.samples[0]["seq"],
                 "uptime_ms": log.samples[0]["uptime_ms"], "observation": "wrong text"}]
    checked = check_evidence(log, evidence)
    assert checked["references_exist"] is True
    assert checked["description_verified"] is False
    assert checked["fully_verified"] is False
    assert check_evidence(log, [{"seq": "1"}])["invalid"] == 1


def test_followup_api_failure_is_not_an_answer(monkeypatch):
    log = load_log(LOGS / "normal_01.jsonl")

    def fail(*args, **kwargs):
        raise RuntimeError("sensitive request detail")

    monkeypatch.setattr(followup.llm, "chat_completion", fail)
    reply = followup.answer(log, baseline.diagnose(log)["diagnosis"], [], [], "why?", object())
    assert reply["answer"] is None
    assert reply["stopped_reason"] == "api_error"
    assert "sensitive" not in json.dumps(reply)


def test_streamlit_rejects_invalid_new_upload_without_replacing_prior_state(monkeypatch):
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    errors = []
    fake_st = SimpleNamespace(session_state=State(file_id="old", result={"valid": True}, history=["old"]),
                              error=errors.append)
    monkeypatch.setattr(streamlit_app, "st", fake_st)
    upload = SimpleNamespace(size=8, name="bad.jsonl", file_id="new", getvalue=lambda: b"{broken\n")
    assert streamlit_app.start_new_log(upload) is False
    assert fake_st.session_state.file_id == "old"
    assert fake_st.session_state.result == {"valid": True}
    assert errors and "No valid telemetry" in errors[-1]


def test_streamlit_followup_failure_preserves_existing_chat(monkeypatch):
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    prior_history = [{"role": "assistant", "content": "previous answer"}]
    fake_st = SimpleNamespace(session_state=State(
        log=load_log(LOGS / "normal_01.jsonl"), result={"diagnosis": {}, "trace": []}, history=prior_history))
    monkeypatch.setattr(streamlit_app, "st", fake_st)
    monkeypatch.setattr(streamlit_app.followup, "answer", lambda *args: {
        "answer": None, "trace": [], "stopped_reason": "api_error"})
    assert streamlit_app.ask_followup("why?", object()) is False
    assert fake_st.session_state.history == prior_history
    assert fake_st.session_state.result["trace"] == []


def test_streamlit_password_and_upload_limits(monkeypatch):
    assert streamlit_app.password_matches("demo secret", "demo secret")
    assert not streamlit_app.password_matches("demo secret", "wrong")
    assert not streamlit_app.password_matches(None, "wrong")
    too_big = SimpleNamespace(size=streamlit_app.MAX_UPLOAD_BYTES + 1, name="log.jsonl")
    with pytest.raises(ValueError, match="10 MB"):
        streamlit_app.read_uploaded_log(too_big)


def test_streamlit_fails_closed_when_demo_password_is_unconfigured(monkeypatch):
    errors = []
    fake_st = SimpleNamespace(secrets={}, session_state={}, error=errors.append)
    monkeypatch.setattr(streamlit_app, "st", fake_st)
    assert streamlit_app.require_demo_authentication() is False
    assert errors and "configure DIAGPILOT_DEMO_PASSWORD" in errors[0]


def test_streamlit_apptest_blocks_upload_until_password_is_configured():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run()
    assert not app.exception
    assert any("configure DIAGPILOT_DEMO_PASSWORD" in item.value for item in app.error)
    assert not app.get("file_uploader")


def test_session_call_guardrail_blocks_calls_after_limit(monkeypatch):
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    calls = []
    fake_st = SimpleNamespace(session_state=State())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: calls.append(kwargs) or "ok")))
    monkeypatch.setattr(streamlit_app, "st", fake_st)
    monkeypatch.setattr(streamlit_app, "SESSION_MODEL_CALL_LIMIT", 1)
    limited = streamlit_app.limit_client_for_session(client)
    assert limited.chat.completions.create(model="offline") == "ok"
    with pytest.raises(streamlit_app.SessionCallLimitError):
        limited.chat.completions.create(model="offline")
    assert len(calls) == 1
