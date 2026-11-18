"""Agent loop tests. No API key or network needed: the OpenAI server is faked.

The fake answers through the real openai SDK (via a mock HTTP transport), so
these tests also check that our requests and parsing match the real SDK.
"""
import json
from pathlib import Path

import httpx
from openai import OpenAI

from diagpilot import agent_react, llm
from diagpilot.parser import load_log

LOGS = Path(__file__).resolve().parents[1] / "data" / "logs"

GOOD_DIAGNOSIS = {
    "category": "sensor_fault", "subtype": "stuck", "confidence": "medium",
    "summary": "Temperature and humidity frozen.",
    "evidence": [{"boot_id": 2, "seq": 2, "uptime_ms": 4327, "observation": "values start repeating"}],
    "next_checks": ["Power-cycle the sensor."],
}


def tool_call(name, args, call_id="call_1", raw=None):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": raw if raw is not None else json.dumps(args)}}


def fake_client(replies, requests):
    """OpenAI client whose server answers with the next item of `replies` each time."""
    replies = list(replies)

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        requests.append(body)
        message = replies.pop(0)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                         "message": {"role": "assistant", "content": None, **message}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        })

    return OpenAI(api_key="test", base_url="http://fake.local/v1",
                  http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_normal_flow():
    requests = []
    client = fake_client([
        {"tool_calls": [tool_call("parse_logs", {})]},
        {"tool_calls": [tool_call("inspect_sensor_health", {}, "call_2")]},
        {"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, "call_3")]},
    ], requests)
    out = agent_react.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "submitted"
    assert out["diagnosis"]["subtype"] == "stuck"
    assert [t["tool"] for t in out["trace"]] == ["parse_logs", "inspect_sensor_health"]
    assert out["stats"]["model_calls"] == 3 and out["stats"]["tool_calls"] == 2
    assert out["stats"]["input_tokens"] == 300

    # the request carries the settings from the proposal
    assert requests[0]["temperature"] == 0
    assert requests[0]["parallel_tool_calls"] is False
    # the second request contains the real tool result
    tool_msg = requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "valid_samples" in tool_msg["content"]


def test_invalid_diagnosis_is_sent_back_for_fixing():
    requests = []
    bad = {**GOOD_DIAGNOSIS, "category": "broken_wire"}
    client = fake_client([
        {"tool_calls": [tool_call("submit_diagnosis", bad)]},
        {"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, "call_2")]},
    ], requests)
    out = agent_react.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "submitted"
    assert "does not match the schema" in requests[1]["messages"][-1]["content"]


def test_bad_arguments_and_unknown_tool_do_not_crash():
    requests = []
    client = fake_client([
        {"tool_calls": [tool_call("parse_logs", None, raw="{not json")]},
        {"tool_calls": [tool_call("delete_logs", {}, "call_2")]},
        {"content": "I think it is stuck."},  # plain text instead of a tool call
        {"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, "call_3")]},
    ], requests)
    out = agent_react.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "submitted"
    assert "not valid JSON" in requests[1]["messages"][-1]["content"]
    assert "unknown tool" in requests[2]["messages"][-1]["content"]


def test_tool_limit_forces_submit():
    requests = []
    loops = [{"tool_calls": [tool_call("parse_logs", {}, f"call_{i}")]} for i in range(llm.MAX_TOOL_CALLS)]
    client = fake_client(loops + [{"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, "final")]}],
                         requests)
    out = agent_react.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stats"]["tool_calls"] == llm.MAX_TOOL_CALLS
    assert requests[-1]["tool_choice"]["function"]["name"] == "submit_diagnosis"
    assert out["stopped_reason"] == "submitted"


def test_model_that_never_submits_gets_fallback():
    requests = []
    client = fake_client([{"content": "hmm"}] * (llm.MAX_TOOL_CALLS + 4), requests)
    out = agent_react.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "model_call_limit"
    assert out["diagnosis"]["category"] == "insufficient_evidence"


def test_cut_off_submit_is_counted_and_retried():
    requests = []
    cut_off = json.dumps(GOOD_DIAGNOSIS)[:60]  # what a truncated output looks like
    client = fake_client([
        {"tool_calls": [tool_call("submit_diagnosis", None, raw=cut_off)]},
        {"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, "call_2")]},
    ], requests)
    out = agent_react.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "submitted"
    assert out["stats"]["invalid_submits"] == 1
    assert requests[0]["max_completion_tokens"] == llm.MAX_OUTPUT_TOKENS


def test_api_error_gives_fallback_instead_of_crash():
    def handler(request):
        return httpx.Response(500, json={"error": {"message": "server down"}})

    client = OpenAI(api_key="test", base_url="http://fake.local/v1", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = agent_react.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "api_error"
    assert out["diagnosis"]["category"] == "insufficient_evidence"
