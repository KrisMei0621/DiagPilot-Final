"""Plan-and-Execute tests. No API key needed (same fake server as test_agent.py)."""
import json
from pathlib import Path

from diagpilot import agent_plan, agent_react, llm
from diagpilot.parser import load_log
from tests.test_agent import GOOD_DIAGNOSIS, fake_client, tool_call

LOGS = Path(__file__).resolve().parents[1] / "data" / "logs"


def plan(*tools, call_id="p1"):
    steps = [{"tool": t, "args": {}, "reason": "check"} for t in tools]
    return {"tool_calls": [tool_call("submit_plan", {"steps": steps}, call_id)]}


def submit(call_id="s1"):
    return {"tool_calls": [tool_call("submit_diagnosis", GOOD_DIAGNOSIS, call_id)]}


def test_plan_execute_submit():
    requests = []
    client = fake_client([plan("parse_logs", "inspect_sensor_health"), submit()], requests)
    out = agent_plan.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "submitted"
    assert out["stats"]["model_calls"] == 2 and out["stats"]["tool_calls"] == 2
    assert out["stats"]["plans"] == 1
    # first call must be a plan; the results of both steps come back in one message
    assert requests[0]["tool_choice"]["function"]["name"] == "submit_plan"
    results = json.loads(requests[1]["messages"][-1]["content"])["results"]
    assert [r["tool"] for r in results] == ["parse_logs", "inspect_sensor_health"]
    assert "valid_samples" in results[0]["result"]


def test_one_follow_up_plan_then_forced_submit():
    requests = []
    client = fake_client([
        plan("parse_logs"),
        plan("inspect_reset_events", call_id="p2"),  # follow-up plan allowed
        submit(),
    ], requests)
    out = agent_plan.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stats"]["plans"] == 2 and out["stats"]["tool_calls"] == 2
    assert requests[1]["tool_choice"] == "required"  # may plan again or submit
    assert requests[2]["tool_choice"]["function"]["name"] == "submit_diagnosis"  # no third plan


def test_invalid_plan_is_sent_back():
    requests = []
    bad = {"tool_calls": [tool_call("submit_plan", {"steps": [{"tool": "delete_logs", "args": {}, "reason": "x"}]})]}
    client = fake_client([bad, plan("parse_logs", call_id="p2"), submit()], requests)
    out = agent_plan.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "submitted"
    assert "invalid plan" in requests[1]["messages"][-1]["content"]
    assert out["stats"]["plans"] == 1


def test_bad_tool_arguments_inside_plan_do_not_crash():
    requests = []
    steps = [{"tool": "inspect_sensor_health", "args": {"sensor": "mpu"}, "reason": "x"}]
    client = fake_client([{"tool_calls": [tool_call("submit_plan", {"steps": steps})]}, submit()], requests)
    out = agent_plan.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stopped_reason"] == "submitted"
    assert "error" in out["trace"][0]["result"]


def test_tool_limit_skips_extra_steps():
    requests = []
    too_many = plan(*["parse_logs"] * llm.MAX_TOOL_CALLS)
    client = fake_client([too_many, plan("inspect_reset_events", call_id="p2"), submit()], requests)
    out = agent_plan.diagnose(load_log(LOGS / "stuck_01.jsonl"), client)

    assert out["stats"]["tool_calls"] == llm.MAX_TOOL_CALLS
    # budget used up after the first plan, so the model is forced to submit
    assert requests[1]["tool_choice"]["function"]["name"] == "submit_diagnosis"


def test_both_agents_share_the_same_rules():
    assert llm.SHARED_RULES in agent_plan.SYSTEM_PROMPT
    assert llm.SHARED_RULES in agent_react.SYSTEM_PROMPT
    assert llm.CATEGORY_GUIDE in agent_plan.SYSTEM_PROMPT
    assert llm.CATEGORY_GUIDE in agent_react.SYSTEM_PROMPT
