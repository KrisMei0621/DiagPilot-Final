"""Follow-up tests: the second question must still see the log, diagnosis and first answer."""
from pathlib import Path

from diagpilot import baseline, followup
from diagpilot.parser import load_log
from tests.test_agent import fake_client, tool_call

LOGS = Path(__file__).resolve().parents[1] / "data" / "logs"


def test_two_questions_share_the_session_context():
    log = load_log(LOGS / "overheat_01.jsonl")
    result = baseline.diagnose(log)
    requests = []
    client = fake_client([
        {"content": "The temperature rose above the 45 C threshold."},
        {"tool_calls": [tool_call("analyze_temperature_trend", {})]},
        {"content": "Check the cooling and airflow."},
    ], requests)

    history = []
    first = followup.answer(log, result["diagnosis"], result["trace"], history,
                            "What caused this issue?", client)
    history.append({"role": "user", "content": "What caused this issue?"})
    history.append({"role": "assistant", "content": first["answer"]})
    second = followup.answer(log, result["diagnosis"], result["trace"], history,
                             "What should I check next?", client)

    assert "45 C" in first["answer"]
    assert second["answer"] == "Check the cooling and airflow."
    assert second["trace"][0]["tool"] == "analyze_temperature_trend"

    # The second request carries the earlier diagnosis and the first question and answer
    messages = requests[1]["messages"]
    assert "overheating" in messages[1]["content"]
    assert messages[2]["content"] == "What caused this issue?"
    assert "45 C" in messages[3]["content"]
    assert messages[4]["content"] == "What should I check next?"


def test_tool_budget_forces_a_text_answer():
    log = load_log(LOGS / "normal_01.jsonl")
    result = baseline.diagnose(log)
    requests = []
    loops = []
    for i in range(followup.MAX_FOLLOWUP_TOOL_CALLS):
        loops.append({"tool_calls": [tool_call("parse_logs", {}, f"call_{i}")]})
    client = fake_client(loops + [{"content": "Done."}], requests)

    reply = followup.answer(log, result["diagnosis"], result["trace"], [], "Anything odd?", client)

    assert reply["answer"] == "Done."
    assert requests[-1]["tool_choice"] == "none"
