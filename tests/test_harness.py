"""Offline tests for the assignment evaluation harness."""
import csv
import sys
import types
from pathlib import Path

import pytest
from diagpilot import llm
from scripts.run_harness import load_tasks, metric_summary, run_one, score_output, write_reliability
from scripts.run_harness import archive_api_error, load_or_create_run_config
from scripts.prepare_eval_tasks import LABEL_MAP, read_csv, selected_cases
from diagpilot.parser import load_log

ROOT = Path(__file__).resolve().parents[1]


def test_task_generator_case_ids_match_ground_truth_rows():
    real = read_csv(ROOT / "data" / "labels" / "ground_truth.csv")
    synthetic = read_csv(ROOT / "data" / "synthetic" / "labels.csv")
    cases = selected_cases()
    assert len(cases) == 50
    for source, case_id, _ in cases:
        labels = real if source == "real" else synthetic
        assert case_id in labels
        assert labels[case_id]["fault_label"] in LABEL_MAP


def test_task_set_has_50_neutral_tasks_and_required_cases():
    tasks = load_tasks()
    assert len(tasks) == 50
    assert len({task["id"] for task in tasks}) == 50
    assert sum("edge_case" in task.get("tags", []) for task in tasks) >= 3
    assert sum(task["type"] == "unanswerable" for task in tasks) >= 2
    assert all(Path(task["log_file"]).name.startswith("log_") for task in tasks)
    assert all("fault_label" not in task and "source" not in task for task in tasks)


def test_metric_summary_uses_nearest_rank_p95():
    rows = [
        {"correct": True, "turns": 2, "tool_calls": 3, "tokens": 100, "latency_s": 1.0},
        {"correct": False, "turns": 4, "tool_calls": 5, "tokens": 200, "latency_s": 3.0},
    ]
    summary = metric_summary(rows)
    assert summary["accuracy"] == 0.5
    assert summary["average_turns"] == 3.0
    assert summary["average_latency_s"] == 2.0
    assert summary["p95_latency_s"] == 3.0
    assert summary["average_tokens"] == 150.0


def test_existing_acceptable_labels_are_counted():
    task = next(task for task in load_tasks() if task["id"] == "t043")
    log = load_log(ROOT / "data" / "eval" / task["log_file"])
    answer = {"diagnosis": {"category": "insufficient_evidence", "subtype": None, "evidence": []}}
    assert score_output(log, answer, task)["correct"]


def test_baseline_runs_offline_with_neutral_log_name():
    task = load_tasks(["t001"])[0]
    output = run_one("baseline", "plan", task, None)
    assert output["stats"]["model_calls"] == 0
    overview = next(item["result"] for item in output["trace"] if item["tool"] == "parse_logs")
    assert overview["log_id"] == "uploaded-log"


def test_reliability_summary_marks_changed_answers(tmp_path):
    rows = [
        {"task_id": "t001", "repeat": 1, "actual": '{"category":"normal"}',
         "diagnosis_signature": '{"category":"normal"}', "correct": True},
        {"task_id": "t001", "repeat": 2, "actual": '{"category":"normal"}',
         "diagnosis_signature": '{"category":"normal"}', "correct": True},
        {"task_id": "t001", "repeat": 3, "actual": '{"category":"sensor_fault"}',
         "diagnosis_signature": '{"category":"sensor_fault"}', "correct": False},
    ]
    path = tmp_path / "reliability.csv"
    write_reliability(path, rows, 3)
    with path.open(newline="", encoding="utf-8") as stream:
        result = next(csv.DictReader(stream))
    assert result["pass_at_3"] == "True"
    assert result["pass_all_3"] == "False"
    assert result["answer_changed"] == "True"
    assert result["correctness_flipped"] == "True"


def test_groq_client_uses_env_key_and_openai_compatible_settings(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-never-logged")

    llm.make_client()

    assert captured["api_key"] == "test-key-never-logged"
    assert captured["base_url"] == "https://api.groq.com/openai/v1"
    assert captured["max_retries"] == 0


def test_openai_client_keeps_existing_defaults(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setattr(llm, "PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    llm.make_client()

    assert captured["api_key"] == "test-openai-key"
    assert captured["max_retries"] == 2
    assert "base_url" not in captured


def test_groq_error_details_redact_api_key(monkeypatch):
    class FakeError(Exception):
        status_code = 429
        message = "rate limit for test-key-never-logged"
        response = types.SimpleNamespace(headers={"retry-after": "5"})

    monkeypatch.setenv("GROQ_API_KEY", "test-key-never-logged")
    error = llm.describe_api_error(FakeError())

    assert error["status_code"] == 429
    assert error["rate_limit_headers"]["retry-after"] == "5"
    assert "test-key-never-logged" not in error["message"]


def test_resume_config_must_match_and_api_errors_are_preserved(tmp_path):
    run_dir = tmp_path / "run"
    config = {"provider": "groq", "model": "openai/gpt-oss-20b", "task_ids": ["t002"]}
    load_or_create_run_config(run_dir, config, resume=False)
    load_or_create_run_config(run_dir, config, resume=True)
    with pytest.raises(ValueError):
        load_or_create_run_config(run_dir, {**config, "task_ids": ["t044"]}, resume=True)

    raw_path = run_dir / "agent" / "t002" / "run_1.json"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text("{}", encoding="utf-8")
    archive_api_error(raw_path)
    assert raw_path.with_name("run_1_error_1.json").exists()


def test_api_error_rows_are_not_counted_as_model_results():
    rows = [
        {"correct": True, "turns": 2, "tool_calls": 1, "tokens": 100, "latency_s": 1.0},
        {"correct": "N/A", "turns": 0, "tool_calls": 0, "tokens": "N/A", "latency_s": 0.1,
         "stopped_reason": "api_error"},
    ]
    summary = metric_summary(rows)
    assert summary["task_count"] == 1
    assert summary["accuracy"] == 1.0


def test_groq_retries_bad_tool_json_once(monkeypatch):
    class FakeError(Exception):
        status_code = 400
        message = "Failed to parse tool call arguments as JSON"

    response = object()
    replies = [FakeError(), response]
    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()))
    stats = llm.new_stats()
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setattr(llm, "_last_groq_request_at", None)
    monkeypatch.setattr(llm, "_last_groq_request_tokens", 0)

    result = llm.chat_completion(client, stats, model="test", messages=[{"role": "user", "content": "go"}])

    assert result is response
    assert stats["request_attempts"] == 2
    assert stats["api_retries"] == 1
    assert "valid JSON" in requests[1]["messages"][-1]["content"]


def test_groq_429_waits_for_token_reset_and_stops_after_bounded_retries(monkeypatch):
    class FakeRateLimitError(Exception):
        status_code = 429
        message = "tokens per minute limit exceeded"
        response = types.SimpleNamespace(headers={
            "retry-after": "9",
            "x-ratelimit-reset-tokens": "45.78s",
        })

    requests = []
    waits = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            raise FakeRateLimitError()

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()))
    stats = llm.new_stats()
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    monkeypatch.setattr(llm, "GROQ_MIN_REQUEST_INTERVAL_S", 0)
    monkeypatch.setattr(llm, "_last_groq_request_at", None)
    monkeypatch.setattr(llm, "_last_groq_request_tokens", 0)

    with pytest.raises(FakeRateLimitError):
        llm.chat_completion(client, stats, model="test", messages=[])

    assert len(requests) == 4
    assert waits == [45.78, 45.78, 45.78]
    assert stats["api_retries"] == 3


def test_groq_daily_limit_stops_without_waiting(monkeypatch):
    class FakeDailyLimit(Exception):
        status_code = 429
        message = "Rate limit reached on requests per day (RPD)"
        response = types.SimpleNamespace(headers={"retry-after": "3600"})

    waits = []
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    error = FakeDailyLimit()

    assert llm._rate_limit_wait(error) is None
    assert llm.describe_api_error(error)["daily_quota"]
    assert waits == []


def test_groq_request_spacing_uses_previous_token_usage(monkeypatch):
    waits = []
    monkeypatch.setattr(llm, "_last_groq_request_at", 100.0)
    monkeypatch.setattr(llm, "_last_groq_request_tokens", 3500)
    monkeypatch.setattr(llm.time, "monotonic", lambda: 110.0)
    monkeypatch.setattr(llm.time, "sleep", waits.append)

    llm._pace_groq_request()

    assert waits == [20.0]
