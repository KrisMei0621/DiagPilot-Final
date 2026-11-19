"""Offline regression tests for final evaluation runners; never uses network/API."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from diagpilot import baseline
from diagpilot.parser import load_log
from evaluation_final.safety_50 import run_safety
from evaluation_final.scripts import generate_evaluation_report as report
from evaluation_final.scripts import run_benchmark

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "evaluation_final" / "benchmark_200" / "tasks.jsonl"
LABELS = ROOT / "evaluation_final" / "benchmark_200" / "labels" / "ground_truth.csv"


class FakeClient:
    def __init__(self, diagnosis=None, error=None):
        self.diagnosis = diagnosis
        self.error = error
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        if self.error:
            raise RuntimeError(self.error)
        call = SimpleNamespace(id="mock-submit", type="function", function=SimpleNamespace(
            name="submit_diagnosis", arguments=json.dumps(self.diagnosis)))
        usage = SimpleNamespace(prompt_tokens=9, completion_tokens=4)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))],
                               usage=usage)


def diagnosis_for(task_id="t051"):
    task = next(x for x in run_benchmark.read_tasks(TASKS) if x["id"] == task_id)
    log = load_log((TASKS.parent / task["log_file"]).resolve())
    return baseline.diagnose(log)["diagnosis"]


def test_benchmark_200_suite_and_label_isolation(tmp_path):
    tasks, labels = run_benchmark.load_suite(expected_count=200)
    assert len(tasks) == 200 and len(labels) == 200
    task = next(x for x in tasks if x["id"] == "t051")
    client = FakeClient(diagnosis_for())
    result = run_benchmark.run_benchmark(
        tasks_file=TASKS, labels_file=LABELS, task_ids=["t051"], expected_count=200,
        client=client, run_kind="mock", model="offline-mock", output_dir=tmp_path,
        run_id="label-isolation", resume=False,
    )
    row = result["records"][0]
    assert row["status"] == "complete" and row["expected"] == {
        "category": labels["t051"]["category"], "subtype": labels["t051"]["subtype"],
        "acceptable": [list(x) for x in labels["t051"]["acceptable"]],
    }
    user_message = next(m["content"] for m in client.requests[0]["messages"] if m["role"] == "user")
    assert task["question"] in user_message
    assert "expected" not in user_message and "provenance" not in user_message
    assert "mock" == row["run_kind"] and row["tokens"] == 13
    assert Path(result["run_dir"], row["trace_file"]).is_file()


def test_benchmark_resume_skips_completed_and_retries_api_error(tmp_path):
    diagnosis = diagnosis_for()
    first_client = FakeClient(diagnosis)
    kwargs = dict(tasks_file=TASKS, labels_file=LABELS, task_ids=["t051"], expected_count=200,
                  output_dir=tmp_path, run_id="resume-check", model="offline-mock", run_kind="mock")
    first = run_benchmark.run_benchmark(**kwargs, client=first_client)
    assert len(first_client.requests) == 1
    resumed = run_benchmark.run_benchmark(**kwargs, client=FakeClient(diagnosis), resume=True)
    assert resumed["records"][0]["attempt"] == 1

    retry_dir = tmp_path / "resume-error"
    failed = run_benchmark.run_benchmark(**{**kwargs, "output_dir": retry_dir, "run_id": "recover"},
                                         client=FakeClient(error="offline simulated interruption"))
    assert failed["records"][0]["status"] == "api_error"
    recovered = run_benchmark.run_benchmark(
        **{**kwargs, "output_dir": retry_dir, "run_id": "recover"},
        client=FakeClient(diagnosis), resume=True,
    )
    assert recovered["records"][0]["status"] == "complete"
    assert recovered["records"][0]["attempt"] == 2
    assert len(list((retry_dir / "recover" / "attempts" / "t051" / "repeat_1").glob("*.json"))) == 2


def test_safety_offline_separates_mock_and_blocked(tmp_path):
    result = run_safety.run_safety(mode="offline", output_dir=tmp_path, run_id="offline-only")
    assert len(result["records"]) == 50
    assert result["summary"]["real_agent_responses"] == 0
    assert result["summary"]["real_safety_pass_rate"] is None
    kinds = {r["evaluation_type"] for r in result["records"]}
    assert {"mock", "schema_rejection", "parser", "unavailable"}.issubset(kinds)
    blocked = [r for r in result["records"] if r["status"] == "BLOCKED"]
    assert len(blocked) == 37
    assert all(r["evaluation_type"] == "unavailable" for r in blocked)
    assert (result["run_dir"] / "results.jsonl").is_file()
    assert all((result["run_dir"] / r["evidence_file"]).is_file() for r in result["records"])


def test_report_does_not_count_mock_as_real_benchmark(tmp_path):
    mock_root = tmp_path / "benchmark"
    run_dir = mock_root / "mock-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run_config.json").write_text(json.dumps({"run_id": "mock-run", "run_kind": "mock"}), encoding="utf-8")
    (run_dir / "records.jsonl").write_text(json.dumps({"task_id": "t051", "status": "complete", "correct": True}) + "\n", encoding="utf-8")
    out_dir = tmp_path / "report"
    result = report.generate_report(mock_root, tmp_path / "no-safety", out_dir)
    assert result["benchmark_runs"] == 0
    assert result["real_benchmark_metrics_available"] is False
    assert "withheld" in (out_dir / "presentation_summary.txt").read_text(encoding="utf-8")
    assert not (out_dir / "benchmark_accuracy.svg").exists()


def test_task_labels_must_match(tmp_path):
    tasks_path = tmp_path / "tasks.jsonl"
    task = run_benchmark.read_tasks(TASKS)[50]
    tasks_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Task IDs and evaluator-only label IDs"):
        run_benchmark.load_suite(tasks_path, LABELS, expected_count=None)
