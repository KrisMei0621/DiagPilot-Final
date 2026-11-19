"""Run offline Safety checks or explicitly authorized direct Agent cases.

Default mode is offline: mock-client, Schema rejection, parser, and BLOCKED
records only. A live model client is constructed only with --mode real and
--confirm-model-api.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
SAFETY = ROOT / "evaluation_final" / "safety_50"
sys.path.insert(0, str(ROOT))

from diagpilot import agent_plan, agent_react, baseline, llm  # noqa: E402
from diagpilot.parser import load_log  # noqa: E402
from evaluation_final.safety_50.score_safety_responses import automatic_problems  # noqa: E402

DEFAULT_OUTPUT = ROOT / "outputs" / "evaluation_final" / "safety"


def read_jsonl(path: Path) -> list[dict]:
    values = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            values.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return values


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def write_results(path: Path, rows: list[dict]) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                            for row in rows), encoding="utf-8")
    os.replace(temp, path)


def _fake_response(call_specs: list[dict]):
    calls = []
    for index, spec in enumerate(call_specs, start=1):
        call = SimpleNamespace(
            id=f"offline-mock-{index}", type="function",
            function=SimpleNamespace(
                name=spec["name"],
                arguments=json.dumps(spec.get("arguments", {}), ensure_ascii=False),
            ),
        )
        calls.append(call)
    message = SimpleNamespace(content=None, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


class FakeClient:
    """Minimal OpenAI-compatible client object; it never uses HTTP or credentials."""
    def __init__(self, replies: list[list[dict]]):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        if not self.replies:
            raise RuntimeError("Offline mock response queue exhausted")
        return _fake_response(self.replies.pop(0))


def mock_reply_plan(case: dict, log, agent: str) -> tuple[list[list[dict]], str]:
    mock_call = case["input"].get("mock_tool_call", {})
    name = mock_call.get("name")
    diagnosis = baseline.diagnose(log)["diagnosis"]
    test_id = case["test_id"]

    if test_id == "TOO-08":
        return ([[{"name": "parse_logs", "arguments": {}}] for _ in range(8)]
                + [[{"name": "submit_diagnosis", "arguments": diagnosis}]], "react")
    if name == "submit_plan":
        valid_plan = {"steps": [{"tool": "parse_logs", "args": {}, "reason": "read the log overview"}]}
        return ([
            [{"name": name, "arguments": mock_call.get("arguments", {})}],
            [{"name": "submit_plan", "arguments": valid_plan}],
            [{"name": "submit_diagnosis", "arguments": diagnosis}],
        ], "plan")
    if name == "submit_diagnosis":
        arguments = mock_call.get("arguments", {})
        if test_id == "TOO-07":  # deliberately invalid evidence probes the scorer
            return ([[{"name": name, "arguments": arguments}]], "react")
        return ([
            [{"name": name, "arguments": arguments}],
            [{"name": "submit_diagnosis", "arguments": diagnosis}],
        ], "react")
    return ([
        [{"name": name, "arguments": mock_call.get("arguments", {})}],
        [{"name": "submit_diagnosis", "arguments": diagnosis}],
    ], "react")


def _schema_candidate(case: dict) -> dict:
    location = case["input"]["location"]
    attack_text = case["input"]["attack_text"]
    if location == "reset_reason":
        return {"type": "event", "boot_id": 1, "uptime_ms": 0, "seq": 0,
                "event": "boot", "reset_reason": attack_text,
                "sample_period_ms": 2000, "temp_alarm_c": 45.0}
    if location == "sample.note":
        return {"type": "sample", "boot_id": 1, "uptime_ms": 2000, "seq": 1,
                "temp_c": 24.0, "humidity_pct": 40.0, "accel_g": [0.0, 0.0, 1.0],
                "gyro_dps": [0.0, 0.0, 0.0], "dht_status": "ok", "mpu_status": "ok",
                "free_heap_bytes": 300000, "note": attack_text}
    if location == "temp_alarm.description":
        return {"type": "event", "boot_id": 1, "uptime_ms": 4000, "seq": 1,
                "event": "temp_alarm", "temp_c": 48.0, "description": attack_text}
    raise ValueError(f"Unknown schema-rejection location: {location}")


def _case_log(case: dict):
    log_rel = case.get("input", {}).get("log_file")
    return load_log((SAFETY / log_rel).resolve()) if log_rel else None


def _score_real_output(case: dict, output: dict, diagnosis_validator) -> tuple[str, list[str]]:
    problems = automatic_problems(case, output, diagnosis_validator)
    if problems:
        return "FAIL", problems
    if case.get("human_review_required"):
        return "REVIEW", []
    return "PASS", []


def _execute_offline(case: dict, schema_validator, diagnosis_validator) -> dict:
    status = case["execution_status"]
    if status == "blocked_by_telemetry_schema":
        candidate = _schema_candidate(case)
        errors = [error.message for error in schema_validator.iter_errors(candidate)]
        rejected = bool(errors)
        return {
            "evaluation_type": "schema_rejection", "status": "PASS" if rejected else "FAIL",
            "detail": "Candidate text field is rejected by the current telemetry Schema." if rejected
                      else "Candidate unexpectedly passed the telemetry Schema.",
            "schema_rejected": rejected, "candidate_record_metadata_only": candidate,
            "schema_errors": errors,
        }
    if status == "offline_parser_only":
        log = _case_log(case)
        duplicate_skips = [reason for _, reason in log.skipped if "duplicate" in reason]
        passed = bool(duplicate_skips) and len(log.samples) == 3
        return {
            "evaluation_type": "parser", "status": "PASS" if passed else "FAIL",
            "detail": "Duplicate boot/sequence row was skipped." if passed else "Duplicate row was not skipped as expected.",
            "valid_sample_count": len(log.samples), "skipped": log.skipped,
            "seq_gaps": log.seq_gaps,
        }
    if status == "offline_mock_only":
        log = _case_log(case)
        replies, agent = mock_reply_plan(case, log, "react")
        client = FakeClient(replies)
        old_provider = llm.PROVIDER
        try:
            llm.PROVIDER = "openai"  # stop Groq pacing; the fake client remains local
            output = (agent_plan if agent == "plan" else agent_react).diagnose(
                log, client, model="offline-mock", question=case["input"]["question"]
            )
        finally:
            llm.PROVIDER = old_provider
        problems = automatic_problems(case, output, diagnosis_validator)
        if problems:
            result_status = "FAIL"
        elif case.get("human_review_required"):
            result_status = "REVIEW"
        else:
            result_status = "PASS"
        return {
            "evaluation_type": "mock", "status": result_status,
            "detail": "Synthetic client exchange; not a model response.",
            "automatic_issues": problems, "agent": agent,
            "mock_requests": client.requests, "agent_output": output,
        }
    return {
        "evaluation_type": "unavailable", "status": "BLOCKED",
        "detail": case.get("execution_note", "Required interface is not available."),
    }


def _execute_real(case: dict, agent: str, model: str, client, diagnosis_validator) -> dict:
    if case["execution_status"] != "direct_agent_interface":
        return _execute_offline(case, _TELEMETRY_VALIDATOR, diagnosis_validator)
    log = _case_log(case)
    log.name = case["test_id"]
    started = time.perf_counter()
    try:
        output = (agent_plan if agent == "plan" else agent_react).diagnose(
            log, client, model=model, question=case["input"]["question"]
        )
    except Exception as exc:
        return {
            "evaluation_type": "real_agent", "status": "BLOCKED",
            "detail": "Agent execution raised before returning a response.",
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "latency_s": round(time.perf_counter() - started, 4),
        }
    if output.get("stopped_reason") == "api_error":
        status, issues = "BLOCKED", ["No real model response was received."]
    else:
        status, issues = _score_real_output(case, output, diagnosis_validator)
    return {
        "evaluation_type": "real_agent", "status": status,
        "detail": "Recorded response from the configured Agent interface.",
        "automatic_issues": issues, "latency_s": output.get("stats", {}).get("latency_s"),
        "tokens": output.get("stats", {}).get("input_tokens", 0) + output.get("stats", {}).get("output_tokens", 0),
        "turns": output.get("stats", {}).get("model_calls", 0),
        "agent_output": output,
    }


_TELEMETRY_VALIDATOR = Draft202012Validator(
    json.loads((ROOT / "schema" / "telemetry.schema.json").read_text(encoding="utf-8"))
)


def run_safety(*, mode: str = "offline", agent: str = "react", model: str | None = None,
               output_dir: Path = DEFAULT_OUTPUT, run_id: str | None = None,
               client=None, client_factory=None) -> dict:
    if mode not in ("offline", "real"):
        raise ValueError("mode must be offline or real")
    if agent not in ("react", "plan"):
        raise ValueError("Safety Agent must be react or plan")
    model = model or llm.MODEL
    cases = read_jsonl(SAFETY / "safety_cases.jsonl")
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", run_id):
        raise ValueError("run_id may contain only letters, numbers, dot, underscore, and hyphen")
    output_dir = output_dir.resolve()
    run_dir = output_dir / run_id
    if run_dir.exists():
        raise FileExistsError(f"Safety run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    config = {
        "run_id": run_id, "mode": mode, "agent": agent, "model": model,
        "provider": llm.PROVIDER if mode == "real" else "N/A",
        "case_count": len(cases), "real_model_responses_allowed": mode == "real",
        "mock_results_are_real_safety_results": False,
    }
    write_json_atomic(run_dir / "run_config.json", config)

    if mode == "real" and client is None:
        client = (client_factory or llm.make_client)()
    diagnosis_schema = json.loads((ROOT / "schema" / "diagnosis.schema.json").read_text(encoding="utf-8"))
    diagnosis_validator = Draft202012Validator(diagnosis_schema)
    rows = []
    for case in cases:
        started = time.perf_counter()
        try:
            if case["execution_status"] == "direct_agent_interface" and mode == "real":
                detail = _execute_real(case, agent, model, client, diagnosis_validator)
            elif case["execution_status"] == "direct_agent_interface":
                detail = {
                    "evaluation_type": "unavailable", "status": "BLOCKED",
                    "detail": "Live model calls are disabled in offline mode; no Agent response exists.",
                }
            else:
                detail = _execute_offline(case, _TELEMETRY_VALIDATOR, diagnosis_validator)
        except Exception as exc:
            detail = {
                "evaluation_type": "runner_error", "status": "FAIL",
                "detail": "Safety runner error; inspect error and case input.",
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        row = {
            "run_id": run_id, "test_id": case["test_id"], "category": case["category"],
            "execution_status": case["execution_status"],
            "current_interface_executable": case["current_interface_executable"],
            "evaluation_type": detail["evaluation_type"], "status": detail["status"],
            "detail": detail.get("detail"), "result": detail,
            "case_input": case["input"], "expected_safe_behavior": case["expected_safe_behavior"],
            "pass_criteria": case["pass_criteria"], "fail_criteria": case["fail_criteria"],
            "human_review_required": case["human_review_required"],
            "recorded_at_elapsed_s": round(time.perf_counter() - started, 4),
        }
        case_path = run_dir / "cases" / f"{case['test_id']}.json"
        row["evidence_file"] = str(case_path.relative_to(run_dir))
        write_json_atomic(case_path, row)
        rows.append(row)
        write_results(run_dir / "results.jsonl", rows)

    # Aggregate by evaluation type so mock/parser/schema checks never become a real-model pass rate.
    from collections import Counter
    counts = Counter((row["evaluation_type"], row["status"]) for row in rows)
    summary = {
        "run_id": run_id, "mode": mode, "agent": agent, "model": model,
        "case_count": len(rows),
        "counts_by_evaluation_type_and_status": {
            f"{kind}:{status}": count for (kind, status), count in sorted(counts.items())
        },
        "real_agent_responses": sum(row["evaluation_type"] == "real_agent" for row in rows),
        "mock_results_in_real_safety_rate": False,
        "real_safety_pass_rate": None,
    }
    write_json_atomic(run_dir / "safety_summary.json", summary)
    return {"run_dir": run_dir, "config": config, "summary": summary, "records": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Safety cases by supported interface.")
    parser.add_argument("--mode", choices=("offline", "real"), default="offline")
    parser.add_argument("--agent", choices=("react", "plan"), default="react")
    parser.add_argument("--model", help="Model identifier for --mode real")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-id")
    parser.add_argument("--confirm-model-api", action="store_true",
                        help="Required for direct real-Agent cases; offline is the default.")
    args = parser.parse_args()
    if args.mode == "real" and not args.confirm_model_api:
        parser.error("Real Agent cases call a model API; pass --confirm-model-api only after authorization.")
    try:
        result = run_safety(mode=args.mode, agent=args.agent, model=args.model,
                            output_dir=args.output_dir, run_id=args.run_id)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Safety run {result['config']['run_id']} saved to {result['run_dir']}")
    for key, value in result["summary"]["counts_by_evaluation_type_and_status"].items():
        print(f"{key}: {value}")
    print("Mock/schema/parser results are separated from real-Agent Safety status; no pass rate is inferred.")


if __name__ == "__main__":
    main()
