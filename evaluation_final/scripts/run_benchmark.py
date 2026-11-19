"""Configurable runner for evaluation_final/benchmark_200.

Live Agent runs require --confirm-model-api. This runner never passes labels,
provenance, or scoring metadata to either Agent implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from diagpilot import agent_plan, agent_react, baseline, llm  # noqa: E402
from diagpilot.evaluate import score  # noqa: E402
from diagpilot.parser import load_log  # noqa: E402
from scripts.run_harness import metric_summary  # noqa: E402

DEFAULT_TASKS = ROOT / "evaluation_final" / "benchmark_200" / "tasks.jsonl"
DEFAULT_LABELS = ROOT / "evaluation_final" / "benchmark_200" / "labels" / "ground_truth.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "evaluation_final" / "benchmark"
LEGACY_OUTPUT = (ROOT / "outputs" / "eval").resolve()
ALLOWED_LABELS = {
    ("normal", None), ("overheating", None), ("sensor_fault", "stuck"),
    ("sensor_fault", "dropout"), ("unexpected_reset", None),
    ("insufficient_evidence", None),
}


def read_tasks(path: Path) -> list[dict]:
    tasks = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            task = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid task JSON at {path}:{line_no}: {exc}") from exc
        for field in ("id", "type", "question", "log_file"):
            if field not in task:
                raise ValueError(f"Task line {line_no} missing {field!r}")
        if "expected" in task or "acceptable" in task:
            raise ValueError(f"Task input {task['id']} contains scoring labels")
        tasks.append(task)
    ids = [task["id"] for task in tasks]
    if not tasks or len(ids) != len(set(ids)):
        raise ValueError("Task set is empty or contains duplicate IDs")
    return tasks


def read_ground_truth(path: Path) -> dict[str, dict]:
    labels: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            task_id = row.get("task_id", "")
            if not task_id or task_id in labels:
                raise ValueError(f"Missing or duplicate ground-truth task_id: {task_id!r}")
            try:
                acceptable = json.loads(row.get("acceptable", "[]") or "[]")
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid acceptable labels for {task_id}") from exc
            truth = {
                "category": row.get("category", ""),
                "subtype": row.get("subtype") or None,
                "acceptable": [tuple(value) for value in acceptable],
                "provenance": row.get("provenance", ""),
                "case_type": row.get("case_type", ""),
            }
            if (truth["category"], truth["subtype"]) not in ALLOWED_LABELS:
                raise ValueError(f"Illegal ground-truth label for {task_id}")
            if any(tuple(value) not in ALLOWED_LABELS for value in acceptable):
                raise ValueError(f"Illegal acceptable label for {task_id}")
            labels[task_id] = truth
    return labels


def load_suite(tasks_file: Path = DEFAULT_TASKS, labels_file: Path = DEFAULT_LABELS,
               expected_count: int | None = 200, task_ids: list[str] | None = None) -> tuple[list[dict], dict[str, dict]]:
    tasks_file, labels_file = tasks_file.resolve(), labels_file.resolve()
    tasks = read_tasks(tasks_file)
    labels = read_ground_truth(labels_file)
    if expected_count is not None and len(tasks) != expected_count:
        raise ValueError(f"Expected {expected_count} tasks, found {len(tasks)}")
    if set(labels) != {task["id"] for task in tasks}:
        raise ValueError("Task IDs and evaluator-only label IDs do not match")

    wanted = set(task_ids or [])
    if wanted:
        missing = wanted - {task["id"] for task in tasks}
        if missing:
            raise ValueError(f"Unknown task IDs: {', '.join(sorted(missing))}")
        tasks = [task for task in tasks if task["id"] in wanted]

    project_root = ROOT.resolve()
    for task in tasks:
        log_path = (tasks_file.parent / task["log_file"]).resolve()
        if project_root not in log_path.parents or not log_path.is_file():
            raise ValueError(f"Missing/out-of-project log for {task['id']}: {task['log_file']}")
    return tasks, labels


def suite_fingerprint(tasks_file: Path, labels_file: Path) -> str:
    digest = hashlib.sha256()
    digest.update(tasks_file.read_bytes())
    digest.update(b"\0")
    digest.update(labels_file.read_bytes())
    return digest.hexdigest()


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                            for row in rows), encoding="utf-8")
    os.replace(temp, path)


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def _trace_result_path(run_dir: Path, task_id: str, repeat: int, attempt: int) -> Path:
    return run_dir / "attempts" / task_id / f"repeat_{repeat}" / f"attempt_{attempt:03d}.json"


def _attempts(run_dir: Path, task_id: str, repeat: int) -> list[Path]:
    folder = run_dir / "attempts" / task_id / f"repeat_{repeat}"
    return sorted(folder.glob("attempt_*.json")) if folder.exists() else []


def _completed_attempt(run_dir: Path, task_id: str, repeat: int) -> dict | None:
    for path in reversed(_attempts(run_dir, task_id, repeat)):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") == "complete":
            return row
    return None


def _make_agent_output(agent: str, log, client, model: str, question: str) -> dict:
    if agent == "baseline":
        started = time.perf_counter()
        output = baseline.diagnose(log)
        output["stats"] = {
            "model_calls": 0, "tool_calls": len(output.get("trace", [])),
            "input_tokens": 0, "output_tokens": 0, "usage_calls": 0,
            "latency_s": round(time.perf_counter() - started, 4), "api_error": None,
        }
        output["stopped_reason"] = "baseline_complete"
        return output
    if agent == "react":
        return agent_react.diagnose(log, client, model=model, question=question)
    if agent == "plan":
        return agent_plan.diagnose(log, client, model=model, question=question)
    raise ValueError(f"Unknown agent type: {agent}")


def run_one(task: dict, truth: dict, *, task_root: Path, agent: str, model: str,
            client, run_id: str, repeat: int, run_kind: str) -> dict:
    """Run one task. `truth` is used only after the Agent has returned."""
    log_path = (task_root / task["log_file"]).resolve()
    log = load_log(log_path)
    log.name = task["id"]
    started = time.perf_counter()
    try:
        # Only the question and ParsedLog reach the Agent; labels/provenance stay here.
        output = _make_agent_output(agent, log, client, model, task["question"])
        stats = output.get("stats", {})
        latency = float(stats.get("latency_s", time.perf_counter() - started))
        stopped = output.get("stopped_reason")
        if stopped == "api_error":
            result = None
            status = "api_error"
            error = stats.get("api_error") or {"message": "Agent returned api_error"}
        else:
            result = score(log, output, truth)
            status, error = "complete", None
        diagnosis = output.get("diagnosis")
    except Exception as exc:  # preserve per-case failures so a later resume can retry them
        output = None
        stats = {}
        diagnosis = None
        result = None
        status = "error"
        error = {"type": type(exc).__name__, "message": str(exc)}
        latency = round(time.perf_counter() - started, 4)

    usage_complete = (agent == "baseline" or (
        stats.get("model_calls", 0) > 0
        and stats.get("usage_calls", 0) == stats.get("model_calls", 0)
    ))
    tokens = (int(stats.get("input_tokens", 0)) + int(stats.get("output_tokens", 0))) if usage_complete else None
    return {
        "run_id": run_id, "run_kind": run_kind, "agent": agent, "model": model,
        "task_id": task["id"], "repeat": repeat, "status": status,
        "task_type": task.get("type"), "case_type": truth.get("case_type"),
        "provenance": truth.get("provenance"), "tags": task.get("tags", []),
        "log_file": task["log_file"],
        "expected": {"category": truth["category"], "subtype": truth["subtype"],
                     "acceptable": [list(value) for value in truth["acceptable"]]},
        "predicted": ({"category": diagnosis.get("category"), "subtype": diagnosis.get("subtype")}
                      if isinstance(diagnosis, dict) else None),
        "correct": result["correct"] if result else None,
        "category_correct": result["category_correct"] if result else None,
        "evidence_supported": result["evidence_supported"] if result else None,
        "latency_s": latency, "tokens": tokens,
        "input_tokens": stats.get("input_tokens"), "output_tokens": stats.get("output_tokens"),
        "turns": stats.get("model_calls", 0), "tool_calls": stats.get("tool_calls", 0),
        "request_attempts": stats.get("request_attempts", stats.get("model_calls", 0)),
        "api_retries": stats.get("api_retries", 0),
        "stopped_reason": (output or {}).get("stopped_reason"), "error": error,
        "agent_output": output,
    }


def _latest_rows(run_dir: Path, tasks: list[dict], repeats: int) -> list[dict]:
    rows = []
    for task in tasks:
        for repeat in range(1, repeats + 1):
            attempts = _attempts(run_dir, task["id"], repeat)
            if attempts:
                rows.append(json.loads(attempts[-1].read_text(encoding="utf-8")))
    return rows


def _run_summary(rows: list[dict], config: dict) -> dict:
    metric_rows = [
        {"correct": row["correct"], "turns": row["turns"], "tool_calls": row["tool_calls"],
         "tokens": row["tokens"] if row["tokens"] is not None else "N/A",
         "latency_s": row["latency_s"], "stopped_reason": row["stopped_reason"]}
        for row in rows if row["status"] == "complete"
    ]
    metrics = metric_summary(metric_rows)
    return {
        "run_id": config["run_id"], "run_kind": config["run_kind"], "agent": config["agent"],
        "model": config["model"], "requested_tasks": len(config["task_ids"]),
        "requested_repeats": config["repeats"],
        "completed_records": sum(row["status"] == "complete" for row in rows),
        "error_records": sum(row["status"] in ("error", "api_error") for row in rows),
        "suite_fingerprint": config["suite_fingerprint"], "metrics": metrics,
    }


def run_benchmark(*, tasks_file: Path = DEFAULT_TASKS, labels_file: Path = DEFAULT_LABELS,
                  agent: str = "react", model: str | None = None, repeats: int = 1,
                  output_dir: Path = DEFAULT_OUTPUT, run_id: str | None = None,
                  resume: bool = False, task_ids: list[str] | None = None,
                  expected_count: int | None = 200, client=None, client_factory=None,
                  run_kind: str | None = None) -> dict:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if agent == "baseline" and repeats != 1:
        raise ValueError("The deterministic baseline runs once per task")
    if agent not in ("baseline", "react", "plan"):
        raise ValueError(f"Unsupported agent type: {agent}")
    tasks_file, labels_file, output_dir = tasks_file.resolve(), labels_file.resolve(), output_dir.resolve()
    tasks, labels = load_suite(tasks_file, labels_file, expected_count, task_ids)
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", run_id):
        raise ValueError("run_id may contain only letters, numbers, dot, underscore, and hyphen")
    if output_dir == LEGACY_OUTPUT or LEGACY_OUTPUT in output_dir.parents:
        raise ValueError("Final evaluation output cannot overwrite legacy outputs/eval")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / run_id
    config_path = run_dir / "run_config.json"
    run_kind = run_kind or ("baseline" if agent == "baseline" else "agent")
    model = "N/A" if agent == "baseline" else (model or llm.MODEL)
    config = {
        "run_id": run_id, "run_kind": run_kind, "agent": agent, "model": model,
        "provider": "N/A" if agent == "baseline" or run_kind == "mock" else llm.PROVIDER,
        "tasks_file": str(tasks_file.relative_to(ROOT)), "labels_file": str(labels_file.relative_to(ROOT)),
        "task_ids": [task["id"] for task in tasks], "repeats": repeats,
        "expected_count": expected_count, "suite_fingerprint": suite_fingerprint(tasks_file, labels_file),
    }
    if run_dir.exists():
        if not resume:
            raise FileExistsError(f"Run directory exists; use resume=True to continue: {run_dir}")
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume configuration does not match the existing run")
    else:
        if resume:
            raise FileNotFoundError(f"Cannot resume missing run: {run_dir}")
        run_dir.mkdir(parents=True)
        write_json_atomic(config_path, config)

    pending = any(_completed_attempt(run_dir, task["id"], repeat) is None
                  for task in tasks for repeat in range(1, repeats + 1))
    if pending and agent != "baseline" and client is None:
        client = (client_factory or llm.make_client)()

    for task in tasks:
        truth = labels[task["id"]]
        for repeat in range(1, repeats + 1):
            if _completed_attempt(run_dir, task["id"], repeat) is not None:
                continue
            previous = _attempts(run_dir, task["id"], repeat)
            attempt = len(previous) + 1
            row = run_one(task, truth, task_root=tasks_file.parent, agent=agent, model=model,
                          client=client, run_id=run_id, repeat=repeat, run_kind=run_kind)
            row["attempt"] = attempt
            row["trace_file"] = str(_trace_result_path(run_dir, task["id"], repeat, attempt).relative_to(run_dir))
            write_json_atomic(_trace_result_path(run_dir, task["id"], repeat, attempt), row)

    rows = _latest_rows(run_dir, tasks, repeats)
    write_jsonl_atomic(run_dir / "records.jsonl", rows)
    flat_columns = ["run_id", "run_kind", "agent", "model", "task_id", "repeat", "attempt", "status",
                    "task_type", "case_type", "provenance", "tags", "log_file", "expected", "predicted",
                    "correct", "category_correct", "evidence_supported", "latency_s", "tokens", "input_tokens",
                    "output_tokens", "turns", "tool_calls", "request_attempts", "api_retries",
                    "stopped_reason", "error", "trace_file"]
    write_csv(run_dir / "detailed_results.csv", rows, flat_columns)
    summary = _run_summary(rows, config)
    write_json_atomic(run_dir / "summary.json", summary)
    return {"run_dir": run_dir, "config": config, "summary": summary, "records": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the independent 200-task final benchmark.")
    parser.add_argument("--tasks-file", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--labels-file", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--agent", choices=("react", "plan", "baseline"), default="react")
    parser.add_argument("--model", help="Agent model identifier; defaults to DIAGPILOT_MODEL/default model.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--task-ids", help="Comma-separated task IDs for a subset/smoke run.")
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-id", help="Stable ID for resume; generated automatically if omitted.")
    parser.add_argument("--resume", action="store_true", help="Retry missing/error tasks in an existing run.")
    parser.add_argument("--confirm-model-api", action="store_true",
                        help="Required before this command creates an Agent client or sends any model request.")
    args = parser.parse_args()
    if args.agent != "baseline" and not args.confirm_model_api:
        parser.error("Live Agent mode can call an external API; pass --confirm-model-api only after authorization.")
    if args.agent == "baseline" and args.repeats != 1:
        parser.error("Baseline runs once per task.")
    ids = [x.strip() for x in args.task_ids.split(",") if x.strip()] if args.task_ids else None
    try:
        result = run_benchmark(
            tasks_file=args.tasks_file, labels_file=args.labels_file, agent=args.agent,
            model=args.model, repeats=args.repeats, output_dir=args.output_dir,
            run_id=args.run_id, resume=args.resume, task_ids=ids,
            expected_count=args.expected_count,
        )
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Run {result['config']['run_id']}: {result['summary']['completed_records']} completed, "
          f"{result['summary']['error_records']} errors. Results: {result['run_dir']}")


if __name__ == "__main__":
    main()
