"""Run the DiagPilot assignment evaluation without changing the original logs.

Offline baseline: py scripts/run_harness.py baseline
Agent smoke test: py scripts/run_harness.py agent --tasks t001,t002 --repeats 1
Full agent run:   py scripts/run_harness.py agent --repeats 3 --confirm-full
"""
import argparse
import csv
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagpilot import agent_plan, agent_react, baseline, llm  # noqa: E402
from diagpilot.evaluate import score  # noqa: E402
from diagpilot.parser import load_log  # noqa: E402

TASKS_FILE = ROOT / "data" / "eval" / "tasks.jsonl"
OUTPUT_DIR = ROOT / "outputs" / "eval"


def load_tasks(task_ids=None):
    """Read task metadata. Expected answers stay in this evaluator, not the agent prompt."""
    tasks = []
    with TASKS_FILE.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                task = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on tasks.jsonl line {line_number}: {exc}") from exc
            for key in ("id", "type", "question", "log_file", "expected"):
                if key not in task:
                    raise ValueError(f"Task on line {line_number} is missing '{key}'")
            tasks.append(task)

    if len(tasks) != 50:
        raise ValueError(f"Expected exactly 50 tasks, found {len(tasks)}")
    ids = [task["id"] for task in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Task ids must be unique")
    if task_ids:
        wanted = set(task_ids)
        missing = wanted - set(ids)
        if missing:
            raise ValueError(f"Unknown task ids: {', '.join(sorted(missing))}")
        tasks = [task for task in tasks if task["id"] in wanted]
    return tasks


def score_output(log, output, task):
    """Score an answer against evaluator-only labels and existing evidence checks."""
    expected = task["expected"]
    truth = {
        "category": expected["category"],
        "subtype": expected.get("subtype"),
        "acceptable": [tuple(item) for item in task.get("acceptable", [])],
    }
    return score(log, output, truth)


def run_one(method, agent_name, task, client):
    """Run one task and return the raw agent or baseline output with score and timing."""
    log_path = (ROOT / "data" / "eval" / task["log_file"]).resolve()
    eval_root = (ROOT / "data" / "eval").resolve()
    if eval_root not in log_path.parents:
        raise ValueError(f"Task log must stay inside data/eval: {task['log_file']}")
    log = load_log(log_path)
    log.name = task["id"]  # The source label and original filename are hidden from the agent.

    if method == "baseline":
        start = time.perf_counter()
        output = baseline.diagnose(log)
        output["stats"] = {
            "model_calls": 0,
            "tool_calls": len(output["trace"]),
            "input_tokens": 0,
            "output_tokens": 0,
            "usage_calls": 0,
            "invalid_submits": 0,
            "latency_s": round(time.perf_counter() - start, 4),
        }
    elif agent_name == "plan":
        output = agent_plan.diagnose(log, client, question=task["question"])
    else:
        output = agent_react.diagnose(log, client, question=task["question"])

    result = score_output(log, output, task)
    output["score"] = result
    return output


def metric_summary(rows):
    """Calculate accuracy, turns, latency, P95 latency, and total tokens per run."""
    rows = [row for row in rows if row.get("stopped_reason") != "api_error"]
    if not rows:
        return {"task_count": 0, "correct": "N/A", "accuracy": "N/A", "average_turns": "N/A",
                "average_tool_calls": "N/A", "average_latency_s": "N/A",
                "p95_latency_s": "N/A", "average_tokens": "N/A"}
    latencies = sorted(float(row["latency_s"]) for row in rows)
    p95_index = max(0, math.ceil(0.95 * len(latencies)) - 1)
    token_values = [row["tokens"] for row in rows]
    average_tokens = (round(sum(int(value) for value in token_values) / len(token_values), 2)
                      if all(str(value).isdigit() for value in token_values) else "N/A")
    return {
        "task_count": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "accuracy": round(sum(row["correct"] for row in rows) / len(rows), 4),
        "average_turns": round(sum(int(row["turns"]) for row in rows) / len(rows), 3),
        "average_tool_calls": round(sum(int(row["tool_calls"]) for row in rows) / len(rows), 3),
        "average_latency_s": round(sum(latencies) / len(latencies), 4),
        "p95_latency_s": round(latencies[p95_index], 4),
        "average_tokens": average_tokens,
    }


def write_csv(path, rows, columns):
    """Write a list of result dictionaries using a fixed, readable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_latest_baseline(task_ids):
    """Load the most recent full baseline result when it matches the selected tasks."""
    path = OUTPUT_DIR / "baseline_detailed.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row["task_id"]: row for row in rows}
    if set(indexed) == set(task_ids):
        return rows
    return []


def load_or_create_run_config(run_dir, config, resume):
    """Check that a resumed run uses the same tasks, model, and repeat count."""
    path = run_dir / "run_config.json"
    if resume:
        if not path.exists():
            raise ValueError(f"Cannot resume: missing run config at {path}")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != config:
            raise ValueError("Resume settings do not match the saved run configuration")
    else:
        if run_dir.exists():
            raise ValueError(f"Run directory already exists: {run_dir}; use --resume with its run id")
        run_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def archive_api_error(raw_path):
    """Keep an earlier failed API attempt before retrying it in a resumed run."""
    attempt = 1
    while raw_path.with_name(f"{raw_path.stem}_error_{attempt}.json").exists():
        attempt += 1
    raw_path.replace(raw_path.with_name(f"{raw_path.stem}_error_{attempt}.json"))


def make_row(method, run_id, task, repeat, output):
    """Convert a raw run into one CSV row without dropping the detailed JSON trace."""
    diagnosis = output["diagnosis"]
    stats = output["stats"]
    usage_complete = (method == "baseline" or
                      (stats["model_calls"] > 0 and stats.get("usage_calls", 0) == stats["model_calls"]))
    input_tokens = stats["input_tokens"] if usage_complete else "N/A"
    output_tokens = stats["output_tokens"] if usage_complete else "N/A"
    total_tokens = stats["input_tokens"] + stats["output_tokens"] if usage_complete else "N/A"
    return {
        "method": method,
        "run_id": run_id,
        "task_id": task["id"],
        "repeat": repeat,
        "task_type": task["type"],
        "tags": ";".join(task.get("tags", [])),
        "expected": json.dumps(task["expected"], sort_keys=True),
        "actual": json.dumps({"category": diagnosis["category"], "subtype": diagnosis["subtype"]}, sort_keys=True),
        "diagnosis_signature": json.dumps(diagnosis, sort_keys=True),
        "correct": "N/A" if output.get("stopped_reason") == "api_error" else output["score"]["correct"],
        "evidence_supported": "N/A" if output.get("stopped_reason") == "api_error"
                             else output["score"]["evidence_supported"],
        "turns": stats["model_calls"],
        "request_attempts": stats.get("request_attempts", stats["model_calls"]),
        "api_retries": stats.get("api_retries", 0),
        "tool_calls": stats["tool_calls"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usage_calls": stats.get("usage_calls", 0),
        "tokens": total_tokens,
        "latency_s": stats["latency_s"],
        "model": f"{llm.PROVIDER}:{llm.MODEL}" if method == "agent" else "N/A",
        "stopped_reason": output.get("stopped_reason", "N/A"),
        "api_error": json.dumps(stats["api_error"], sort_keys=True) if stats.get("api_error") else "",
        "trace_file": "",
    }


def write_failure_analysis(path, rows, raw_by_key):
    """Save one observed failure with its real answer and full tool trace for review."""
    rows = [row for row in rows if row.get("stopped_reason") != "api_error"]
    failed = next((row for row in rows if not row["correct"]), None)
    if not failed:
        path.write_text(
            "# Failure Analysis\n\nNo incorrect result was recorded in this run. "
            "A real agent failure analysis will be added if a later run contains a failure.\n",
            encoding="utf-8")
        return
    output = raw_by_key[(failed["task_id"], int(failed["repeat"]))]
    path.write_text(
        "# Failure Analysis\n\n"
        f"- Task: {failed['task_id']}\n"
        f"- Method: {failed['method']}\n"
        f"- Expected: `{failed['expected']}`\n"
        f"- Actual: `{failed['actual']}`\n"
        f"- Evidence supported: `{failed['evidence_supported']}`\n\n"
        "## Observed trace\n\n"
        "```json\n" + json.dumps(output["trace"], indent=2) + "\n```\n\n"
        "## Why it failed\n\n"
        "Review the saved trace and add a short explanation based on the actual tool results.\n",
        encoding="utf-8")


def write_reliability(path, agent_rows, repeat_count):
    """Summarize pass@3, pass^3, and answer changes for repeated agent runs."""
    agent_rows = [row for row in agent_rows if row.get("stopped_reason") != "api_error"]
    rows = []
    by_task = {}
    for row in agent_rows:
        by_task.setdefault(row["task_id"], []).append(row)
    for task_id, attempts in sorted(by_task.items()):
        attempts.sort(key=lambda item: int(item["repeat"]))
        outputs = {row["diagnosis_signature"] for row in attempts}
        correctness = [str(row["correct"]).lower() == "true" if isinstance(row["correct"], str)
                      else bool(row["correct"]) for row in attempts]
        rows.append({
            "task_id": task_id,
            "runs_completed": len(attempts),
            "pass_at_3": any(correctness) if repeat_count == 3 and len(attempts) == 3 else "N/A",
            "pass_all_3": all(correctness) if repeat_count == 3 and len(attempts) == 3 else "N/A",
            "answer_changed": len(outputs) > 1 if len(attempts) > 1 else "N/A",
            "correctness_flipped": len(set(correctness)) > 1 if len(attempts) > 1 else "N/A",
            "correctness_by_run": ";".join(str(value).lower() for value in correctness),
            "answers_by_run": " | ".join(row["diagnosis_signature"] for row in attempts),
        })
    columns = ["task_id", "runs_completed", "pass_at_3", "pass_all_3", "answer_changed",
               "correctness_flipped", "correctness_by_run", "answers_by_run"]
    write_csv(path, rows, columns)
    return rows


def write_evaluation_summary(path, summary, reliability, repeat_count):
    """Write a short student-style report from the measured result files."""
    baseline = summary["baseline"]
    agent = summary["agent_first_run"]

    def metric_text(metrics, key, suffix=""):
        value = metrics.get(key, "N/A")
        return "N/A" if value == "N/A" else f"{value}{suffix}"

    base_accuracy = (f"{baseline['correct']}/{baseline['task_count']} ({baseline['accuracy']:.1%})"
                     if baseline.get("task_count") else "N/A")
    agent_accuracy = (f"{agent['correct']}/{agent['task_count']} ({agent['accuracy']:.1%})"
                      if agent.get("task_count") else "N/A")
    pass_at_3 = sum(row["pass_at_3"] is True for row in reliability)
    pass_all_3 = sum(row["pass_all_3"] is True for row in reliability)
    reliability_text = (f"pass@3 = {pass_at_3}/{len(reliability)}; pass^3 = {pass_all_3}/{len(reliability)}"
                        if summary["reliability"]["task_count"] != "N/A"
                        else "N/A until three real Agent runs per task are complete")
    changed = [row["task_id"] for row in reliability if row["answer_changed"] is True]
    changed_text = (", ".join(changed) if changed else "None recorded"
                    if summary["reliability"]["task_count"] != "N/A" else "N/A")
    if not agent.get("task_count"):
        scope_note = "I have not run the Agent, so its results are N/A."
    elif agent["task_count"] < 50:
        scope_note = (f"I ran an Agent smoke test on {agent['task_count']} tasks. "
                      "This is not the full assignment evaluation.")
    elif repeat_count == 3:
        scope_note = "I ran the Agent three times on all 50 tasks; the table shows its first run."
    else:
        scope_note = "I ran the Agent once on all 50 tasks; three-run reliability is still pending."

    text = (
        "# Evaluation Summary\n\n"
        "## Method\n\n"
        "I prepared 50 unique telemetry tasks from five Wokwi captures and 45 synthetic logs. "
        "The suite contains 10 tagged edge cases and 2 unanswerable cases. I kept the expected "
        "answers in the evaluator and used neutral log names in the Agent input. The same task "
        "files are used by the Rule Baseline and the selected Agent. The side-by-side Agent "
        "metrics use its first run; repeated runs are used for reliability.\n\n"
        "## Results\n\n"
        "| Metric | Rule Baseline | Agent |\n|---|---:|---:|\n"
        f"| Accuracy | {base_accuracy} | {agent_accuracy} |\n"
        f"| Average turns | {metric_text(baseline, 'average_turns')} | {metric_text(agent, 'average_turns')} |\n"
        f"| Average latency (s) | {metric_text(baseline, 'average_latency_s')} | {metric_text(agent, 'average_latency_s')} |\n"
        f"| P95 latency (s) | {metric_text(baseline, 'p95_latency_s')} | {metric_text(agent, 'p95_latency_s')} |\n"
        f"| Average tokens | {metric_text(baseline, 'average_tokens')} | {metric_text(agent, 'average_tokens')} |\n"
        f"| pass@3 / pass^3 | N/A | {reliability_text} |\n\n"
        f"Tasks with different Agent answers across repeats: {changed_text}.\n\n"
        "Average turns counts model calls, so the non-agent Baseline has zero model turns. "
        "The Baseline uses five fixed tool calls per task. P95 uses the nearest-rank definition.\n\n"
        "## Failure analysis\n\n"
        "The failure-analysis file records the first observed incorrect answer and its tool trace, "
        "if the run contains one. I review the reason against that trace.\n\n"
        "## Limitations\n\n"
        "The test set contains synthetic logs and simulated Wokwi captures. It does not establish "
        f"performance on physical ESP32 hardware. {scope_note}\n"
    )
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate DiagPilot on the fixed 50-task suite.")
    parser.add_argument("mode", choices=["baseline", "agent"])
    parser.add_argument("--agent", choices=["plan", "react"], default="plan")
    parser.add_argument("--tasks", help="Comma-separated task ids; useful for an agent smoke test.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resume", metavar="RUN_ID",
                        help="Resume a saved run id after an API or rate-limit error.")
    parser.add_argument("--confirm-full", action="store_true",
                        help="Required for an explicit full 50-task Agent run after cost review.")
    args = parser.parse_args()
    if args.repeats < 1 or (args.mode == "baseline" and args.repeats != 1):
        parser.error("Baseline runs once; agent repeats must be at least 1.")
    if args.resume and args.mode != "agent":
        parser.error("--resume is only supported for Agent runs.")

    requested = [value.strip() for value in args.tasks.split(",") if value.strip()] if args.tasks else None
    tasks = load_tasks(requested)
    if args.mode == "agent" and len(tasks) == 50 and not args.confirm_full:
        parser.error("Full-suite agent runs require --confirm-full after cost review.")

    run_id = args.resume or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not re.fullmatch(r"\d{8}_\d{6}(?:_\d{6})?", run_id):
        parser.error("RUN_ID must be copied exactly from the earlier harness output.")
    run_dir = OUTPUT_DIR / "runs" / run_id
    config = {"mode": args.mode, "agent": args.agent if args.mode == "agent" else "N/A",
              "provider": llm.PROVIDER if args.mode == "agent" else "N/A",
              "model": llm.MODEL if args.mode == "agent" else "N/A",
              "task_ids": [task["id"] for task in tasks], "repeats": args.repeats}
    load_or_create_run_config(run_dir, config, bool(args.resume))
    raw_by_key = {}
    rows = []
    client = None
    if args.mode == "agent":
        client = llm.make_client()  # API calls occur only in explicit agent mode.

    print(f"Run {run_id}: {args.mode}, {len(tasks)} tasks, repeats={args.repeats}")
    interrupted = False
    for task in tasks:
        for repeat in range(1, args.repeats + 1):
            raw_path = run_dir / args.mode / task["id"] / f"run_{repeat}.json"
            if args.resume and raw_path.exists():
                saved_output = json.loads(raw_path.read_text(encoding="utf-8"))
                if saved_output.get("stopped_reason") != "api_error":
                    output = saved_output
                    row = make_row(args.mode, run_id, task, repeat, output)
                    row["trace_file"] = str(raw_path.relative_to(ROOT))
                    rows.append(row)
                    raw_by_key[(task["id"], repeat)] = output
                    continue
                archive_api_error(raw_path)

            output = run_one(args.mode, args.agent, task, client)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
            row = make_row(args.mode, run_id, task, repeat, output)
            row["trace_file"] = str(raw_path.relative_to(ROOT))
            rows.append(row)
            raw_by_key[(task["id"], repeat)] = output
            print(f"{task['id']} run {repeat}: correct={row['correct']} "
                  f"turns={row['turns']} tokens={row['tokens']} latency={row['latency_s']}s")
            if output.get("stopped_reason") == "api_error":
                interrupted = True
                break
        if interrupted:
            break

    columns = ["method", "run_id", "task_id", "repeat", "task_type", "tags", "expected", "actual",
               "diagnosis_signature",
               "correct", "evidence_supported", "turns", "request_attempts", "api_retries",
               "tool_calls", "input_tokens", "output_tokens", "usage_calls",
               "tokens", "latency_s", "model", "stopped_reason", "api_error", "trace_file"]
    detailed_path = OUTPUT_DIR / f"detailed_results_{run_id}.csv"
    write_csv(detailed_path, rows, columns)

    if args.mode == "baseline":
        write_csv(OUTPUT_DIR / "baseline_detailed.csv", rows, columns)
        baseline_summary = metric_summary(rows)
        agent_summary = {"task_count": 0, "accuracy": "N/A", "average_turns": "N/A",
                         "correct": "N/A", "average_tool_calls": "N/A",
                         "average_latency_s": "N/A", "p95_latency_s": "N/A", "average_tokens": "N/A"}
        agent_all_repeats = agent_summary
    else:
        baseline_rows = read_latest_baseline([task["id"] for task in tasks])
        if baseline_rows:
            write_csv(OUTPUT_DIR / "detailed_results.csv", baseline_rows + rows, columns)
        else:
            write_csv(OUTPUT_DIR / "detailed_results.csv", rows, columns)
        baseline_summary = metric_summary([
            {**row, "correct": str(row["correct"]).lower() == "true",
             "turns": int(row["turns"]), "tool_calls": int(row["tool_calls"]),
             "tokens": row["tokens"], "latency_s": float(row["latency_s"])}
            for row in baseline_rows
        ]) if baseline_rows else {"accuracy": "N/A", "average_turns": "N/A", "correct": "N/A",
                                  "average_tool_calls": "N/A",
                                  "average_latency_s": "N/A", "p95_latency_s": "N/A",
                                  "average_tokens": "N/A", "task_count": 0}
        agent_summary = metric_summary([row for row in rows if int(row["repeat"]) == 1])
        agent_all_repeats = metric_summary(rows)

    summary = {"run_id": run_id, "suite_tasks": 50, "tasks_requested": len(tasks), "tasks_run": len(rows),
               "repeats": args.repeats,
               "agent": args.agent if args.mode == "agent" else "N/A",
               "agent_provider": llm.PROVIDER if args.mode == "agent" else "N/A",
               "agent_model": llm.MODEL if args.mode == "agent" else "N/A",
               "baseline": baseline_summary, "agent_first_run": agent_summary,
               "agent_all_repeats": agent_all_repeats,
               "note": "Agent fields are N/A until a real agent run is performed." if args.mode == "baseline"
                       else ("Stopped after an API error; resume with the same run id."
                             if interrupted else
                             "Accuracy uses the expected category/subtype and listed acceptable answers.")}
    summary_text = json.dumps(summary, indent=2)
    (OUTPUT_DIR / f"summary_results_{run_id}.json").write_text(summary_text, encoding="utf-8")
    (OUTPUT_DIR / "summary_results.json").write_text(summary_text, encoding="utf-8")
    summary_rows = []
    for method, metrics in (("baseline", baseline_summary), ("agent", agent_summary)):
        summary_rows.append({"method": method, **metrics,
                             "model": f"{llm.PROVIDER}:{llm.MODEL}" if method == "agent" and args.mode == "agent" else "N/A",
                             "pass_at_3": "N/A", "pass_all_3": "N/A",
                             "answer_changed_tasks": "N/A", "correctness_flipped_tasks": "N/A"})
    summary_columns = ["method", "model", "task_count", "correct", "accuracy", "average_turns",
                       "average_tool_calls", "average_latency_s", "p95_latency_s", "average_tokens",
                       "pass_at_3", "pass_all_3", "answer_changed_tasks", "correctness_flipped_tasks"]
    write_csv(OUTPUT_DIR / f"summary_results_{run_id}.csv", summary_rows, summary_columns)
    write_csv(OUTPUT_DIR / "summary_results.csv", summary_rows, summary_columns)

    agent_rows = rows if args.mode == "agent" else []
    reliability = write_reliability(OUTPUT_DIR / f"reliability_results_{run_id}.csv", agent_rows, args.repeats)
    reliability_rows = reliability
    reliability_columns = ["task_id", "runs_completed", "pass_at_3", "pass_all_3", "answer_changed",
                           "correctness_flipped", "correctness_by_run", "answers_by_run"]
    write_csv(OUTPUT_DIR / "reliability_results.csv", reliability_rows, reliability_columns)
    reliability_complete = (args.mode == "agent" and len(tasks) == 50 and args.repeats == 3
                            and len(reliability) == 50
                            and all(row["runs_completed"] == 3 for row in reliability))
    changed_tasks = [row["task_id"] for row in reliability if row["answer_changed"] is True]
    flipped_tasks = [row["task_id"] for row in reliability if row["correctness_flipped"] is True]
    reliability_summary = {
        "task_count": len(reliability) if reliability_complete else "N/A",
        "pass_at_3_count": sum(row["pass_at_3"] is True for row in reliability) if reliability_complete else "N/A",
        "pass_at_3_rate": round(sum(row["pass_at_3"] is True for row in reliability) / len(reliability), 4)
                           if reliability_complete else "N/A",
        "pass_all_3_count": sum(row["pass_all_3"] is True for row in reliability) if reliability_complete else "N/A",
        "pass_all_3_rate": round(sum(row["pass_all_3"] is True for row in reliability) / len(reliability), 4)
                           if reliability_complete else "N/A",
        "answer_changed_tasks": changed_tasks if reliability_complete else "N/A",
        "correctness_flipped_tasks": flipped_tasks if reliability_complete else "N/A",
    }
    summary["reliability"] = reliability_summary
    summary_text = json.dumps(summary, indent=2)
    (OUTPUT_DIR / f"summary_results_{run_id}.json").write_text(summary_text, encoding="utf-8")
    (OUTPUT_DIR / "summary_results.json").write_text(summary_text, encoding="utf-8")
    summary_rows[1].update({
        "pass_at_3": reliability_summary["pass_at_3_rate"],
        "pass_all_3": reliability_summary["pass_all_3_rate"],
        "answer_changed_tasks": ";".join(changed_tasks) if reliability_complete else "N/A",
        "correctness_flipped_tasks": ";".join(flipped_tasks) if reliability_complete else "N/A",
    })
    write_csv(OUTPUT_DIR / f"summary_results_{run_id}.csv", summary_rows, summary_columns)
    write_csv(OUTPUT_DIR / "summary_results.csv", summary_rows, summary_columns)
    write_failure_analysis(OUTPUT_DIR / f"failure_analysis_{run_id}.md", rows, raw_by_key)
    (OUTPUT_DIR / "failure_analysis.md").write_text(
        (OUTPUT_DIR / f"failure_analysis_{run_id}.md").read_text(encoding="utf-8"), encoding="utf-8")
    write_evaluation_summary(OUTPUT_DIR / "evaluation_summary.md", summary, reliability, args.repeats)
    print(f"Saved raw runs and reports under {OUTPUT_DIR.relative_to(ROOT)}")
    if interrupted:
        print("Stopped after an API error. Saved results are preserved.")
        last_key = (rows[-1]["task_id"], int(rows[-1]["repeat"]))
        api_error = raw_by_key[last_key].get("stats", {}).get("api_error") or {}
        if api_error.get("status_code") == 429:
            if api_error.get("daily_quota"):
                print("Groq daily quota appears exhausted. Wait for its reset before resuming.")
            else:
                print("Groq rate limit persisted after bounded retries; the saved run can be resumed.")
            print(api_error.get("message", "Check the saved API error details."))
        full_flag = " --confirm-full" if len(tasks) == 50 else ""
        print(f"Resume with: py -3.12 scripts/run_harness.py agent --agent {args.agent} "
              f"--tasks {','.join(task['id'] for task in tasks)} --repeats {args.repeats}"
              f"{full_flag} --resume {run_id}")
        raise SystemExit(2)
    if args.mode == "agent" and len(tasks) == 50 and args.repeats == 3 and not interrupted:
        completed = sum(row["runs_completed"] == 3 for row in reliability)
        pass_at_3 = sum(row["pass_at_3"] is True for row in reliability)
        pass_all_3 = sum(row["pass_all_3"] is True for row in reliability)
        print(f"Reliability: pass@3={pass_at_3}/{completed}; pass^3={pass_all_3}/{completed}")


if __name__ == "__main__":
    main()
