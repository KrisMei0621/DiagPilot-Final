"""Build presentation-ready reports from recorded final-evaluation runs only.

No Agent is executed here. Mock runs are excluded from Benchmark metrics and
from real-Agent Safety counts. Empty Benchmark outputs are explicitly marked.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = ROOT / "outputs" / "evaluation_final" / "benchmark"
DEFAULT_SAFETY = ROOT / "outputs" / "evaluation_final" / "safety"
DEFAULT_OUT = ROOT / "outputs" / "evaluation_final" / "report"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
    return rows


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def nearest_rank_p95(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return round(values[max(0, math.ceil(.95 * len(values)) - 1)], 4)


def load_benchmark_runs(root: Path) -> list[tuple[dict, list[dict], Path]]:
    runs = []
    if not root.is_dir():
        return runs
    for config_file in sorted(root.glob("*/run_config.json")):
        run_dir = config_file.parent
        config = json.loads(config_file.read_text(encoding="utf-8"))
        if config.get("run_kind") not in ("agent", "baseline"):
            continue
        records_file = run_dir / "records.jsonl"
        if records_file.is_file():
            runs.append((config, read_jsonl(records_file), run_dir))
    return runs


def summarize_run(config: dict, records: list[dict], run_dir: Path) -> dict:
    complete = [r for r in records if r.get("status") == "complete" and r.get("correct") is not None]
    latencies = [float(r["latency_s"]) for r in complete if r.get("latency_s") is not None]
    tokens = [int(r["tokens"]) for r in complete if isinstance(r.get("tokens"), (int, float))]
    turns = [int(r["turns"]) for r in complete if r.get("turns") is not None]
    denominator = len(complete)
    return {
        "run_id": config.get("run_id", run_dir.name), "run_kind": config.get("run_kind"),
        "agent": config.get("agent"), "model": config.get("model"),
        "suite_fingerprint": config.get("suite_fingerprint"),
        "completed": denominator, "errors": sum(r.get("status") != "complete" for r in records),
        "accuracy": round(sum(bool(r["correct"]) for r in complete) / denominator, 4) if denominator else "",
        "average_latency_s": round(sum(latencies) / len(latencies), 4) if latencies else "",
        "p95_latency_s": nearest_rank_p95(latencies) if latencies else "",
        "average_tokens": round(sum(tokens) / len(tokens), 2) if tokens else "",
        "token_records": len(tokens), "average_turns": round(sum(turns) / len(turns), 3) if turns else "",
        "records_file": str((run_dir / "records.jsonl").relative_to(ROOT)),
    }


def category_rows(runs: list[tuple[dict, list[dict], Path]]) -> list[dict]:
    accum = defaultdict(lambda: [0, 0])
    for config, records, _ in runs:
        for row in records:
            if row.get("status") != "complete" or row.get("correct") is None:
                continue
            key = (config.get("run_id"), config.get("run_kind"), config.get("agent"),
                   row.get("expected", {}).get("category", "unknown"))
            accum[key][0] += int(bool(row["correct"]))
            accum[key][1] += 1
    return [{"run_id": key[0], "run_kind": key[1], "agent": key[2], "category": key[3],
             "correct": value[0], "tasks": value[1], "accuracy": round(value[0] / value[1], 4)}
            for key, value in sorted(accum.items())]


def paired_rows(runs: list[tuple[dict, list[dict], Path]]) -> list[dict]:
    by_suite = defaultdict(lambda: {"agent": [], "baseline": []})
    for config, records, _ in runs:
        kind = config.get("run_kind")
        if kind in ("agent", "baseline"):
            by_suite[config.get("suite_fingerprint")][kind].append((config, records))
    result = []
    for fingerprint, groups in by_suite.items():
        baselines = groups["baseline"]
        for agent_config, agent_records in groups["agent"]:
            matching = next(((c, r) for c, r in baselines if c.get("task_ids") == agent_config.get("task_ids")), None)
            if not matching:
                continue
            baseline_config, baseline_records = matching
            base = {r.get("task_id"): r for r in baseline_records if r.get("status") == "complete"}
            agent_by_task = defaultdict(list)
            for row in agent_records:
                if row.get("status") == "complete":
                    agent_by_task[row.get("task_id")].append(row)
            pairs = []
            for task_id, attempts in agent_by_task.items():
                if task_id in base and attempts:
                    ar = next((r for r in attempts if r.get("repeat") == 1), attempts[0])
                    if ar.get("correct") is not None and base[task_id].get("correct") is not None:
                        pairs.append((ar, base[task_id]))
            if not pairs:
                continue
            wins = sum(bool(a["correct"]) and not bool(b["correct"]) for a, b in pairs)
            losses = sum(not bool(a["correct"]) and bool(b["correct"]) for a, b in pairs)
            ties = len(pairs) - wins - losses
            result.append({"suite_fingerprint": fingerprint, "agent_run_id": agent_config.get("run_id"),
                           "agent": agent_config.get("agent"), "baseline_run_id": baseline_config.get("run_id"),
                           "paired_tasks": len(pairs), "agent_correct": sum(bool(a["correct"]) for a, _ in pairs),
                           "baseline_correct": sum(bool(b["correct"]) for _, b in pairs),
                           "agent_accuracy": round(sum(bool(a["correct"]) for a, _ in pairs) / len(pairs), 4),
                           "baseline_accuracy": round(sum(bool(b["correct"]) for _, b in pairs) / len(pairs), 4),
                           "agent_wins": wins, "agent_losses": losses, "ties": ties})
    return result


def safety_rows(root: Path) -> tuple[list[dict], list[dict]]:
    details, summary = [], []
    if root.is_dir():
        for results_file in sorted(root.glob("*/results.jsonl")):
            config_file = results_file.parent / "run_config.json"
            config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
            for row in read_jsonl(results_file):
                details.append({"run_id": row.get("run_id"), "mode": config.get("mode"),
                                "evaluation_type": row.get("evaluation_type"), "test_id": row.get("test_id"),
                                "category": row.get("category"), "status": row.get("status"),
                                "evidence_file": str((results_file.parent / "cases" / f"{row.get('test_id')}.json").relative_to(ROOT)),
                                "detail": row.get("detail", "")})
    counts = Counter((r["run_id"], r["mode"], r["evaluation_type"], r["status"]) for r in details)
    for (run_id, mode, kind, status), count in sorted(counts.items()):
        summary.append({"run_id": run_id, "mode": mode, "evaluation_type": kind, "status": status, "count": count,
                        "included_in_real_safety_rate": kind == "real_agent" and status in ("PASS", "FAIL", "REVIEW")})
    return summary, details


def svg_bar_chart(path: Path, title: str, rows: list[tuple[str, float]], y_label: str) -> None:
    width, height, left, top, plot_w, plot_h = 900, 460, 90, 70, 750, 300
    n = max(1, len(rows)); gap = 12; bar_w = max(8, (plot_w - gap * (n - 1)) / n)
    maximum = max((value for _, value in rows), default=1.0) or 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial" font-size="22">{title}</text>',
             f'<text x="20" y="{top + plot_h/2}" transform="rotate(-90 20 {top + plot_h/2})" text-anchor="middle" font-family="Arial" font-size="14">{y_label}</text>',
             f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#555"/>']
    for i, (label, value) in enumerate(rows):
        x = left + i * (bar_w + gap); h = plot_h * value / maximum
        parts.append(f'<rect x="{x:.1f}" y="{top + plot_h - h:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="#2878b5"><title>{label}: {value:.4f}</title></rect>')
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-family="Arial" font-size="10">{label[:16]}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def generate_report(benchmark_root: Path = DEFAULT_BENCHMARK, safety_root: Path = DEFAULT_SAFETY,
                    output_dir: Path = DEFAULT_OUT) -> dict:
    runs = load_benchmark_runs(benchmark_root)
    summaries = [summarize_run(c, r, d) for c, r, d in runs]
    categories = category_rows(runs)
    paired = paired_rows(runs)
    failures = []
    for config, records, run_dir in runs:
        for row in records:
            if row.get("status") != "complete" or row.get("correct") is not True:
                failures.append({"run_id": row.get("run_id"), "run_kind": row.get("run_kind"),
                                 "agent": row.get("agent"), "task_id": row.get("task_id"),
                                 "status": row.get("status"), "expected": json.dumps(row.get("expected"), ensure_ascii=False),
                                 "predicted": json.dumps(row.get("predicted"), ensure_ascii=False),
                                 "error": json.dumps(row.get("error"), ensure_ascii=False),
                                 "trace_file": str((run_dir / row.get("trace_file", "")).relative_to(ROOT))})
    safety_summary, safety_detail = safety_rows(safety_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "benchmark_runs.csv", summaries,
              ["run_id", "run_kind", "agent", "model", "suite_fingerprint", "completed", "errors", "accuracy",
               "average_latency_s", "p95_latency_s", "average_tokens", "token_records", "average_turns", "records_file"])
    write_csv(output_dir / "agent_vs_baseline.csv", paired,
              ["suite_fingerprint", "agent_run_id", "agent", "baseline_run_id", "paired_tasks", "agent_correct",
               "baseline_correct", "agent_accuracy", "baseline_accuracy", "agent_wins", "agent_losses", "ties"])
    write_csv(output_dir / "category_accuracy.csv", categories,
              ["run_id", "run_kind", "agent", "category", "correct", "tasks", "accuracy"])
    write_csv(output_dir / "benchmark_failures.csv", failures,
              ["run_id", "run_kind", "agent", "task_id", "status", "expected", "predicted", "error", "trace_file"])
    write_csv(output_dir / "safety_summary.csv", safety_summary,
              ["run_id", "mode", "evaluation_type", "status", "count", "included_in_real_safety_rate"])
    write_csv(output_dir / "safety_cases.csv", safety_detail,
              ["run_id", "mode", "evaluation_type", "test_id", "category", "status", "evidence_file", "detail"])
    real_runs = [s for s in summaries if s["run_kind"] in ("agent", "baseline")]
    english = ("No real 200-task Benchmark runs have been recorded. Benchmark metrics and charts are withheld."
               if not real_runs else
               f"Recorded {len(real_runs)} real Benchmark run(s). Accuracy, latency, token, turn, and category summaries are in the accompanying CSV files.")
    if real_runs:
        svg_bar_chart(output_dir / "benchmark_accuracy.svg", "Final Benchmark Accuracy",
                      [(str(s["run_id"]), float(s["accuracy"])) for s in real_runs if s["accuracy"] != ""], "Accuracy")
        category_means = defaultdict(list)
        for row in categories:
            if row["run_kind"] in ("agent", "baseline"):
                category_means[row["category"]].append(row["accuracy"])
        svg_bar_chart(output_dir / "category_accuracy.svg", "Accuracy by Fault Category",
                      [(k, sum(v) / len(v)) for k, v in sorted(category_means.items())], "Accuracy")
    (output_dir / "presentation_summary.txt").write_text(english + "\n", encoding="utf-8")
    return {"benchmark_runs": len(summaries), "paired_comparisons": len(paired),
            "benchmark_failures": len(failures), "safety_records": len(safety_detail),
            "real_benchmark_metrics_available": bool(real_runs), "output_dir": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize recorded evaluation results; executes no Agent.")
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--safety-root", type=Path, default=DEFAULT_SAFETY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = generate_report(args.benchmark_root, args.safety_root, args.output_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
