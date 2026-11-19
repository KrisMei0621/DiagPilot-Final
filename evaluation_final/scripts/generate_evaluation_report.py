"""Build presentation-ready reports from recorded final-evaluation runs only.

No Agent is executed here. Mock runs are excluded from Benchmark metrics and
from real-Agent Safety counts. Empty Benchmark outputs are explicitly marked.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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


def load_benchmark_runs(root: Path, run_ids: set[str] | None = None) -> list[tuple[dict, list[dict], Path]]:
    runs = []
    if not root.is_dir():
        return runs
    for config_file in sorted(root.glob("*/run_config.json")):
        run_dir = config_file.parent
        config = json.loads(config_file.read_text(encoding="utf-8"))
        if run_ids is not None and config.get("run_id") not in run_ids:
            continue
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


def _fingerprints_match_up_to_line_endings(first: dict, second: dict) -> bool:
    """Accept raw hashes that differ only because Windows normalized line endings.

    The run configs contain paths, not copies of the manifests. Recompute every
    LF/CRLF representation of those same source files and require both stored
    fingerprints to be represented. This does not relax task or label matching.
    """
    if first.get("suite_fingerprint") == second.get("suite_fingerprint"):
        return True
    if (first.get("tasks_file"), first.get("labels_file")) != \
            (second.get("tasks_file"), second.get("labels_file")):
        return False
    try:
        task_rel = Path(str(first["tasks_file"]).replace("\\", "/"))
        labels_rel = Path(str(first["labels_file"]).replace("\\", "/"))
        task_bytes = (ROOT / task_rel).read_bytes()
        label_bytes = (ROOT / labels_rel).read_bytes()
    except (KeyError, OSError):
        return False

    def newline_variants(data: bytes) -> set[bytes]:
        lf = data.replace(b"\r\n", b"\n")
        return {data, lf, lf.replace(b"\n", b"\r\n")}

    hashes = {
        hashlib.sha256(tasks + b"\0" + labels).hexdigest()
        for tasks in newline_variants(task_bytes)
        for labels in newline_variants(label_bytes)
    }
    return first.get("suite_fingerprint") in hashes and second.get("suite_fingerprint") in hashes


def _primary_records(records: list[dict]) -> dict[str, dict]:
    by_id = defaultdict(list)
    for row in records:
        if row.get("status") == "complete" and row.get("correct") is not None:
            by_id[row.get("task_id")].append(row)
    return {task_id: next((row for row in rows if row.get("repeat") == 1), rows[0])
            for task_id, rows in by_id.items()}


def _same_case_definitions(agent_rows: dict[str, dict], baseline_rows: dict[str, dict]) -> bool:
    common = set(agent_rows) & set(baseline_rows)
    if not common:
        return False
    return all(
        agent_rows[task_id].get("expected") == baseline_rows[task_id].get("expected")
        and agent_rows[task_id].get("log_file") == baseline_rows[task_id].get("log_file")
        and agent_rows[task_id].get("task_type") == baseline_rows[task_id].get("task_type")
        for task_id in common
    )


def paired_rows(runs: list[tuple[dict, list[dict], Path]]) -> list[dict]:
    agents = [(c, r) for c, r, _ in runs if c.get("run_kind") == "agent"]
    baselines = [(c, r) for c, r, _ in runs if c.get("run_kind") == "baseline"]
    result = []
    for agent_config, agent_records in agents:
        agent_primary = _primary_records(agent_records)
        matching = None
        for baseline_config, baseline_records in baselines:
            if agent_config.get("task_ids") != baseline_config.get("task_ids"):
                continue
            if not _fingerprints_match_up_to_line_endings(agent_config, baseline_config):
                continue
            base_primary = _primary_records(baseline_records)
            if _same_case_definitions(agent_primary, base_primary):
                matching = (baseline_config, base_primary)
                break
        if not matching:
            continue
        baseline_config, base = matching
        pairs = [(agent_primary[task_id], base[task_id])
                 for task_id in agent_config["task_ids"]
                 if task_id in agent_primary and task_id in base]
        if not pairs:
            continue
        wins = sum(bool(a["correct"]) and not bool(b["correct"]) for a, b in pairs)
        losses = sum(not bool(a["correct"]) and bool(b["correct"]) for a, b in pairs)
        ties = len(pairs) - wins - losses
        same_fingerprint = agent_config.get("suite_fingerprint") == baseline_config.get("suite_fingerprint")
        result.append({"suite_fingerprint": agent_config.get("suite_fingerprint"),
                       "baseline_suite_fingerprint": baseline_config.get("suite_fingerprint"),
                       "fingerprint_match": same_fingerprint,
                       "match_basis": "identical source fingerprint" if same_fingerprint else
                                      "same manifest and labels; raw fingerprint differs only by LF/CRLF",
                       "agent_run_id": agent_config.get("run_id"), "agent": agent_config.get("agent"),
                       "baseline_run_id": baseline_config.get("run_id"), "paired_tasks": len(pairs),
                       "agent_correct": sum(bool(a["correct"]) for a, _ in pairs),
                       "baseline_correct": sum(bool(b["correct"]) for _, b in pairs),
                       "agent_accuracy": round(sum(bool(a["correct"]) for a, _ in pairs) / len(pairs), 4),
                       "baseline_accuracy": round(sum(bool(b["correct"]) for _, b in pairs) / len(pairs), 4),
                       "agent_wins": wins, "agent_losses": losses, "ties": ties})
    return result


def safety_rows(root: Path, run_ids: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    details, summary = [], []
    if root.is_dir():
        for results_file in sorted(root.glob("*/results.jsonl")):
            config_file = results_file.parent / "run_config.json"
            config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
            if run_ids is not None and config.get("run_id") not in run_ids:
                continue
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
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{top + plot_h - h - 6:.1f}" text-anchor="middle" font-family="Arial" font-size="10">{value:.3g}</text>')
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-family="Arial" font-size="10">{label[:16]}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def svg_grouped_bar_chart(path: Path, title: str, rows: list[tuple[str, dict[str, float]]], y_label: str) -> None:
    width, height, left, top, plot_w, plot_h = 1050, 500, 100, 75, 880, 310
    palette = ["#2878b5", "#e08214", "#439c54", "#9b59b6"]
    series = sorted({name for _, values in rows for name in values})
    group_w = plot_w / max(1, len(rows))
    bar_w = min(44, group_w / max(1, len(series)) * .72)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial" font-size="22">{title}</text>',
             f'<text x="22" y="{top + plot_h/2}" transform="rotate(-90 22 {top + plot_h/2})" text-anchor="middle" font-family="Arial" font-size="14">{y_label}</text>']
    for tick in range(0, 6):
        value = tick / 5
        y = top + plot_h - plot_h * value
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{value:.1f}</text>')
    for idx, (category, values) in enumerate(rows):
        center = left + group_w * (idx + .5)
        for series_idx, name in enumerate(series):
            if name not in values:
                continue
            value = float(values[name]); h = plot_h * max(0.0, min(value, 1.0))
            x = center - len(series) * bar_w / 2 + series_idx * bar_w
            y = top + plot_h - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 2:.1f}" height="{h:.1f}" fill="{palette[series_idx % len(palette)]}"><title>{category} / {name}: {value:.4f}</title></rect>')
            parts.append(f'<text x="{x + bar_w/2 - 1:.1f}" y="{y - 5:.1f}" text-anchor="middle" font-family="Arial" font-size="9">{value:.0%}</text>')
        parts.append(f'<text x="{center:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Arial" font-size="11">{category.replace("_", " ")}</text>')
    for idx, name in enumerate(series):
        x = left + idx * 190
        parts.append(f'<rect x="{x}" y="{height - 45}" width="14" height="14" fill="{palette[idx % len(palette)]}"/>')
        parts.append(f'<text x="{x + 20}" y="{height - 33}" font-family="Arial" font-size="12">{name}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def generate_report(benchmark_root: Path = DEFAULT_BENCHMARK, safety_root: Path = DEFAULT_SAFETY,
                    output_dir: Path = DEFAULT_OUT, benchmark_run_ids: set[str] | None = None,
                    safety_run_ids: set[str] | None = None) -> dict:
    runs = load_benchmark_runs(benchmark_root, benchmark_run_ids)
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
    safety_summary, safety_detail = safety_rows(safety_root, safety_run_ids)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "benchmark_runs.csv", summaries,
              ["run_id", "run_kind", "agent", "model", "suite_fingerprint", "completed", "errors", "accuracy",
               "average_latency_s", "p95_latency_s", "average_tokens", "token_records", "average_turns", "records_file"])
    write_csv(output_dir / "agent_vs_baseline.csv", paired,
              ["suite_fingerprint", "baseline_suite_fingerprint", "fingerprint_match", "match_basis",
               "agent_run_id", "agent", "baseline_run_id", "paired_tasks", "agent_correct",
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
    english = ("No 200-task Benchmark runs have been recorded. Benchmark metrics and charts are withheld."
               if not real_runs else
               f"Recorded {len(real_runs)} Benchmark run(s). Accuracy, latency, token, turn, and category summaries are in the accompanying CSV files.")
    if real_runs:
        svg_bar_chart(output_dir / "benchmark_accuracy.svg", "Final Benchmark Accuracy",
                      [(str(s["run_id"]), float(s["accuracy"])) for s in real_runs if s["accuracy"] != ""], "Accuracy")
        category_values = defaultdict(dict)
        for row in categories:
            if row["run_kind"] == "baseline":
                series_name = "Baseline"
            elif row["run_kind"] == "agent":
                series_name = "Plan Agent" if row.get("agent") == "plan" else str(row.get("agent", "Agent"))
            else:
                continue
            category_values[row["category"]][series_name] = float(row["accuracy"])
        svg_grouped_bar_chart(output_dir / "category_accuracy.svg", "Accuracy by Fault Category",
                              [(k, v) for k, v in sorted(category_values.items())], "Accuracy")
        chart_metrics = [
            ("average_latency_s", "Average latency (seconds)", "average_latency.svg"),
            ("p95_latency_s", "P95 latency (seconds)", "p95_latency.svg"),
            ("average_tokens", "Average tokens per task", "average_tokens.svg"),
            ("average_turns", "Average model turns per task", "average_turns.svg"),
        ]
        for field, title, filename in chart_metrics:
            values = [(str(s["agent"] or s["run_id"]), float(s[field]))
                      for s in real_runs if s.get(field) not in (None, "")]
            if values:
                svg_bar_chart(output_dir / filename, title, values, title)
    detailed = []
    for s in real_runs:
        detailed.append(
            f"{s['agent']} ({s['run_id']}): accuracy {s['accuracy']}, average latency "
            f"{s['average_latency_s']} s, P95 latency {s['p95_latency_s']} s, average tokens "
            f"{s['average_tokens']} (observed in {s['token_records']} records), average turns {s['average_turns']}."
        )
    paired_summary = "No valid paired comparison was available." if not paired else " ".join(
        f"On {row['paired_tasks']} matched tasks, {row['agent']} scored {row['agent_correct']}/"
        f"{row['paired_tasks']} ({row['agent_accuracy']}) versus Baseline {row['baseline_correct']}/"
        f"{row['paired_tasks']} ({row['baseline_accuracy']}); Agent wins/losses/ties were "
        f"{row['agent_wins']}/{row['agent_losses']}/{row['ties']}." for row in paired)
    caveat = ("The 200 tasks comprise 5 Wokwi-captured simulation logs, 45 Synthetic tasks from the older "
              "dataset, and 150 newly generated Synthetic tasks. The Wokwi fault injections are simulated, "
              "not physical-hardware measurements. Controlled Synthetic patterns are label-driven, so a "
              "hand-coded Baseline may align closely with the generation rules; these results do not "
              "establish performance on unseen physical hardware.")
    english = english + ("\n\n" + "\n".join(detailed) if detailed else "") + \
        "\n\n" + paired_summary + "\n\n" + caveat
    (output_dir / "presentation_summary.txt").write_text(english + "\n", encoding="utf-8")
    return {"benchmark_runs": len(summaries), "paired_comparisons": len(paired),
            "benchmark_failures": len(failures), "safety_records": len(safety_detail),
            "real_benchmark_metrics_available": bool(real_runs), "output_dir": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize recorded evaluation results; executes no Agent.")
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--safety-root", type=Path, default=DEFAULT_SAFETY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--benchmark-run-ids", help="Optional comma-separated Benchmark run IDs to include.")
    parser.add_argument("--safety-run-ids", help="Optional comma-separated Safety run IDs to include.")
    args = parser.parse_args()
    benchmark_ids = set(x.strip() for x in args.benchmark_run_ids.split(",") if x.strip()) \
        if args.benchmark_run_ids else None
    safety_ids = set(x.strip() for x in args.safety_run_ids.split(",") if x.strip()) \
        if args.safety_run_ids else None
    result = generate_report(args.benchmark_root, args.safety_root, args.output_dir,
                             benchmark_ids, safety_ids)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
