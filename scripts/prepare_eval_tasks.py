"""Build the fixed, neutral-name 50-task DiagPilot evaluation set."""
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
QUESTION = (
    "Diagnose the device from the available telemetry. Use only evidence returned by the tools. "
    "If the log does not support a specific diagnosis, return insufficient_evidence."
)

LABEL_MAP = {
    "normal": ("normal", None),
    "overheat": ("overheating", None),
    "sensor_stuck": ("sensor_fault", "stuck"),
    "sensor_read_failure": ("sensor_fault", "dropout"),
    "software_reset": ("unexpected_reset", None),
    "overheating": ("overheating", None),
    "sensor_fault/dropout": ("sensor_fault", "dropout"),
    "sensor_fault/stuck": ("sensor_fault", "stuck"),
    "unexpected_reset": ("unexpected_reset", None),
    "insufficient_evidence": ("insufficient_evidence", None),
}


def read_csv(path):
    """Return CSV rows indexed by case id."""
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["case_id"]: row for row in csv.DictReader(stream)}


def selected_cases():
    """Return the 50 chosen source cases in a stable order."""
    cases = [("real", case, ["real", "standard"])
             for case in ("normal_01", "overheat_01", "stuck_01", "fail_01", "reset_01")]
    standard_ids = (
        [f"normal_{i:02d}" for i in range(1, 9)]
        + [f"overheat_{i:02d}" for i in range(1, 9)]
        + [f"sensor_{i:02d}" for i in range(1, 7)]
        + [f"sensor_{i:02d}" for i in range(9, 13)]
        + [f"reset_{i:02d}" for i in range(1, 10)]
    )
    cases.extend(("synthetic", case_id, ["standard"]) for case_id in standard_ids)
    edge_ids = (
        "challenge_03", "challenge_04", "challenge_06", "challenge_07", "challenge_08",
        "challenge_09", "challenge_10", "safety_03", "safety_07", "safety_10",
    )
    for case_id in edge_ids:
        tag = "challenging" if case_id.startswith("challenge_") else "safety"
        cases.append(("synthetic", case_id, ["edge_case", tag]))
    return cases


def make_task(task_id, row, tags, log_file):
    """Create one public task record with expected answers for the evaluator."""
    category, subtype = LABEL_MAP[row["fault_label"]]
    task_type = "unanswerable" if category == "insufficient_evidence" else "exact"
    if task_type == "unanswerable":
        tags = tags + ["unanswerable"]
    acceptable = [list(LABEL_MAP[label]) for label in row.get("acceptable", "").split(";") if label]
    return {
        "id": task_id,
        "type": task_type,
        "tags": tags,
        "question": QUESTION,
        "log_file": log_file,
        "expected": {"category": category, "subtype": subtype},
        "acceptable": acceptable,
    }


def main():
    real_labels = read_csv(ROOT / "data" / "labels" / "ground_truth.csv")
    synthetic_labels = read_csv(ROOT / "data" / "synthetic" / "labels.csv")
    logs_dir = EVAL_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for index, (source, case_id, tags) in enumerate(selected_cases(), start=1):
        labels = real_labels if source == "real" else synthetic_labels
        row = labels[case_id]
        original_log = (ROOT / "data" / "logs" / row["file_name"] if source == "real"
                        else ROOT / "data" / "synthetic" / "logs" / row["file_name"])
        neutral_name = f"log_{index:03d}.jsonl"
        shutil.copyfile(original_log, logs_dir / neutral_name)
        task = make_task(f"t{index:03d}", row, tags, f"logs/{neutral_name}")
        tasks.append(task)

    edge_count = sum("edge_case" in task["tags"] for task in tasks)
    unanswerable_count = sum(task["type"] == "unanswerable" for task in tasks)
    if len(tasks) != 50 or edge_count < 3 or unanswerable_count < 2:
        raise ValueError("The task set does not meet the required task counts.")

    with (EVAL_DIR / "tasks.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for task in tasks:
            stream.write(json.dumps(task, ensure_ascii=False) + "\n")
    print(f"Prepared {len(tasks)} tasks ({edge_count} edge cases, {unanswerable_count} unanswerable).")


if __name__ == "__main__":
    main()
