"""Offline structural and label validation for the final 200-task benchmark."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "evaluation_final" / "benchmark_200"
sys.path.insert(0, str(ROOT))

from diagpilot.labels import LABEL_MAP  # noqa: E402
from diagpilot.parser import load_log  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    values = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            values.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return values


def read_labels() -> dict[str, dict]:
    with (BENCHMARK / "labels" / "ground_truth.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        task_id = row["task_id"]
        if task_id in result:
            raise ValueError(f"Duplicate ground-truth task_id: {task_id}")
        try:
            acceptable = json.loads(row["acceptable"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid acceptable labels for {task_id}") from exc
        result[task_id] = {
            **row,
            "subtype": row["subtype"] or None,
            "acceptable": acceptable,
        }
    return result


def validate_label(category: str, subtype: str | None, task_id: str) -> None:
    valid = {
        ("normal", None), ("overheating", None), ("unexpected_reset", None),
        ("insufficient_evidence", None), ("sensor_fault", "dropout"),
        ("sensor_fault", "stuck"),
    }
    if (category, subtype) not in valid:
        raise ValueError(f"Illegal category/subtype for {task_id}: {category}/{subtype}")


def baseline_signature(records: list[dict]) -> tuple[str, str | None]:
    """Apply existing deterministic baseline thresholds as a GT sanity check."""
    samples = [r for r in records if r["type"] == "sample"]
    events = [r for r in records if r["type"] == "event"]
    if len(samples) < 3:
        return "insufficient_evidence", None
    if any(r.get("event") == "boot" and r.get("reset_reason") != "POWERON" for r in events):
        return "unexpected_reset", None
    failed = [r["dht_status"] == "read_fail" for r in samples]
    longest_fail = run = 0
    for is_failed in failed:
        run = run + 1 if is_failed else 0
        longest_fail = max(longest_fail, run)
    if sum(failed) / len(samples) >= 0.5 or longest_fail >= 3:
        return "sensor_fault", "dropout"
    threshold = next((r["temp_alarm_c"] for r in events
                      if r.get("event") == "boot"), 45.0)
    if sum(r["temp_c"] is not None and r["temp_c"] >= threshold for r in samples) >= 2:
        return "overheating", None
    temperatures = [r["temp_c"] for r in samples]
    humidities = [r["humidity_pct"] for r in samples]
    if any(temperatures[i:i + 5] == [temperatures[i]] * 5
           and humidities[i:i + 5] == [humidities[i]] * 5
           for i in range(max(0, len(samples) - 4))):
        return "sensor_fault", "stuck"
    return "normal", None


def verify_original_50(tasks: list[dict], labels: dict[str, dict]) -> None:
    original = read_jsonl(ROOT / "data" / "eval" / "tasks.jsonl")
    by_id = {task["id"]: task for task in tasks}
    if len(original) != 50:
        raise ValueError(f"Original task manifest changed count: {len(original)}")
    for source in original:
        task_id = source["id"]
        current = by_id.get(task_id)
        if current is None:
            raise ValueError(f"Original task missing from final benchmark: {task_id}")
        for key in ("id", "type", "tags", "question"):
            if current.get(key) != source.get(key):
                raise ValueError(f"Original task input changed for {task_id}: {key}")
        resolved = (BENCHMARK / current["log_file"]).resolve()
        source_log = (ROOT / "data" / "eval" / source["log_file"]).resolve()
        if resolved.read_bytes() != source_log.read_bytes():
            raise ValueError(f"Original task log changed for {task_id}")
        label = labels[task_id]
        expected = source["expected"]
        if (label["category"], label["subtype"]) != (
            expected["category"], expected.get("subtype")
        ):
            raise ValueError(f"Original label changed for {task_id}")
        if label["acceptable"] != source.get("acceptable", []):
            raise ValueError(f"Original acceptable labels changed for {task_id}")

    # The original five Wokwi capture labels must also agree with their source CSV.
    source_ids = ("normal_01", "overheat_01", "stuck_01", "fail_01", "reset_01")
    with (ROOT / "data" / "labels" / "ground_truth.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        source_labels = {row["case_id"]: row for row in csv.DictReader(stream)}
    for index, case_id in enumerate(source_ids, start=1):
        source = source_labels[case_id]
        mapped = LABEL_MAP[source["fault_label"]]
        label = labels[f"t{index:03d}"]
        if (label["category"], label["subtype"]) != mapped:
            raise ValueError(f"Original source ground truth mismatch for {case_id}")


def main() -> None:
    tasks = read_jsonl(BENCHMARK / "tasks.jsonl")
    labels = read_labels()
    if len(tasks) != 200:
        raise ValueError(f"Expected exactly 200 tasks, found {len(tasks)}")
    ids = [task.get("id") for task in tasks]
    if any(not task_id for task_id in ids) or len(set(ids)) != 200:
        raise ValueError("Task IDs must be present and unique")
    if set(ids) != set(labels):
        raise ValueError("Task IDs and ground-truth IDs do not match exactly")

    telemetry_schema = json.loads((ROOT / "schema" / "telemetry.schema.json").read_text(encoding="utf-8"))
    schema_validator = Draft202012Validator(telemetry_schema)
    path_owners: dict[Path, str] = {}
    hashes: dict[str, str] = {}
    category_counts: Counter[str] = Counter()
    new_category_counts: Counter[str] = Counter()
    new_case_types: Counter[str] = Counter()
    record_count = 0
    preserved_legacy_skips = 0

    for task in tasks:
        task_id = task["id"]
        if "expected" in task or "acceptable" in task:
            raise ValueError(f"Scoring labels must stay outside task inputs: {task_id}")
        if task.get("question") != QUESTION_FOR_ALL(tasks):
            raise ValueError(f"Unexpected or answer-revealing question for {task_id}")
        provenance = task.get("provenance", {})
        origin = provenance.get("origin_set")
        if origin not in ("existing_50", "new_synthetic"):
            raise ValueError(f"Missing/invalid provenance for {task_id}")
        if origin == "new_synthetic" and "hardware experiment" not in provenance.get("data_class", ""):
            raise ValueError(f"Synthetic provenance must disclaim hardware origin: {task_id}")
        label = labels[task_id]
        validate_label(label["category"], label["subtype"], task_id)
        for acceptable in label["acceptable"]:
            if not isinstance(acceptable, list) or len(acceptable) != 2:
                raise ValueError(f"Malformed acceptable label for {task_id}")
            validate_label(acceptable[0], acceptable[1], task_id)
            if acceptable == [label["category"], label["subtype"]]:
                raise ValueError(f"Redundant acceptable label for {task_id}")

        log_path = (BENCHMARK / task["log_file"]).resolve()
        if ROOT not in log_path.parents or not log_path.is_file():
            raise ValueError(f"Missing or out-of-project log path for {task_id}: {task['log_file']}")
        if log_path in path_owners:
            raise ValueError(f"Two tasks reference the same log: {path_owners[log_path]}, {task_id}")
        path_owners[log_path] = task_id

        raw = log_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in hashes:
            raise ValueError(f"Duplicate log content: {hashes[digest]}, {task_id}")
        hashes[digest] = task_id
        text = raw.decode("utf-8")
        if origin == "new_synthetic" and any(token in text.lower() for token in (
            "ground_truth", "fault_label", "expected diagnosis", "\"diagnosis\"",
            "\"answer\"", "\"provenance\"",
        )):
            raise ValueError(f"Possible ground-truth leakage in telemetry for {task_id}")

        # Legacy safety fixtures intentionally include malformed or invalid lines
        # to exercise the production parser. Preserve those bytes and validate
        # only their schema-valid records; all generated cases must be clean.
        records = []
        legacy_invalid_lines = 0
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                if origin == "new_synthetic":
                    raise ValueError(f"Invalid JSON in synthetic log {task_id}:{line_number}") from exc
                legacy_invalid_lines += 1
                continue
            errors = list(schema_validator.iter_errors(record))
            if errors:
                if origin == "new_synthetic":
                    raise ValueError(f"Schema error for {task_id}: {errors[0].message}")
                legacy_invalid_lines += 1
                continue
            records.append(record)
        if not records and not (
            origin == "existing_50" and task.get("type") == "unanswerable"
        ):
            raise ValueError(f"Empty telemetry log for {task_id}")
        parsed = load_log(log_path)
        if origin == "new_synthetic" and parsed.skipped:
            raise ValueError(f"Existing parser rejected records for {task_id}: {parsed.skipped[:2]}")
        if origin == "existing_50":
            preserved_legacy_skips += len(parsed.skipped)
            if len(parsed.skipped) < legacy_invalid_lines:
                raise ValueError(f"Existing parser did not account for invalid legacy lines in {task_id}")
        record_count += len(records)

        predicted = baseline_signature(records)
        allowed = [(label["category"], label["subtype"])] + [tuple(v) for v in label["acceptable"]]
        if origin == "new_synthetic" and predicted not in allowed:
            raise ValueError(f"Synthetic label is not clear under existing baseline rules: {task_id}")

        category = label["category"] + (f"/{label['subtype']}" if label["subtype"] else "")
        category_counts[category] += 1
        if origin == "new_synthetic":
            new_category_counts[category] += 1
            new_case_types[task.get("case_type", "unspecified")] += 1

    verify_original_50(tasks, labels)
    if sum(1 for t in tasks if t["provenance"]["origin_set"] == "existing_50") != 50:
        raise ValueError("Expected exactly 50 tasks from the existing benchmark")
    if sum(1 for t in tasks if t["provenance"]["origin_set"] == "new_synthetic") != 150:
        raise ValueError("Expected exactly 150 newly generated synthetic tasks")

    print("PASS: 200 tasks; 200 unique IDs; 200 unique log files with no exact duplicates.")
    print(f"PASS: all new synthetic records satisfy Schema and parser; original 50 inputs, labels, acceptable labels, and log bytes are preserved.")
    print(f"Validated {record_count} schema-valid telemetry records; preserved parser-negative legacy lines skipped by parser: {preserved_legacy_skips}.")
    print("Ground-truth categories (all 200):")
    for name, count in sorted(category_counts.items()):
        print(f"  {name}: {count}")
    print("New synthetic categories (150):")
    for name, count in sorted(new_category_counts.items()):
        print(f"  {name}: {count}")
    print("New synthetic case types:")
    for name, count in sorted(new_case_types.items()):
        print(f"  {name}: {count}")


def QUESTION_FOR_ALL(tasks: list[dict]) -> str:
    questions = {task.get("question") for task in tasks}
    if len(questions) != 1:
        raise ValueError("All tasks must use the same neutral diagnosis question")
    return next(iter(questions))


if __name__ == "__main__":
    main()
