"""Generate a deterministic 200-task final benchmark without model calls.

The original 50 tasks and their logs are referenced in place. This script only
writes under evaluation_final/benchmark_200/; it never edits source data.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "evaluation_final" / "benchmark_200"
LOGS = BENCHMARK / "logs"
LABELS_DIR = BENCHMARK / "labels"
SEED = 20261117
QUESTION = (
    "Diagnose the device from the available telemetry. Use only evidence returned by the tools. "
    "If the log does not support a specific diagnosis, return insufficient_evidence."
)
SAMPLE_PERIODS = (1000, 2000, 3000, 5000)
CASE_PLAN = (
    ("normal_noise", 25),
    ("overheat_low", 9),
    ("overheat_moderate", 8),
    ("overheat_severe", 8),
    ("stuck_duration_short", 7),
    ("stuck_duration_medium", 7),
    ("stuck_duration_long", 6),
    ("dropout_short", 8),
    ("dropout_moderate", 9),
    ("dropout_long", 8),
    ("reset_reason_variants", 20),
    ("low_sample_count", 15),
    ("multisensor_normal", 10),
    ("multisensor_dropout", 5),
    ("multisensor_overheat", 5),
)
RESET_REASONS = (
    "SW", "PANIC", "TASK_WDT", "INT_WDT", "WDT", "BROWNOUT",
    "DEEPSLEEP", "UNKNOWN", "OTHER",
)


def boot_event(boot_id: int, reset_reason: str, period_ms: int) -> dict:
    return {
        "type": "event", "boot_id": boot_id, "uptime_ms": 0, "seq": 0,
        "event": "boot", "reset_reason": reset_reason,
        "sample_period_ms": period_ms, "temp_alarm_c": 45.0,
    }


def motion(rng: random.Random, moving: bool) -> tuple[list[float], list[float]]:
    if not moving:
        return [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]
    return (
        [round(rng.uniform(-0.35, 0.35), 4),
         round(rng.uniform(-0.35, 0.35), 4),
         round(rng.uniform(0.75, 1.25), 4)],
        [round(rng.uniform(-8, 8), 4) for _ in range(3)],
    )


def sample(
    rng: random.Random, boot_id: int, seq: int, period_ms: int,
    temp_c: float | None, humidity_pct: float | None,
    *, dht_status: str = "ok", mpu_status: str = "ok", moving: bool = False,
    heap: int | None = None,
) -> dict:
    if dht_status == "read_fail":
        temp_c = humidity_pct = None
    accel, gyro = motion(rng, moving) if mpu_status == "ok" else (None, None)
    return {
        "type": "sample", "boot_id": boot_id, "uptime_ms": seq * period_ms,
        "seq": seq, "temp_c": None if temp_c is None else round(temp_c, 3),
        "humidity_pct": None if humidity_pct is None else round(humidity_pct, 3),
        "accel_g": accel, "gyro_dps": gyro,
        "dht_status": dht_status, "mpu_status": mpu_status,
        "free_heap_bytes": heap if heap is not None else rng.randint(185000, 345000),
    }


def healthy_samples(
    rng: random.Random, count: int, period_ms: int, *, boot_id: int = 1,
    first_seq: int = 1, moving: bool = False, start_temp: float | None = None,
    start_humidity: float | None = None,
) -> list[dict]:
    temp = rng.uniform(21.0, 34.0) if start_temp is None else start_temp
    humidity = rng.uniform(28.0, 66.0) if start_humidity is None else start_humidity
    records = []
    for offset in range(count):
        temp += rng.gauss(0, 0.13)
        humidity = min(75.0, max(20.0, humidity + rng.gauss(0, 0.55)))
        seq = first_seq + offset
        records.append(sample(
            rng, boot_id, seq, period_ms, temp, humidity,
            moving=moving or (offset % 5 in (1, 2)),
        ))
    return records


def generate_case(case_type: str, index: int, rng: random.Random) -> tuple[list[dict], dict]:
    period = rng.choice(SAMPLE_PERIODS)
    boot = boot_event(1, "POWERON", period)
    records: list[dict] = [boot]

    if case_type in ("normal_noise", "multisensor_normal"):
        n = rng.randint(9, 32) if case_type == "normal_noise" else rng.randint(14, 34)
        records.extend(healthy_samples(rng, n, period, moving=case_type == "multisensor_normal"))
        truth = ("normal", None)

    elif case_type.startswith("overheat_") or case_type == "multisensor_overheat":
        if case_type == "overheat_low":
            target = rng.uniform(46.0, 50.0)
        elif case_type == "overheat_moderate":
            target = rng.uniform(51.0, 60.0)
        elif case_type == "overheat_severe":
            target = rng.uniform(61.0, 76.0)
        else:
            target = rng.uniform(48.0, 68.0)
        ramp = rng.randint(8, 16)
        plateau = rng.randint(4, 10)
        start = rng.uniform(29.0, 38.0)
        humidity = rng.uniform(28.0, 60.0)
        for seq in range(1, ramp + plateau + 1):
            # Smooth rise followed by a sustained plateau; each sample is valid.
            fraction = min(1.0, seq / ramp)
            temp = start + fraction * (target - start) + rng.gauss(0, 0.12)
            humidity += rng.gauss(0, 0.35)
            records.append(sample(rng, 1, seq, period, temp, humidity, moving=seq % 4 == 0))
        truth = ("overheating", None)

    elif case_type.startswith("stuck_duration_"):
        freeze_count = {
            "stuck_duration_short": rng.randint(5, 7),
            "stuck_duration_medium": rng.randint(8, 11),
            "stuck_duration_long": rng.randint(12, 17),
        }[case_type]
        warmup = rng.randint(2, 4)
        temp = rng.uniform(22.0, 37.0)
        humidity = rng.uniform(25.0, 68.0)
        for seq in range(1, warmup + 1):
            records.append(sample(rng, 1, seq, period,
                                  temp + seq * 0.17, humidity - seq * 0.31,
                                  moving=seq % 2 == 0))
        frozen_temp = temp + warmup * 0.17
        frozen_humidity = humidity - warmup * 0.31
        for seq in range(warmup + 1, warmup + freeze_count + 1):
            records.append(sample(rng, 1, seq, period, frozen_temp, frozen_humidity,
                                  moving=seq % 2 == 0))
        truth = ("sensor_fault", "stuck")

    elif case_type.startswith("dropout_") or case_type == "multisensor_dropout":
        if case_type == "dropout_short":
            failures = rng.randint(3, 4)
        elif case_type == "dropout_moderate":
            failures = rng.randint(5, 7)
        elif case_type == "dropout_long":
            failures = rng.randint(8, 10)
        else:
            failures = rng.randint(4, 7)
        prefix, suffix = rng.randint(3, 6), rng.randint(3, 7)
        seq = 1
        records.extend(healthy_samples(rng, prefix, period, first_seq=seq, moving=True))
        seq += prefix
        for offset in range(failures):
            mpu_failed = case_type == "multisensor_dropout"
            records.append(sample(
                rng, 1, seq + offset, period, None, None, dht_status="read_fail",
                mpu_status="read_fail" if mpu_failed else "ok", moving=not mpu_failed,
            ))
        seq += failures
        records.extend(healthy_samples(rng, suffix, period, first_seq=seq, moving=True))
        truth = ("sensor_fault", "dropout")

    elif case_type == "reset_reason_variants":
        first_count = rng.randint(4, 12)
        records.extend(healthy_samples(rng, first_count, period, boot_id=1, moving=True))
        reason = RESET_REASONS[(index + rng.randrange(len(RESET_REASONS))) % len(RESET_REASONS)]
        records.append(boot_event(2, reason, period))
        records.extend(healthy_samples(rng, rng.randint(5, 14), period, boot_id=2, moving=True))
        truth = ("unexpected_reset", None)

    elif case_type == "low_sample_count":
        records.extend(healthy_samples(rng, 1 + (index % 2), period, moving=True))
        truth = ("insufficient_evidence", None)

    else:
        raise ValueError(f"Unknown case type: {case_type}")

    return records, {"category": truth[0], "subtype": truth[1]}


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
                for record in records),
        encoding="utf-8", newline="\n",
    )


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    rng = random.Random(SEED)
    source_tasks = load_jsonl(ROOT / "data" / "eval" / "tasks.jsonl")
    if len(source_tasks) != 50:
        raise ValueError(f"Expected original 50 tasks, found {len(source_tasks)}")

    tasks: list[dict] = []
    labels: list[dict] = []
    source_case_ids = ("normal_01", "overheat_01", "stuck_01", "fail_01", "reset_01")
    source_real_labels = {}
    with (ROOT / "data" / "labels" / "ground_truth.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        source_real_labels = {row["case_id"]: row for row in csv.DictReader(stream)}

    # Preserve all original task inputs and point to the original files in place.
    for index, original in enumerate(source_tasks, start=1):
        task_id = original["id"]
        original_log = (ROOT / "data" / "eval" / original["log_file"]).resolve()
        task = {
            "id": task_id,
            "type": original["type"],
            "tags": original["tags"],
            "question": original["question"],
            "log_file": f"../../data/eval/{original['log_file']}",
            "case_type": "original_existing_50",
            "provenance": {
                "origin_set": "existing_50",
                "source_manifest": "data/eval/tasks.jsonl",
                "source_log": f"data/eval/{original['log_file']}",
                "data_class": (
                    "Wokwi capture of simulated fault injection; not physical hardware"
                    if index <= 5 else "previous synthetic benchmark selection"
                ),
            },
        }
        tasks.append(task)
        labels.append({
            "task_id": task_id,
            "category": original["expected"]["category"],
            "subtype": original["expected"].get("subtype"),
            "acceptable": original.get("acceptable", []),
            "provenance": "existing_50",
            "case_type": "original_existing_50",
        })
        if index <= 5:
            source_case = source_real_labels[source_case_ids[index - 1]]
            if not original_log.is_file() or not source_case:
                raise ValueError(f"Missing original source data for {task_id}")

    next_index = 51
    for case_type, count in CASE_PLAN:
        for local_index in range(count):
            task_id = f"t{next_index:03d}"
            records, expected = generate_case(case_type, local_index, rng)
            log_name = f"{task_id}.jsonl"
            write_jsonl(LOGS / log_name, records)
            task = {
                "id": task_id,
                "type": "unanswerable" if expected["category"] == "insufficient_evidence" else "exact",
                "tags": ["synthetic", "final", case_type],
                "question": QUESTION,
                "log_file": f"logs/{log_name}",
                "case_type": case_type,
                "provenance": {
                    "origin_set": "new_synthetic",
                    "generator": "evaluation_final/scripts/generate_benchmark.py",
                    "seed": SEED,
                    "data_class": "generated synthetic telemetry; not a hardware experiment",
                },
            }
            tasks.append(task)
            labels.append({
                "task_id": task_id,
                "category": expected["category"],
                "subtype": expected["subtype"],
                "acceptable": [],
                "provenance": "new_synthetic",
                "case_type": case_type,
            })
            next_index += 1

    BENCHMARK.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    (BENCHMARK / "tasks.jsonl").write_text(
        "".join(json.dumps(task, ensure_ascii=False, separators=(",", ":")) + "\n"
                for task in tasks),
        encoding="utf-8", newline="\n",
    )
    with (LABELS_DIR / "ground_truth.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("task_id", "category", "subtype", "acceptable", "provenance", "case_type"),
            lineterminator="\n",  # same line endings on every OS
        )
        writer.writeheader()
        for label in labels:
            writer.writerow({
                **label,
                "subtype": "" if label["subtype"] is None else label["subtype"],
                "acceptable": json.dumps(label["acceptable"], separators=(",", ":")),
            })
    (BENCHMARK / "generation_manifest.json").write_text(
        json.dumps({
            "task_count": len(tasks),
            "existing_task_count": len(source_tasks),
            "new_synthetic_task_count": len(tasks) - len(source_tasks),
            "random_seed": SEED,
            "case_plan": dict(CASE_PLAN),
            "hardware_experiment": False,
        }, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"Generated {len(tasks)} tasks: {len(source_tasks)} preserved, "
          f"{len(tasks) - len(source_tasks)} new synthetic (seed={SEED}).")


if __name__ == "__main__":
    main()
