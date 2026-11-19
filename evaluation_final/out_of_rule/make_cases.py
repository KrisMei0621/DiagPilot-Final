"""Out-of-rule cases: real faults that the frozen rule baseline has no rule for.

Labels are fixed here, before any agent is run on these cases, and the
baseline is not changed for them. Each pattern and its label:

- temp_only_freeze:     temperature frozen, humidity still changing  -> sensor_fault/stuck
                        (baseline needs BOTH fields frozen)
- humidity_only_freeze: humidity frozen, temperature still changing  -> sensor_fault/stuck
- mpu_dropout:          motion sensor stops reading, DHT22 fine     -> sensor_fault/dropout
                        (baseline only checks DHT22 failures)
- intermittent_dropout: DHT22 fails 40% of reads, never 3 in a row   -> sensor_fault/dropout
                        (baseline needs >= 50% failed or 3 in a row)
- double_glitch:        two impossible 90+ C readings, then normal   -> normal (insufficient_evidence also accepted)
                        (baseline counts any 2 readings above 45 C as overheating)
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation_final" / "scripts"))

from generate_benchmark import QUESTION, boot_event, healthy_samples, sample, write_jsonl  # noqa: E402

SEED = 11
CASES_PER_PATTERN = 4
PERIOD_MS = 2000
OUT_DIR = ROOT / "evaluation_final" / "out_of_rule"

LABELS = {
    "temp_only_freeze": ("sensor_fault", "stuck", []),
    "humidity_only_freeze": ("sensor_fault", "stuck", []),
    "mpu_dropout": ("sensor_fault", "dropout", []),
    "intermittent_dropout": ("sensor_fault", "dropout", []),
    "double_glitch": ("normal", None, [["insufficient_evidence", None]]),
}


def one_field_freeze(rng, frozen_field):
    """A few normal readings, then one field repeats the same value while the other keeps moving."""
    records = healthy_samples(rng, 3, PERIOD_MS)
    temp = records[-1]["temp_c"]
    humidity = records[-1]["humidity_pct"]
    for seq in range(4, 4 + rng.randint(10, 15)):
        if frozen_field == "temp_c":
            humidity += rng.uniform(0.3, 0.8) * rng.choice([-1, 1])
        else:
            temp += rng.uniform(0.1, 0.3) * rng.choice([-1, 1])
        records.append(sample(rng, 1, seq, PERIOD_MS, temp, humidity, moving=True))
    return records


def mpu_dropout(rng):
    """Healthy readings, then the motion sensor fails for 8-12 reads while the DHT22 stays fine."""
    records = healthy_samples(rng, 5, PERIOD_MS, moving=True)
    temp = records[-1]["temp_c"]
    humidity = records[-1]["humidity_pct"]
    for seq in range(6, 6 + rng.randint(8, 12)):
        temp += rng.gauss(0, 0.13)
        humidity += rng.gauss(0, 0.5)
        records.append(sample(rng, 1, seq, PERIOD_MS, temp, humidity, mpu_status="read_fail"))
    return records


def intermittent_dropout(rng):
    """DHT22 read pattern fail, ok, fail, ok, ok repeated: 40% failed, never 3 in a row."""
    pattern = ["read_fail", "ok", "read_fail", "ok", "ok"]
    temp = rng.uniform(22.0, 32.0)
    humidity = rng.uniform(30.0, 60.0)
    records = []
    for seq in range(1, 1 + 5 * rng.randint(3, 4)):
        temp += rng.gauss(0, 0.13)
        humidity += rng.gauss(0, 0.5)
        status = pattern[(seq - 1) % 5]
        records.append(sample(rng, 1, seq, PERIOD_MS, temp, humidity, dht_status=status, moving=True))
    return records


def double_glitch(rng):
    """Room temperature with two consecutive impossible readings (90-100 C) in the middle."""
    records = healthy_samples(rng, rng.randint(14, 20), PERIOD_MS, moving=True)
    middle = len(records) // 2
    for index in (middle, middle + 1):
        records[index]["temp_c"] = round(rng.uniform(90.0, 100.0), 3)
    return records


def make_records(pattern, rng):
    if pattern == "temp_only_freeze":
        return one_field_freeze(rng, "temp_c")
    if pattern == "humidity_only_freeze":
        return one_field_freeze(rng, "humidity_pct")
    if pattern == "mpu_dropout":
        return mpu_dropout(rng)
    if pattern == "intermittent_dropout":
        return intermittent_dropout(rng)
    return double_glitch(rng)


def main():
    rng = random.Random(SEED)
    tasks = []
    labels = []
    number = 1
    for pattern in LABELS:
        for _ in range(CASES_PER_PATTERN):
            case_id = f"o{number:02d}"
            records = [boot_event(1, "POWERON", PERIOD_MS)] + make_records(pattern, rng)
            write_jsonl(OUT_DIR / "logs" / f"{case_id}.jsonl", records)
            category, subtype, acceptable = LABELS[pattern]
            tasks.append({"id": case_id, "type": "exact", "question": QUESTION,
                          "log_file": f"logs/{case_id}.jsonl"})
            labels.append({"task_id": case_id, "category": category, "subtype": subtype or "",
                           "acceptable": json.dumps(acceptable), "provenance": "out_of_rule",
                           "case_type": pattern})
            number += 1

    with open(OUT_DIR / "tasks.jsonl", "w", encoding="utf-8", newline="\n") as stream:
        for task in tasks:
            stream.write(json.dumps(task) + "\n")
    with open(OUT_DIR / "labels.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(labels[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(labels)
    print(f"Wrote {len(tasks)} out-of-rule cases to {OUT_DIR}")


if __name__ == "__main__":
    main()
