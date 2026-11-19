"""Build a tuning set for improving the agents without touching the 200-task benchmark.

Same case types and generator as benchmark_200, but a different seed, so every
log is new. Agent changes are tuned on this set only; benchmark_200 is run once at the end.
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation_final" / "scripts"))

from generate_benchmark import CASE_PLAN, QUESTION, generate_case, write_jsonl  # noqa: E402

TUNING_SEED = 7  # anything except the benchmark seed 20261117
OUT_DIR = ROOT / "evaluation_final" / "tuning"


def main():
    rng = random.Random(TUNING_SEED)
    tasks = []
    labels = []
    number = 1
    for case_type, count in CASE_PLAN:
        for local_index in range(count):
            task_id = f"u{number:03d}"
            records, expected = generate_case(case_type, local_index, rng)
            write_jsonl(OUT_DIR / "logs" / f"{task_id}.jsonl", records)
            tasks.append({"id": task_id, "type": "exact", "question": QUESTION,
                          "log_file": f"logs/{task_id}.jsonl"})
            labels.append({"task_id": task_id, "category": expected["category"],
                           "subtype": expected["subtype"], "acceptable": "[]",
                           "provenance": "tuning", "case_type": case_type})
            number += 1

    with open(OUT_DIR / "tasks.jsonl", "w", encoding="utf-8", newline="\n") as stream:
        for task in tasks:
            stream.write(json.dumps(task) + "\n")
    with open(OUT_DIR / "labels.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(labels[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(labels)
    print(f"Wrote {len(tasks)} tuning tasks (seed {TUNING_SEED}) to {OUT_DIR}")


if __name__ == "__main__":
    main()
