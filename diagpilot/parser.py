"""Read a DiagPilot JSONL log into a simple Python object.

The parser never crashes on bad input. Lines that are not valid records
(ESP boot messages, broken JSON, wrong fields) are skipped and counted,
so the agent can see that the log was not clean.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schema" / "telemetry.schema.json"
VALIDATOR = Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))

MAX_LINES = 100_000  # refuse huge files instead of running out of memory


@dataclass
class ParsedLog:
    name: str
    samples: list = field(default_factory=list)   # records with type == "sample"
    events: list = field(default_factory=list)    # records with type == "event"
    skipped: list = field(default_factory=list)   # (line_number, reason) for every rejected line
    seq_gaps: list = field(default_factory=list)  # places where seq jumps inside one boot
    total_lines: int = 0


def load_log(path) -> ParsedLog:
    """Read a .jsonl file and split it into samples, events and skipped lines."""
    path = Path(path)
    log = ParsedLog(name=path.name)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()[:MAX_LINES]

    last_seq = {}  # boot_id -> last seq seen in that boot
    seen = set()   # (boot_id, seq) pairs already read
    for number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        log.total_lines += 1

        # 1. Must be JSON (ESP ROM messages like "rst:0x1 ..." are not)
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            log.skipped.append((number, "not JSON"))
            continue

        # 2. Must match the telemetry schema
        if not isinstance(record, dict) or not VALIDATOR.is_valid(record):
            log.skipped.append((number, "does not match schema"))
            continue

        # 3. Skip exact repeats of a record we already have (same boot and seq)
        boot, seq = record["boot_id"], record["seq"]
        if (boot, seq) in seen:
            log.skipped.append((number, "duplicate of an earlier line"))
            continue
        seen.add((boot, seq))

        # 4. Check that seq goes up by 1 inside the same boot
        if boot in last_seq and seq != last_seq[boot] + 1:
            log.seq_gaps.append({"boot_id": boot, "after_seq": last_seq[boot], "next_seq": seq})
        last_seq[boot] = seq

        if record["type"] == "sample":
            log.samples.append(record)
        else:
            log.events.append(record)

    return log


def ref(record) -> dict:
    """Short pointer to one record, used when tools cite evidence."""
    return {"boot_id": record["boot_id"], "seq": record["seq"], "uptime_ms": record["uptime_ms"]}
