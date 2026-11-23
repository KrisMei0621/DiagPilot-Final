"""The five read-only diagnostic tools.

Every tool takes a ParsedLog (plus optional arguments) and returns a plain
dict that can be turned into JSON. Tools only report facts and cite records
by boot_id / seq / uptime_ms. Deciding what the facts mean is the job of the
agent (or the rule baseline).
"""
from jsonschema import Draft202012Validator

from diagpilot.parser import ParsedLog, ref

DEFAULT_TEMP_ALARM_C = 45.0  # same default as the firmware

RESET_REASON_MEANING = {
    "POWERON": "normal power-on",
    "SW": "software restart (esp_restart called)",
    "PANIC": "firmware crash (exception or abort)",
    "TASK_WDT": "task watchdog: a task stopped responding",
    "INT_WDT": "interrupt watchdog: interrupts blocked too long",
    "WDT": "other watchdog reset",
    "BROWNOUT": "supply voltage dropped too low",
    "DEEPSLEEP": "wake-up from deep sleep",
    "UNKNOWN": "reason not reported",
    "OTHER": "reason not in this list",
}


# ---------------------------------------------------------------- helpers

def _rounded(value, digits=2):
    if value is None:
        return None
    if isinstance(value, list):
        return [round(v, digits) for v in value]
    return round(value, digits)


def _longest_run(samples, check):
    """Find the longest run of consecutive samples where check(prev, cur) is True.

    Returns (length, first_sample, last_sample). A run of 1 means nothing repeated.
    """
    best = (0, None, None)
    start = None
    length = 0
    prev = None
    for s in samples:
        if prev is not None and prev["boot_id"] == s["boot_id"] and check(prev, s):
            length += 1
        else:
            start, length = s, 1
        if length > best[0]:
            best = (length, start, s)
        prev = s
    return best


def _boot_event(log: ParsedLog):
    for e in log.events:
        if e["event"] == "boot":
            return e
    return None


# ---------------------------------------------------------------- tool 1

def parse_logs(log: ParsedLog) -> dict:
    """Overview of the log: size, boots, sample period, data-quality problems."""
    boot_ids = sorted({r["boot_id"] for r in log.samples + log.events})
    first = min(log.samples + log.events, key=lambda r: (r["boot_id"], r["seq"]), default=None)

    # sample period: from the boot event if present, otherwise the typical gap between samples
    boot = _boot_event(log)
    if boot:
        period_ms, period_source = boot["sample_period_ms"], "boot event"
    else:
        gaps = sorted(b["uptime_ms"] - a["uptime_ms"]
                      for a, b in zip(log.samples, log.samples[1:]) if a["boot_id"] == b["boot_id"])
        period_ms = gaps[len(gaps) // 2] if gaps else None
        period_source = "median gap between samples"

    event_counts = {}
    for e in log.events:
        event_counts[e["event"]] = event_counts.get(e["event"], 0) + 1

    span_s = None
    if log.samples:
        span_s = round((log.samples[-1]["uptime_ms"] - log.samples[0]["uptime_ms"]) / 1000, 1)

    return {
        "log_id": log.model_id,
        "total_lines": log.total_lines,
        "valid_samples": len(log.samples),
        "valid_events": len(log.events),
        "event_counts": event_counts,
        "skipped_lines": len(log.skipped),
        "skipped_examples": [{"line": n, "reason": why} for n, why in log.skipped[:5]],
        "boot_ids": boot_ids,
        "starts_with_boot_event": bool(first and first["type"] == "event" and first["event"] == "boot"),
        "first_record": ref(first) if first else None,
        "sample_period_ms": period_ms,
        "sample_period_source": period_source,
        "time_span_s": span_s,
        "seq_gaps": log.seq_gaps,
    }


# ---------------------------------------------------------------- tool 2

def analyze_temperature_trend(log: ParsedLog) -> dict:
    """Temperature range, rate of change and readings above the alarm threshold.

    The threshold always comes from the firmware (boot event or its default);
    the agent cannot change it.
    """
    readings = [s for s in log.samples if s["temp_c"] is not None]

    boot = _boot_event(log)
    if boot:
        threshold_c, source = boot["temp_alarm_c"], "boot event"
    else:
        threshold_c, source = DEFAULT_TEMP_ALARM_C, "firmware default (no boot event in log)"

    alarms = [{**ref(e), "temp_c": _rounded(e["temp_c"])} for e in log.events if e["event"] == "temp_alarm"]

    if not readings:
        return {"valid_readings": 0, "threshold_c": threshold_c, "threshold_source": source,
                "temp_alarm_events": alarms,
                "note": "No valid temperature readings; check sensor health."}

    hottest = max(readings, key=lambda s: s["temp_c"])
    coldest = min(readings, key=lambda s: s["temp_c"])
    first, last = readings[0], readings[-1]

    # overall rate of change, only meaningful inside one boot
    rate = None
    if first["boot_id"] == last["boot_id"] and last["uptime_ms"] > first["uptime_ms"]:
        minutes = (last["uptime_ms"] - first["uptime_ms"]) / 60000
        rate = round((last["temp_c"] - first["temp_c"]) / minutes, 2)

    # fastest rise between two consecutive readings
    fastest = None
    for a, b in zip(readings, readings[1:]):
        if a["boot_id"] != b["boot_id"] or b["uptime_ms"] <= a["uptime_ms"]:
            continue
        per_min = (b["temp_c"] - a["temp_c"]) / ((b["uptime_ms"] - a["uptime_ms"]) / 60000)
        if fastest is None or per_min > fastest["c_per_min"]:
            fastest = {"c_per_min": round(per_min, 2), "from": ref(a), "to": ref(b)}

    above = [s for s in readings if s["temp_c"] >= threshold_c]

    return {
        "valid_readings": len(readings),
        "first": {**ref(first), "temp_c": _rounded(first["temp_c"])},
        "last": {**ref(last), "temp_c": _rounded(last["temp_c"])},
        "min": {**ref(coldest), "temp_c": _rounded(coldest["temp_c"])},
        "max": {**ref(hottest), "temp_c": _rounded(hottest["temp_c"])},
        "overall_rate_c_per_min": rate,
        "fastest_rise": fastest,
        "threshold_c": threshold_c,
        "threshold_source": source,
        "readings_above_threshold": len(above),
        "first_above_threshold": {**ref(above[0]), "temp_c": _rounded(above[0]["temp_c"])} if above else None,
        "temp_alarm_events": alarms,
    }


# ---------------------------------------------------------------- tool 3

def inspect_sensor_health(log: ParsedLog) -> dict:
    """Read failures and frozen (repeated identical) values of the DHT22
    temperature/humidity sensor. Motion is checked by inspect_motion_signal,
    because the simulated motion sensor is always perfectly constant."""
    status_field, value_fields = "dht_status", ["temp_c", "humidity_pct"]
    samples = log.samples
    if not samples:
        return {"sensor": "dht22", "samples": 0, "note": "No samples in log."}

    failed = [s for s in samples if s[status_field] == "read_fail"]

    # longest stretch of consecutive failed reads
    fail_run = (0, None, None)
    run_start, run_length = None, 0
    for s in samples:
        if s[status_field] == "read_fail":
            if run_length == 0:
                run_start = s
            run_length += 1
            if run_length > fail_run[0]:
                fail_run = (run_length, run_start, s)
        else:
            run_length = 0

    # longest stretch where a field repeats the exact same value (checked per field,
    # so "temperature frozen but humidity still changing" is visible)
    frozen_info = {}
    for f in value_fields:
        def same_value(a, b, f=f):
            return a[status_field] == b[status_field] == "ok" and a[f] == b[f]

        length, start, end = _longest_run(samples, same_value)
        if length >= 2:
            frozen_info[f] = {
                "length": length,
                "value": _rounded(start[f], 5),
                "start": ref(start),
                "end": ref(end),
                "duration_s": round((end["uptime_ms"] - start["uptime_ms"]) / 1000, 1),
            }
        else:
            frozen_info[f] = None

    errors = [ref(e) for e in log.events if e["event"] == "sensor_error" and e["sensor"] == "dht"]

    return {
        "sensor": "dht22",
        "samples": len(samples),
        "read_fail_count": len(failed),
        "read_fail_ratio": round(len(failed) / len(samples), 2),
        "first_read_fail": ref(failed[0]) if failed else None,
        "longest_read_fail_run": {"length": fail_run[0], "start": ref(fail_run[1]), "end": ref(fail_run[2])}
        if fail_run[0] else None,
        "longest_identical_run_per_field": frozen_info,
        "sensor_error_events": errors,
    }


# ---------------------------------------------------------------- tool 4

def inspect_reset_events(log: ParsedLog) -> dict:
    """Boot events, reset reasons, and boots that appear without a boot event."""
    boots = []
    for e in log.events:
        if e["event"] == "boot":
            reason = e["reset_reason"]
            boots.append({**ref(e), "reset_reason": reason,
                          "meaning": RESET_REASON_MEANING.get(reason, "unknown code")})

    seen = sorted({r["boot_id"] for r in log.samples + log.events})
    with_event = {b["boot_id"] for b in boots}
    not_captured = [b for b in seen if b not in with_event]
    result = {
        "boot_events": boots,
        "boot_ids_in_log": seen,
        "boots_in_log": len(seen),
        "boot_event_not_captured_for": not_captured,
        "non_poweron_resets": [b for b in boots if b["reset_reason"] != "POWERON"],
    }
    if not_captured:
        result["note"] = ("The capture started after these boots began, so their boot event is not in the log. "
                          "This alone says nothing about why or whether the device reset.")
    return result


# ---------------------------------------------------------------- tool 5

def inspect_motion_signal(log: ParsedLog) -> dict:
    """Accelerometer / gyro ranges, whether the device moved, and large spikes."""
    readings = [s for s in log.samples if s["mpu_status"] == "ok" and s["accel_g"] is not None]
    failed = [s for s in log.samples if s["mpu_status"] == "read_fail"]
    errors = [ref(e) for e in log.events if e["event"] == "sensor_error" and e["sensor"] == "mpu"]
    if not readings:
        return {"valid_readings": 0, "read_fail_count": len(failed),
                "first_read_fail": ref(failed[0]) if failed else None,
                "sensor_error_events": errors, "note": "No valid motion readings."}

    def axis_range(field):
        values = [s[field] for s in readings]
        return {"min": _rounded([min(v[i] for v in values) for i in range(3)], 3),
                "max": _rounded([max(v[i] for v in values) for i in range(3)], 3)}

    spikes = []
    for s in readings:
        ax, ay, az = s["accel_g"]
        magnitude = (ax * ax + ay * ay + az * az) ** 0.5
        if abs(magnitude - 1.0) > 0.5:  # more than 0.5 g away from gravity alone
            spikes.append({**ref(s), "accel_magnitude_g": round(magnitude, 2)})

    static = all(s["accel_g"] == readings[0]["accel_g"] and s["gyro_dps"] == readings[0]["gyro_dps"]
                 for s in readings)

    return {
        "valid_readings": len(readings),
        "accel_g": axis_range("accel_g"),
        "gyro_dps": axis_range("gyro_dps"),
        "completely_static": static,
        "accel_spikes": spikes[:10],
        "accel_spike_count": len(spikes),
        "read_fail_count": len(failed),
        "first_read_fail": ref(failed[0]) if failed else None,
        "sensor_error_events": errors,
    }


# ---------------------------------------------------------------- registry used by the agent

TOOLS = {
    "parse_logs": {
        "function": parse_logs,
        "description": "Overview of the log: number of records, boots, sample period, skipped lines and sequence gaps. Call this first.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "analyze_temperature_trend": {
        "function": analyze_temperature_trend,
        "description": "Temperature first/last/min/max, rate of change in C per minute, and readings above the firmware alarm threshold.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "inspect_sensor_health": {
        "function": inspect_sensor_health,
        "description": "Temperature/humidity sensor (DHT22) health: read failures and frozen values (identical consecutive readings), reported per field.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "inspect_reset_events": {
        "function": inspect_reset_events,
        "description": "Boot events with their reset reasons, and boot ids that appear without a boot event.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "inspect_motion_signal": {
        "function": inspect_motion_signal,
        "description": "Motion sensor (MPU6050): accelerometer and gyro ranges, whether the device is completely static, spikes, and read failures.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


def run_tool(name: str, args: dict, log: ParsedLog) -> dict:
    """Check the tool name and arguments, then run the tool. Never raises."""
    if name not in TOOLS:
        return {"error": f"unknown tool '{name}'", "available": list(TOOLS)}
    args = args or {}
    problems = [e.message for e in Draft202012Validator(TOOLS[name]["parameters"]).iter_errors(args)]
    if problems:
        return {"error": "invalid arguments", "details": problems}
    try:
        return TOOLS[name]["function"](log, **args)
    except Exception as exc:  # a broken tool must not crash the agent loop
        return {"error": f"tool failed: {type(exc).__name__}: {exc}"}
