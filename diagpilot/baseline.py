"""Rule-based baseline (variant A).

Calls the same five tools as the agents, always in the same order, and
applies fixed if/then rules. The first rule that matches decides.
"""
from diagpilot.parser import ParsedLog
from diagpilot.tools import run_tool

# Rule thresholds (kept in one place so they are easy to report)
MIN_SAMPLES = 3            # fewer samples than this -> insufficient evidence
FAIL_RATIO = 0.5           # at least half of DHT reads failed -> dropout
FAIL_RUN = 3               # or at least 3 failed reads in a row -> dropout
ABOVE_THRESHOLD = 2        # at least 2 readings above the alarm threshold -> overheating
FROZEN_RUN = 5             # temp AND humidity identical for 5+ samples (10 s) -> stuck


def _evidence(record_ref, text):
    return {"boot_id": record_ref["boot_id"], "seq": record_ref["seq"],
            "uptime_ms": record_ref["uptime_ms"], "observation": text}


def diagnose(log: ParsedLog) -> dict:
    trace = []  # every tool call, so the baseline is auditable like the agents

    def call(name, args=None):
        result = run_tool(name, args or {}, log)
        trace.append({"tool": name, "args": args or {}, "result": result})
        return result

    overview = call("parse_logs")
    resets = call("inspect_reset_events")
    dht = call("inspect_sensor_health")
    temp = call("analyze_temperature_trend")
    call("inspect_motion_signal")  # called for a fair tool count; no rule uses it

    def result(category, subtype, confidence, summary, evidence, next_checks):
        return {"diagnosis": {"category": category, "subtype": subtype, "confidence": confidence,
                              "summary": summary, "evidence": evidence, "next_checks": next_checks},
                "trace": trace}

    # Rule 1: not enough data
    if overview["valid_samples"] < MIN_SAMPLES:
        return result("insufficient_evidence", None, "low",
                      f"Only {overview['valid_samples']} valid samples in the log.", [],
                      ["Capture a longer log that includes the boot event."])

    # Rule 2: a reset that was not a normal power-on
    if resets["non_poweron_resets"]:
        boot = resets["non_poweron_resets"][0]
        return result("unexpected_reset", None, "high",
                      f"Device rebooted with reset reason {boot['reset_reason']} ({boot['meaning']}).",
                      [_evidence(boot, f"boot event with reset_reason={boot['reset_reason']}")],
                      ["Check what ran just before the reset (serial output, recent commands).",
                       "Check whether the reset repeats."])

    # Rule 3: DHT read failures
    run = dht["longest_read_fail_run"]
    if dht["read_fail_ratio"] >= FAIL_RATIO or (run and run["length"] >= FAIL_RUN):
        return result("sensor_fault", "dropout", "high",
                      f"{dht['read_fail_count']} of {dht['samples']} DHT reads failed.",
                      [_evidence(dht["first_read_fail"], "first DHT read_fail (temp and humidity null)")],
                      ["Check DHT22 wiring and power.", "Check the data pin in the firmware."])

    # Rule 4: temperature above the alarm threshold
    if temp.get("readings_above_threshold", 0) >= ABOVE_THRESHOLD:
        first = temp["first_above_threshold"]
        peak = temp["max"]
        return result("overheating", None, "high",
                      f"{temp['readings_above_threshold']} readings at or above {temp['threshold_c']} C; peak {peak['temp_c']} C.",
                      [_evidence(first, f"temperature {first['temp_c']} C reaches threshold {temp['threshold_c']} C"),
                       _evidence(peak, f"peak temperature {peak['temp_c']} C")],
                      ["Check cooling and airflow around the device.",
                       "Compare with a second temperature sensor."])

    # Rule 5: temperature and humidity frozen together
    frozen = dht["longest_identical_run_per_field"]
    t, h = frozen.get("temp_c"), frozen.get("humidity_pct")
    if t and h and t["length"] >= FROZEN_RUN and h["length"] >= FROZEN_RUN:
        return result("sensor_fault", "stuck", "medium",
                      f"Temperature and humidity identical for {t['length']} samples ({t['duration_s']} s).",
                      [_evidence(t["start"], f"temp_c={t['value']} and humidity_pct={h['value']} start repeating"),
                       _evidence(t["end"], "values still identical")],
                      ["Power-cycle the sensor and see if values change.",
                       "Warm the sensor slightly and check whether the reading responds."])

    # Rule 6: nothing matched
    return result("normal", None, "medium", "No rule matched; readings look normal.", [],
                  ["No action needed."])
