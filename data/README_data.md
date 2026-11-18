# DiagPilot — five-case first-integration handoff

These are REAL CAPTURED Wokwi application records provided by the embedded team, with no synthetic lines added by this cleaning step. The original fault injection is simulated, not evidence of real industrial hardware failure.

## What passed

- Every output line in `logs/*.jsonl` is valid JSON and conforms to `schema/telemetry.schema.json` (draft 2020-12).
- Per-boot in-file sequence numbers are contiguous and uptime is non-decreasing.
- No `fault` or `test_mode` field is present in telemetry.
- `reset_01.jsonl` had nine ESP-ROM startup lines removed. The JSON records were not edited.

## Completeness / limits

- `normal_01` begins at seq=1 (no boot event captured); useful for parser baseline.
- `overheat_01` begins at seq=28 with temperature already elevated; `temp_alarm` appears once; consider re-capturing full pre-fault context for evaluation.
- `stuck_01` includes two varying samples followed by repeated frozen temperature/humidity values; status remains `ok`. Flat readings alone do not prove physical sensor failure.
- `fail_01` begins at seq=5, after failure; all samples contain `null` values with `dht_status=read_fail`; `sensor_error` transition event is MISSING from this excerpt, not proof the firmware omitted it. Re-capture from normal through failure for complete evaluation.
- `reset_01` begins at boot_id=4, `reset_reason=SW`, seq=0; 21 following samples. No pre-reset records in this excerpt. This is software-triggered reset, not an unplanned hardware failure.
- These five cases are examples for integration, NOT a complete 80-case evaluation dataset, and all sensor motion channels remain static.
- Logs begin at various boot_id/seq because they were recorded as partial captures; do not insert invented boot events or renumber samples.

## Suggested use

1. Agent parses only `logs/*.jsonl` (one JSON object per line).
2. Keep `labels/ground_truth.csv` out of the agent's inputs; evaluation script may access it.
3. Validate locally: `python -m pip install jsonschema` then `python tools/validate_jsonl.py logs/normal_01.jsonl` (repeat for other files).
4. The original firmware, Wokwi `diagram.json` / project link, and complete pre-fault captures must be supplied separately if reproducing the experiment.

## Check summary

| Case | JSON records | Removed non-JSON lines | Samples | Events | Notes |
|---|---:|---:|---:|---:|---|
| normal_01 | 18 | 0 | 18 | 0 | Clean mid-boot excerpt; 18 samples; boot event not captured. |
| overheat_01 | 15 | 0 | 14 | 1 | Clean mid-boot excerpt; temperature rises ~33.28 to 65 C; one temp_alarm event; initial normal baseline not captured. |
| stuck_01 | 17 | 0 | 17 | 0 | Clean mid-boot excerpt; two changing readings followed by 15 identical temperature/humidity pairs; dht_status=ok. |
| fail_01 | 16 | 0 | 16 | 0 | Clean mid-boot excerpt; 16 samples with temp/humidity null and dht_status=read_fail; sensor_error transition event not captured. |
| reset_01 | 22 | 9 | 21 | 1 | Nine ESP ROM lines removed; 1 SW boot event boot_id=4 plus 21 samples; no pre-reset samples in this file. |
