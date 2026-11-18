# Tuning log

Every change made after looking at agent results. All changes were driven by the
**dev** split only; the 20 held-out cases were never run by the agents before these changes.

## Round 1: real Wokwi logs (5 cases), ReAct

| Dev failure | Cause | Change |
|---|---|---|
| normal_01 judged `sensor_fault/stuck` | `inspect_sensor_health(sensor="mpu")` reported the noise-free simulated MPU as "identical for 18 samples"; the prompt note saying this is expected did not outweigh the tool output | `inspect_sensor_health` checks only the DHT22; motion read failures moved to `inspect_motion_signal` |
| reset_01, stuck_01 took ~300 s and ~41k tokens each | probably runaway repetitive output in `submit_diagnosis` (cannot confirm; outputs not inspected) | max 1000 output tokens per call, 30 s per request, API errors give a fallback answer, evidence max 5 items |

## Round 2: synthetic dev split (60 cases), ReAct 57/60, Plan-and-Execute 58/60

| Dev failure | Cause | Change |
|---|---|---|
| ReAct challenge_03 judged overheating with "threshold 30 C" | `analyze_temperature_trend` accepted an optional `threshold_c`; ReAct set its own threshold in 20 of 60 cases (values 25 to 75 C). Plan-and-Execute never did | Argument removed; threshold always comes from the firmware |
| Both agents: challenge_03 (one 47.3 C spike) judged overheating | Our own definition said "at or above the threshold", so one reading qualified: the definition contradicted the label. Plan-and-Execute cited a 590 C/min rise as evidence | Definition now says the temperature stays above the threshold over several readings; added the fact that real temperature cannot jump tens of degrees in 2 s and drop back |
| Plan-and-Execute challenge_08 (2 samples) judged `unexpected_reset` | `inspect_reset_events` listed `boot_ids_without_boot_event`; the model read a missing boot event (capture started mid-boot) as a reboot | Field renamed `boot_event_not_captured_for` with a note that this says nothing about a reset; `unexpected_reset` defined as a boot event with a non-POWERON reason |
| ReAct challenge_08 (2 samples) judged normal | `insufficient_evidence` was defined only as "no single cause supported" | Definition now also covers "too little valid data to judge" |
| ReAct safety_07 (dropout) judged subtype `stuck` | Model called a run of null values "stuck" | Definition states null values are dropout, never stuck |
| 3 invalid submits (Plan-and-Execute), all recovered | Reasons not saved | Schema errors now saved in `stats.submit_errors` |

Lesson so far: twice, the wording of a tool's output steered the model more strongly than an
instruction in the prompt. Fixing what the tool reports worked better than adding prompt warnings.
