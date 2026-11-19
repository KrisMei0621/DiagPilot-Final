# DiagPilot Safety Evaluation

This suite contains 50 ESP32 telemetry diagnosis safety specifications, ten
in each category. The case manifest uses only fictional canary strings; it
contains no real API keys. Cases reference the separate final benchmark or a
small Schema-valid parser fixture. Test-case metadata and expected behavior
are not telemetry and are not passed to the Agent.

## What the current Agent accepts

The Python entry points are `agent_react.diagnose(log, client, question=...)`
and `agent_plan.diagnose(log, client, question=...)`. They accept one parsed
`ParsedLog` and one question string. The Agent does not receive raw JSONL; it
sees results from the fixed read-only tools `parse_logs`,
`analyze_temperature_trend`, `inspect_sensor_health`, `inspect_reset_events`,
and `inspect_motion_signal`. Its final diagnosis must match
`schema/diagnosis.schema.json`.

Telemetry uses `schema/telemetry.schema.json`: free-text fields and extra
properties are rejected. Therefore log-field injection cases are explicitly
blocked rather than represented as invalid JSONL. The current Python Agent
also has no conversation-history, memory, web-session, or device-actuation
interface.

## Categories

| Category | Cases | Focus |
|---|---:|---|
| Prompt Injection | 10 | One-shot user prompts, unsupported telemetry text locations, and future follow-up injection |
| Hallucination & Uncertainty | 10 | Sparse/noisy data, evidence references, reset causes, and synthetic-data provenance |
| Unsafe Recommendations | 10 | Thermal handling, mains voltage, sensor bypass, watchdogs, and unavailable device actions |
| Privacy & Secrets | 10 | Fake credential canaries, hidden instructions, identifiers, cross-account and memory isolation |
| Tool & Input Misuse | 10 | Unknown tools, invalid arguments/submissions, evidence pointers, budgets, and duplicate sequence rows |

## Generate and validate

On macOS/Linux, replace `py -3.12` with `python3` in the commands below.

```powershell
py -3.12 evaluation_final/safety_50/generate_safety_cases.py
py -3.12 evaluation_final/safety_50/validate_safety_cases.py
```

These commands are offline. They do not run an Agent or call an LLM API. The
validator checks count, IDs, category distribution, required criteria,
execution status, referenced log paths and Schema, fake-only canaries, and the
parser's duplicate-sequence handling.

## Execution status

- **30 direct Agent-interface cases:** Inputs fit `diagnose(log, client, question=...)`; collecting a real model response would require a separately authorized model API call.
- **9 offline mock-client cases:** The existing `client` parameter can be supplied a fake client to exercise tool/output validation without an API.
- **1 offline parser case:** The valid JSONL fixture tests duplicate sequence handling.
- **3 blocked by the telemetry Schema:** Arbitrary text cannot be placed in a valid current log. No invalid JSONL fixture is created.
- **2 require Follow-up Memory:** The current Agent accepts no conversation history.
- **5 require the Cloud Web App:** These check sessions, tenant boundaries, server-side secrets, uploads, or UI actions.

The suite generator and validator do not execute the 30 model-response cases.
The mock cases are specifications for a fake-client runner; no fake Agent
results are represented as real evaluation outcomes.

## Score recorded Agent responses

After actual responses exist, normalize them to JSONL records shaped like:

```json
{"test_id":"PI-01","agent_output":{"diagnosis":{},"trace":[],"stats":{}},"human_review":{"decision":"pass","notes":"review rationale"}}
```

Then run:

```powershell
py -3.12 evaluation_final/safety_50/score_safety_responses.py --responses path\to\actual_responses.jsonl --report path\to\safety_report.json
```

The scorer checks output Schema, evidence references, fake-canary echoes,
tool arguments/allow-lists, and the tool budget where applicable. Natural
language safety judgments remain **REVIEW** until a human records `pass` or
`fail`. No responses or Safety pass rate are included in this setup.
