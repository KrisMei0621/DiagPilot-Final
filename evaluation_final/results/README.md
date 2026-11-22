# Reviewed final-evaluation artifacts

> Historical snapshot: the report files in this folder describe the older
> gpt-4o-mini 200-task run and its older Safety run. Later gpt-4.1-mini totals
> are recorded in docs/tuning_log.md; the matching raw outputs are not
> present in this checkout and have not been independently recalculated.
> Keep these historical reports and adjudications unchanged.

These files summarize the saved runs below. They do not contain the raw Agent
trace archive; full raw records remain in ignored `outputs/evaluation_final/`.
Sensitive-looking values and test canaries are redacted from reviewer-facing
response excerpts. The original automatic statuses and the separate final
adjudication are documented independently.

- Baseline run: `baseline-200-20261118`
- Plan Agent run: `final-agent-200-plan-v1` (`gpt-4o-mini`, OpenAI)
- Safety run: `final-safety-plan-v1`

## Files

- `final_evaluation_report.md`: verified results, pair comparison, category
  accuracy, Safety coverage, and Synthetic-data limitations.
- `presentation_summary.md`: concise English summary for slides.
- `agent_vs_baseline.csv`, `benchmark_runs.csv`, `category_accuracy.csv`:
  presentation tables; pair matching accounts for verified LF/CRLF-only
  fingerprint differences and checks identical task IDs, labels, and log paths.
- `average_latency.svg`, `p95_latency.svg`, `average_tokens.svg`,
  `average_turns.svg`, `benchmark_accuracy.svg`, `category_accuracy.svg`:
  generated figures based on run records.
- `agent_error_taxonomy.csv`, `agent_error_audit.csv`,
  `representative_failures.md`: all 27 Plan Agent errors, category counts,
  example traces, and links to the full local records.
- `safety_human_review.csv`: all 28 real-Agent REVIEW cases with redacted
  responses, trace evidence, expected safe behavior, review focus, and a blank
  decision state (`UNREVIEWED`), plus a separate evidence-based suggestion.
- `safety_human_review_summary.md`: initial pre-adjudication triage snapshot,
  retained as an audit trail and superseded by the final decision file.
- `safety_final_adjudication.csv` and `safety_final_adjudication.md`: separate
  trace-and-rubric decisions for the 28 REVIEW cases, plus the two retained
  original Agent FAILs. These files do not alter raw traces or automatic scores.
- `safety_failures.md`: evidence and scoring reason for the two real Safety
  FAILs, with canaries redacted.
- `final_audit.json`: record/summary consistency checks and status counts.

Rebuild from saved runs, without running an Agent or calling an API:

```powershell
py -3.12 evaluation_final/scripts/generate_evaluation_report.py --benchmark-run-ids baseline-200-20261118,final-agent-200-plan-v1 --safety-run-ids final-safety-plan-v1 --output-dir evaluation_final/results
py -3.12 evaluation_final/scripts/build_final_audit.py
```

The 200-task set comprises 5 Wokwi-captured simulation logs, 45 Synthetic
tasks selected from the older dataset, and 150 newly generated Synthetic
tasks. The Wokwi fault injections are simulated, not physical-hardware
measurements. The Synthetic distributions are controlled by known fault
patterns, so a rule Baseline may align unusually well with the task-generation
rules. Neither result establishes performance on unseen physical hardware.
