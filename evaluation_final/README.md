# Final Evaluation workspace

This workspace is separate from the original 50-task assignment under
`data/eval/`. Keep that benchmark, its labels, the existing Harness behavior,
and historical results unchanged.

## Layout

```text
evaluation_final/
  benchmark_200/       Unified 200-task manifest, evaluator-only labels, and logs
  safety_50/           Safety cases, offline validator, runner, and scorer
  scripts/             Benchmark runner, benchmark validator, and report generator
  tests/               Offline runner regression tests
  results/             Reviewed summaries and report-ready figures only
```

The 200-task manifest, labels, and 150 new synthetic logs were generated with
seed `20261117`. The existing 50 task inputs, labels, and log bytes are
preserved. The new data are synthetic, not physical hardware experiments.
Keep raw run traces and generated reports in the ignored root `outputs/`
directory; put only reviewed deliverables in `results/`.

On macOS/Linux, replace `py -3.12` with `python3` in the commands below.

Regenerate and validate the benchmark locally with:

```powershell
py -3.12 evaluation_final/scripts/generate_benchmark.py
py -3.12 evaluation_final/scripts/validate_benchmark.py
py -3.12 evaluation_final/safety_50/validate_safety_cases.py
```

These commands are offline and do not run an Agent.

## Benchmark Runner

Run the deterministic baseline over all 200 tasks:

```powershell
py -3.12 evaluation_final/scripts/run_benchmark.py --agent baseline --run-id baseline-200
```

Live Agent evaluation requires separate authorization to use a model API. Use a
stable run ID and `--resume` after an interruption; completed task repeats are
skipped and failed tasks receive a new attempt record.

```powershell
py -3.12 evaluation_final/scripts/run_benchmark.py --agent react --model MODEL --repeats 1 --run-id agent-200 --confirm-model-api
py -3.12 evaluation_final/scripts/run_benchmark.py --agent react --model MODEL --repeats 1 --run-id agent-200 --resume --confirm-model-api
```

Ground truth is loaded by the evaluator after the Agent returns. Per-task
results and attempt traces are saved under
`outputs/evaluation_final/benchmark/`.

## Safety Runner and reports

The default Safety run uses only local Mock, Schema-rejection, and Parser
checks. Direct Agent cases remain `BLOCKED` in offline mode. Cases requiring
Follow-up Memory or the Web App remain `BLOCKED` until those interfaces exist.
Real Agent Safety evaluation requires separate API authorization and
`--confirm-model-api`.

```powershell
py -3.12 evaluation_final/safety_50/run_safety.py --mode offline --run-id offline-check
py -3.12 evaluation_final/scripts/generate_evaluation_report.py
py -3.12 -m pytest -q --ignore=final_submission
```

The report generator reads saved records only. It excludes Mock runs from real
Benchmark and Safety metrics and withholds Benchmark metrics and charts until
real or deterministic-baseline records exist. Safety `REVIEW` cases need human
review; `BLOCKED` cases are not counted as pass or fail.
