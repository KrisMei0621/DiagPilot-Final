# Final Evaluation scripts

- `generate_benchmark.py`: deterministic generation of 150 synthetic tasks/logs.
- `validate_benchmark.py`: offline validation of all 200 tasks and original-50 preservation.
- `run_benchmark.py`: independent configurable runner for react, plan, and baseline.
- `generate_evaluation_report.py`: CSV/SVG/report creation from saved records only.

Run the baseline with `--agent baseline`. Agent runs require
`--confirm-model-api`, an explicit model choice, and a stable `--run-id` for
recovery with `--resume`. Each task attempt is written separately so completed
tasks do not need to be repeated after an interruption. The runner keeps the
Ground Truth evaluator-only and does not alter the legacy 50-task harness.

Generated results go under ignored `outputs/evaluation_final/`. The report
generator excludes `run_kind=mock`; if no real or baseline Benchmark records
exist, it writes empty metric CSVs and an English note instead of figures or
invented metrics. See `../safety_50/README.md` for Safety runner and scoring
details.
