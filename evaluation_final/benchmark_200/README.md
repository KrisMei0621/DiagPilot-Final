# 200-task benchmark

The unified `tasks.jsonl` contains the 50 original tasks and 150 new cases,
using stable IDs `t001` through `t200`. The original tasks refer to their
existing files in `data/eval/`; the generator does not copy or alter those
logs. New logs are under `logs/`. All evaluator labels are in
`labels/ground_truth.csv`, not in the task manifest or telemetry. Provenance marks
the existing selection separately from generated synthetic data.

The new 150 tasks use seed `20261117` and comprise normal noise (25), sustained
overheat at three severity bands (25), DHT stuck durations (20), DHT dropout
durations (25), reset reason variants (20), low-sample captures (15), and
multi-sensor scenarios (20). These are deterministic synthetic fixtures, not
physical hardware measurements. Run
`evaluation_final/scripts/validate_benchmark.py` to check counts, labels, log
uniqueness, Schema, parser behavior, and original 50-task preservation.
