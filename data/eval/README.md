# Evaluation Task Set

`tasks.jsonl` has exactly 50 tasks. Its `expected` and `acceptable` values are for scoring only. The harness sends the `question` to the Agent and exposes telemetry through the existing tools; it does not send the scoring fields.

The 50 log files in `logs/` are byte-for-byte copies of selected Wokwi and synthetic source logs. Their neutral names keep fault labels out of the Agent prompt. The original files under `data/logs/` and `data/synthetic/logs/` are unchanged.

Regenerate the fixed selection with `py scripts/prepare_eval_tasks.py`. The script derives answers from the existing label CSV files and checks the minimum case counts.
