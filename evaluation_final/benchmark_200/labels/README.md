# Evaluator-only labels

Store the new benchmark's expected category, subtype, acceptable alternatives,
and provenance here. The final runner may read these labels for scoring; the
Agent prompt must not receive them. Keep these labels separate from the
original `data/labels/ground_truth.csv` and `data/eval/tasks.jsonl`.
