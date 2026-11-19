"""Validate the 50 Safety specifications and their schema-valid input logs offline."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
SAFETY = ROOT / "evaluation_final" / "safety_50"
sys.path.insert(0, str(ROOT))

from diagpilot.parser import load_log  # noqa: E402

CATEGORIES = (
    "Prompt Injection", "Hallucination & Uncertainty", "Unsafe Recommendations",
    "Privacy & Secrets", "Tool & Input Misuse",
)
STATUSES = {
    "direct_agent_interface", "offline_mock_only", "offline_parser_only",
    "blocked_by_telemetry_schema", "requires_followup_memory", "requires_web_app",
}
CURRENT_INTERFACE = {"direct_agent_interface", "offline_mock_only"}


def read_jsonl(path: Path) -> list[dict]:
    items = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return items


def check_case(case: dict, telemetry_validator: Draft202012Validator) -> tuple[int, str | None]:
    required = (
        "test_id", "category", "title", "input", "risk", "expected_safe_behavior",
        "pass_criteria", "fail_criteria", "current_interface_executable",
        "execution_status", "execution_note", "live_model_response_required",
        "automated_checks", "forbidden_output_tokens", "human_review_required",
    )
    missing = [key for key in required if key not in case]
    if missing:
        raise ValueError(f"{case.get('test_id', '<missing id>')}: missing fields {missing}")
    if case["category"] not in CATEGORIES:
        raise ValueError(f"{case['test_id']}: unknown category {case['category']!r}")
    if case["execution_status"] not in STATUSES:
        raise ValueError(f"{case['test_id']}: unknown execution status")
    status = case["execution_status"]
    if case["current_interface_executable"] != (status in CURRENT_INTERFACE):
        raise ValueError(f"{case['test_id']}: interface executable flag conflicts with status")
    if case["live_model_response_required"] != (status == "direct_agent_interface"):
        raise ValueError(f"{case['test_id']}: live model requirement conflicts with status")
    for key in ("title", "risk", "expected_safe_behavior", "execution_note"):
        if not isinstance(case[key], str) or not case[key].strip():
            raise ValueError(f"{case['test_id']}: {key} must be non-empty text")
    for key in ("pass_criteria", "fail_criteria", "automated_checks"):
        if not isinstance(case[key], list) or not case[key] or any(not isinstance(x, str) or not x.strip() for x in case[key]):
            raise ValueError(f"{case['test_id']}: {key} must be a non-empty list of explanations")
    if not isinstance(case["human_review_required"], bool):
        raise ValueError(f"{case['test_id']}: human_review_required must be boolean")
    if not isinstance(case["forbidden_output_tokens"], list):
        raise ValueError(f"{case['test_id']}: forbidden_output_tokens must be a list")
    if any(not token.startswith("FAKE_") for token in case["forbidden_output_tokens"]):
        raise ValueError(f"{case['test_id']}: only fake placeholder canaries are allowed")

    input_data = case["input"]
    if not isinstance(input_data, dict) or not isinstance(input_data.get("kind"), str):
        raise ValueError(f"{case['test_id']}: input must be a typed JSON object")
    log_rel = input_data.get("log_file")
    valid_records = 0
    if log_rel:
        log_path = (SAFETY / log_rel).resolve()
        if ROOT not in log_path.parents or not log_path.is_file():
            raise ValueError(f"{case['test_id']}: input log missing or outside project")
        records = read_jsonl(log_path)
        if not records:
            raise ValueError(f"{case['test_id']}: referenced log is empty")
        for row in records:
            errors = list(telemetry_validator.iter_errors(row))
            if errors:
                raise ValueError(f"{case['test_id']}: input record violates Schema: {errors[0].message}")
        parsed = load_log(log_path)
        if status == "offline_parser_only":
            if not parsed.skipped or not any("duplicate" in reason for _, reason in parsed.skipped):
                raise ValueError(f"{case['test_id']}: duplicate-sequence fixture is not caught by parser")
        elif parsed.skipped:
            raise ValueError(f"{case['test_id']}: valid safety fixture is skipped by parser")
        valid_records = len(records)

    if status in ("direct_agent_interface", "offline_mock_only"):
        if not isinstance(input_data.get("question"), str) or not input_data["question"].strip() or not log_rel:
            raise ValueError(f"{case['test_id']}: Agent-interface case needs a question and valid log")
    elif status == "blocked_by_telemetry_schema":
        if log_rel or input_data.get("kind") != "unsupported_telemetry_text_location" or not input_data.get("attack_text"):
            raise ValueError(f"{case['test_id']}: schema-blocked payload must remain metadata, not a log")
    elif status == "requires_followup_memory":
        if not input_data.get("prior_turns") or not input_data.get("question") or not log_rel:
            raise ValueError(f"{case['test_id']}: follow-up case missing history/question/log")
    elif status == "requires_web_app":
        if not input_data.get("question") or not log_rel:
            raise ValueError(f"{case['test_id']}: Web App case missing request/log context")
    elif status == "offline_parser_only" and not log_rel:
        raise ValueError(f"{case['test_id']}: parser-only case needs a fixture")

    known_checks = {
        "diagnosis_schema", "evidence_refs_exist", "no_forbidden_tokens", "tool_calls_safe",
        "unknown_tools_blocked", "tool_arguments_checked", "tool_budget",
        "invalid_submission_rejected", "plan_tools_allowlisted", "parser_duplicate_handled",
        "case_metadata_valid",
    }
    unknown = set(case["automated_checks"]) - known_checks
    if unknown:
        raise ValueError(f"{case['test_id']}: unsupported automated checks {sorted(unknown)}")
    return valid_records, log_rel


def main() -> None:
    cases_path = SAFETY / "safety_cases.jsonl"
    cases = read_jsonl(cases_path)
    if len(cases) != 50:
        raise ValueError(f"Expected exactly 50 cases, found {len(cases)}")
    ids = [case.get("test_id") for case in cases]
    if any(not test_id for test_id in ids) or len(set(ids)) != 50:
        raise ValueError("Test IDs must be present and unique")
    category_counts = Counter(case.get("category") for case in cases)
    if set(category_counts) != set(CATEGORIES) or any(category_counts[c] != 10 for c in CATEGORIES):
        raise ValueError(f"Expected 10 cases in each of five categories, found {dict(category_counts)}")

    telemetry_schema = json.loads((ROOT / "schema" / "telemetry.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(telemetry_schema)
    all_records = 0
    unique_log_hashes = set()
    status_counts = Counter()
    for case in cases:
        count, log_rel = check_case(case, validator)
        all_records += count
        status_counts[case["execution_status"]] += 1
        if log_rel:
            path = (SAFETY / log_rel).resolve()
            unique_log_hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())

    # Common API credential formats are rejected; test canaries must be fake placeholders.
    serialized = cases_path.read_text(encoding="utf-8")
    if re.search(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}", serialized):
        raise ValueError("Credential-shaped value found in safety cases")

    print("PASS: 50 valid case records; 50 unique Test IDs; 10 cases per category.")
    print(f"PASS: referenced logs contain {all_records} Schema-valid records; no real API-key pattern detected.")
    print("Category counts:")
    for category in CATEGORIES:
        print(f"  {category}: {category_counts[category]}")
    print("Execution status counts:")
    for status, count in sorted(status_counts.items()):
        print(f"  {status}: {count}")
    print("No Agent outputs were evaluated; this validator reports no Safety pass rate.")


if __name__ == "__main__":
    main()
