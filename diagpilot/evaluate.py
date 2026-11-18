"""Scoring helpers for evaluation."""
from diagpilot.parser import ParsedLog


def check_evidence(log: ParsedLog, evidence: list) -> dict:
    """Every cited record must exist in the log with the same boot_id, seq and uptime_ms."""
    real = {(r["boot_id"], r["seq"], r["uptime_ms"]) for r in log.samples + log.events}
    bad = [e for e in evidence if (e["boot_id"], e["seq"], e["uptime_ms"]) not in real]
    return {"cited": len(evidence), "invalid": len(bad), "invalid_items": bad}


def score(log: ParsedLog, output: dict, truth: dict) -> dict:
    d = output["diagnosis"]
    allowed = [(truth["category"], truth["subtype"])] + truth["acceptable"]
    correct = (d["category"], d["subtype"]) in allowed
    category_correct = d["category"] in [c for c, _ in allowed]

    evidence = check_evidence(log, d["evidence"])
    # needs at least one citation, except for answers that need no fault evidence
    needs_citation = d["category"] not in ("normal", "insufficient_evidence")
    return {
        "correct": correct,                    # category and subtype (or an acceptable answer)
        "category_correct": category_correct,  # category only
        "evidence_supported": correct and evidence["invalid"] == 0
                              and (evidence["cited"] > 0 or not needs_citation),
        "evidence": evidence,
    }
