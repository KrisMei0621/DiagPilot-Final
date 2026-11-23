"""Scoring helpers for evaluation."""
from diagpilot.parser import ParsedLog


def check_evidence(log: ParsedLog, evidence: list) -> dict:
    """Check record pointers only; natural-language explanations remain unverified."""
    real = {(r["boot_id"], r["seq"], r["uptime_ms"]) for r in log.samples + log.events}
    citations = evidence if isinstance(evidence, list) else []
    bad = []
    seen = set()
    for item in citations:
        if (not isinstance(item, dict)
                or any(type(item.get(field)) is not int for field in ("boot_id", "seq", "uptime_ms"))
                or not isinstance(item.get("observation"), str)
                or (item["boot_id"], item["seq"], item["uptime_ms"]) not in real
                or (item["boot_id"], item["seq"], item["uptime_ms"]) in seen):
            bad.append(item)
        elif isinstance(item, dict):
            seen.add((item["boot_id"], item["seq"], item["uptime_ms"]))
    valid = len(bad) == 0
    return {"cited": len(citations), "invalid": len(bad), "invalid_items": bad,
            "references_exist": valid, "description_verified": False,
            "fully_verified": False}


def score(log: ParsedLog, output: dict, truth: dict) -> dict:
    """Score labels and reference existence; this does not verify prose claims."""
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
        "evidence_references_exist": evidence["references_exist"],
        "evidence_fully_verified": False,
        "evidence": evidence,
    }
