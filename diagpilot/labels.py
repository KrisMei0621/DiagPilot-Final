"""Load ground-truth labels. Used ONLY by evaluation, never by the agent."""
import csv
from pathlib import Path

# Label names -> our (category, subtype). Covers the device team's names
# (real Wokwi captures) and our own names (synthetic cases).
LABEL_MAP = {
    "normal": ("normal", None),
    "overheat": ("overheating", None),
    "sensor_stuck": ("sensor_fault", "stuck"),
    "sensor_read_failure": ("sensor_fault", "dropout"),
    "software_reset": ("unexpected_reset", None),
    "overheating": ("overheating", None),
    "sensor_fault/dropout": ("sensor_fault", "dropout"),
    "sensor_fault/stuck": ("sensor_fault", "stuck"),
    "unexpected_reset": ("unexpected_reset", None),
    "insufficient_evidence": ("insufficient_evidence", None),
}


def load_labels(path) -> dict:
    """Return {case_id: {"category", "subtype", "acceptable", "case_type", "split", "file"}}.

    "acceptable" is a list of other (category, subtype) answers that also count as correct.
    """
    labels = {}
    with open(Path(path), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            category, subtype = LABEL_MAP[row["fault_label"]]
            extra = [LABEL_MAP[a] for a in (row.get("acceptable") or "").split(";") if a]
            labels[row["case_id"]] = {
                "category": category,
                "subtype": subtype,
                "acceptable": extra,
                "case_type": row.get("case_type") or "standard",
                "split": row.get("split") or "dev",
                "file": row["file_name"],
            }
    return labels
