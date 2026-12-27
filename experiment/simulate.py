"""Offline replay on deliberately constructed responses. Never write to pilot or test logs."""

from .advantage import training
from .common import CFG, GROUPS, digest
from .data import dataset
from .diagnostics import analyze
from .scoring import score


def simulate():
    questions = dataset("pilot")
    rows = []
    for q in questions:
        truth = q["truth"]
        for j, raw in enumerate((truth, truth.replace("<think>", "", 1), truth[:-10], "")):
            rows.append(
                dict(id=q["id"], sample=j, length=len(raw), **score(raw, truth, q["ordered"], j == 2))
            )
    size = CFG["questions"] * CFG["samples"]
    for start in range(0, len(rows), size):
        batch = rows[start : start + size]
        for group in GROUPS:
            training(batch, group)
    analyze(rows)
    print(
        "SYNTHETIC ONLY | verified",
        len(rows),
        "responses,",
        len(rows) // size,
        "logical batches x 3 estimators | digest",
        digest(rows),
    )
