"""Statistics use a prompt, response, or unordered pair as the explicit unit."""

from collections import Counter
from itertools import combinations
import math
import random
import numpy as np

from .advantage import EPS, arrays, offline
from .common import CFG, GROUPS

PAIRS = tuple(combinations(range(CFG["samples"]), 2))
COMPARISONS = ("AB", "BC")


def sign(x):
    return int(x > EPS) - int(x < -EPS)


def compare(a, b):
    changes = Counter()
    for i, j in PAIRS:
        x, y = sign(a[i] - a[j]), sign(b[i] - b[j])
        changes["reverse"] += x * y < 0
        changes["untie"] += not x and bool(y)
        changes["tie"] += bool(x) and not y
    changes["sign"] = sum(sign(x) != sign(y) for x, y in zip(a, b))
    a, b = a - a.mean(), b - b.mean()
    left, right = np.linalg.norm(a), np.linalg.norm(b)
    if min(left, right) <= EPS:
        changes["both_zero" if max(left, right) <= EPS else "one_zero"] = 1
    else:
        distance = float(np.linalg.norm(a / left - b / right))
        changes["distance"] = distance
        changes["direction"] = int(distance > EPS)
        changes["nonzero"] = 1
    changes["rank"] = int(any(changes[k] for k in ("reverse", "untie", "tie")))
    changes["different"] = int(bool(changes["rank"] or changes["direction"]))
    return changes


def summarize(rows):
    means, fractions = {}, {}
    for k in ("F", "EM", "joint", "invalid_json", "truncated"):
        fractions[k] = [sum(r[k] for r in rows), len(rows)]
    for k in "CNKV":
        means[k] = float(np.mean([r[k] for r in rows]))
    lengths = [r["length"] for r in rows]
    means.update(
        median=float(np.median(lengths)),
        p95=float(np.percentile(lengths, 95)),
        mean_length=float(np.mean(lengths)),
    )
    bad = [r for r in rows if not r["F"]]
    fractions["F_fail_C_floor"] = [sum(r["reward_parse"] == "minimum" for r in bad), len(bad)]
    fractions["F_fail_EM"] = [sum(r["EM"] for r in bad), len(bad)]
    return means, fractions


def analyze(rows):
    means, fractions = summarize(rows)
    g = CFG["samples"]
    n = len(rows) // g
    batch = CFG["questions"] * g
    if len(rows) % batch:
        raise ValueError("Need entire logical batches")
    counts = Counter()
    diffs = {key: Counter() for key in COMPARISONS}
    for start in range(0, len(rows), batch):
        block = rows[start : start + batch]
        adv = offline(block)
        rewards = arrays(block)
        for i in range(len(block) // g):
            active = {k: bool(np.ptp(x[i]) > EPS) for k, x in rewards.items()}
            counts.update({"active_" + k: int(v) for k, v in active.items()})
            counts[
                ("both" if active["C"] else "F_only")
                if active["F"]
                else ("C_only" if active["C"] else "neither")
            ] += 1
            f, c = rewards["F"][i], rewards["C"][i]
            counts["conflict"] += sum(int((f[j] - f[k]) * (c[j] - c[k]) < 0) for j, k in PAIRS)
            zero = [key for key, v in adv.items() if np.max(abs(v[i])) <= EPS]
            counts.update("zero_" + key for key in zero)
            ranks = []
            for key in COMPARISONS:
                change = compare(*(adv[k][i] for k in key))
                diffs[key].update(change)
                if change["rank"]:
                    ranks.append(key)
            for j, row in enumerate(block[i * g : (i + 1) * g]):
                row.update(adv={k: float(v[i, j]) for k, v in adv.items()}, zero=zero, rank=ranks)
    for key in (
        ["active_" + x for x in "FCNKV"]
        + ["F_only", "C_only", "both", "neither"]
        + ["zero_" + x for x in GROUPS]
    ):
        fractions[key] = [counts[key], n]
    fractions["conflict"] = [counts["conflict"], n * len(PAIRS)]
    for name, changes in diffs.items():
        for k in ("reverse", "untie", "tie", "sign", "one_zero", "both_zero", "rank", "different"):
            denom = (
                n * len(PAIRS) if k in ("reverse", "untie", "tie") else len(rows) if k == "sign" else n
            )
            fractions[name + "_" + k] = [changes[k], denom]
        fractions[name + "_direction"] = [changes["direction"], changes["nonzero"]]
        means[name + "_distance"] = (
            changes["distance"] / changes["nonzero"] if changes["nonzero"] else None
        )
    return dict(means=means, fractions=fractions)


def audit_sample(rows):
    rng = random.Random(CFG["seed"])
    random_rows = rng.sample(rows, len(rows))
    categories = {
        "format_failed_call_correct": lambda r: not r["F"] and r["EM"] and r["parse"] == "parsed",
        "parameter_error": lambda r: (
            r["F"] and not r["EM"] and r["parse"] == "parsed" and r["same_names"]
        ),
        "zero": lambda r: r["zero"],
        "rank_changed": lambda r: r["rank"],
    }
    chosen, missing = [], []
    for key, pred in categories.items():
        found = [r for r in random_rows if pred(r)]
        if not found:
            missing.append(key)
        for r in found[:5]:
            if r not in chosen:
                chosen.append(r)
    for row in random_rows:
        if len(chosen) >= 20:
            break
        if row not in chosen:
            chosen.append(row)
    return [dict(r, audit_tags=[k for k, f in categories.items() if f(r)]) for r in chosen], missing


def recommend(results):
    reasons = {}
    for model, obj in results.items():
        ratios = obj["fractions"]
        reasons[model] = [
            k
            for k, bound in (("active_C", 0.20), ("active_F", 0.10))
            if ratios[k][0] < math.ceil(bound * ratios[k][1])
        ]
        reasons[model] += [k for k in ("AB_different", "BC_different") if not ratios[k][0]]
        a, b = ratios["truncated"]
        if a / b > 0.05:
            return None, "截断超过 5%，检查模板及长度后，两模型同条件重测。"
    eligible = [m for m in ("1.7B", "0.6B") if not reasons[m]]
    details = "，".join(f"{k} 缺少 {' / '.join(v)}" for k, v in reasons.items() if v)
    if not eligible:
        return None, "信号不足，停止。" + details
    return eligible[0], details or "两者均达参考线，按预设优先 1.7B。"
