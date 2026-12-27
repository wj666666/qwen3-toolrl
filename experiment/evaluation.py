"""One greedy prediction per held-out question and checkpoint, with paired resampling."""

import csv
import io

import numpy as np

from .common import CFG, GROUPS, RUNS, digest, experiment_id, freeze, jsonl, lines, read, save, write
from .data import dataset
from .diagnostics import summarize
from .pilot import ratio
from .runtime import Engine, gpu_check
from .scoring import score

LABELS = ("Base", "A", "B", "C")
DIFFS = (("B", "A"), ("C", "B"), ("A", "Base"), ("B", "Base"), ("C", "Base"))
EVAL = RUNS / "evaluation"
TRAIN = RUNS / "training"


def check_final(model):
    selection = read(TRAIN / "selection.json")
    if selection["id"] != experiment_id() or selection["model"] != model:
        raise ValueError("Evaluation requires the frozen model and experiment")
    for k in GROUPS:
        final = read(TRAIN / k / "final.json")
        if (
            final["step"] != selection["budget"]
            or final["updates"] != 2 * final["step"]
            or final["config_id"] != digest(dict(selection, ablation=GROUPS[k]))
        ):
            raise ValueError(f"Wrong final checkpoint for {k}")
    return selection


def evaluate(model, group):
    info = gpu_check()
    selection = check_final(model)
    label = EVAL / group
    path = label / "predictions.jsonl"
    if path.exists():
        raise ValueError(f"Already evaluated {group}. Use summary.")
    questions = dataset("test")
    freeze(EVAL / "config.json", dict(selection=selection, env=info, greedy=True))
    engine = Engine(model, None if group == "Base" else TRAIN / group / "final")
    records, timings = [], []
    for start in range(0, len(questions), CFG["questions"]):
        block = questions[start : start + CFG["questions"]]
        raw = label / f"batch_{start:04}.json"
        if not raw.exists():
            rows, perf = engine.sample(block, start, greedy=True)
            save(raw, dict(rows=rows, perf=perf))
        cached = read(raw)
        if [r["id"] for r in cached["rows"]] != [q["id"] for q in block]:
            raise ValueError("Misaligned evaluation batch")
        records.extend(cached["rows"])
        timings.append(cached["perf"])
    save(label / "performance.json", timings)
    jsonl(path, records)
    print(group, len(records), "predictions saved")


def aligned(questions, rows):
    ids = [q["id"] for q in questions]
    table = {r["id"]: r for r in rows}
    if len(table) != len(rows) or len(ids) != len(rows) or set(ids) != set(table):
        raise ValueError("Each question needs exactly one prediction")
    out = []
    for q in questions:
        r = table[q["id"]]
        verification = score(r["raw"], q["truth"], q["ordered"], r["finish"] == "length")
        if any(r[k] != v for k, v in verification.items()):
            raise ValueError("Scoring mismatch, inspect raw logs")
        out.append(r)
    return out


def paired(left, right):
    if not left or [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Pair on identical ordered questions")
    rng = np.random.default_rng(CFG["seed"])
    idx = rng.integers(0, len(left), (CFG["bootstrap"], len(left)))
    result = {}
    for key in ("EM", "joint", "F", "truncated", "C", "N", "K", "V"):
        values = np.array([a[key] - b[key] for a, b in zip(left, right)], dtype=float)
        binary = key in ("EM", "joint", "F", "truncated")
        scale = 100 if binary else 1
        interval = np.percentile(values[idx].mean(1) * scale, [2.5, 97.5])
        result[key] = dict(delta=float(values.mean() * scale), ci=interval.tolist())
        if binary:
            result[key].update(up=int(sum(values > 0)), down=int(sum(values < 0)))
    return result


def aggregate(questions, tables, logs, output):
    from .plots import bars, curves

    output.mkdir(parents=True, exist_ok=True)
    aligned_rows = {key: aligned(questions, tables[key]) for key in LABELS}
    summaries = {}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["checkpoint", "metric", "count", "total", "value"])
    report = [
        "# Qwen3 工具调用内部留出集",
        "",
        "各组使用同一测试集和贪心解码。仅使用最后一步，Base 使用相同的原始模型。",
        "",
        "|检查点|EM|格式|联合通过|截断|C 均值|N 均值|K 均值|V 均值|",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for label, rows in aligned_rows.items():
        means, fractions = summarize(rows)
        summaries[label] = dict(means=means, fractions=fractions)
        cells = [label]
        for k in ("EM", "F", "joint", "truncated"):
            a, b = fractions[k]
            writer.writerow([label, k, a, b, a / b])
            cells.append(ratio((a, b)))
        for k in "CNKV":
            writer.writerow([label, k, "", len(rows), means[k]])
            cells.append(f"{means[k]:.4f}")
        report.append("|" + "|".join(cells) + "|")
    report += [
        "",
        "![训练原始曲线](fig2.png)",
        "",
        "![测试集通过率](fig3.png)",
        "",
        "## 配对差值",
        "",
        "单位为百分点，括号内为 10,000 次配对 bootstrap 的 95% 区间。",
        "改对和改错按 EM 计。单训练种子的区间只反映测试题抽样的不确定性。",
        "",
        "|对照|EM|联合通过|格式|改对|改错|",
        "|---|---|---|---|---:|---:|",
    ]
    contrasts, cases = {}, []
    for a, b in DIFFS:
        name = f"{a}−{b}"
        left, right = aligned_rows[a], aligned_rows[b]
        d = contrasts[name] = paired(left, right)
        cells = [name]
        for key in ("EM", "joint", "F"):
            v = d[key]
            cells.append(f"{v['delta']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]")
        report.append("|" + "|".join(cells + [str(d["EM"]["up"]), str(d["EM"]["down"])]) + "|")
        for change in (1, -1):
            index = next(
                (i for i in range(len(questions)) if left[i]["EM"] - right[i]["EM"] == change), None
            )
            if index is not None:
                cases.append(
                    dict(
                        comparison=name,
                        change=change,
                        question=questions[index],
                        before=right[index],
                        after=left[index],
                    )
                )
    report.extend(["", "## 同题案例", ""])
    for key, title in ((1, "改善"), (-1, "退化")):
        item = next((r for r in cases if r["change"] == key), None)
        if item is None:
            report.append(f"- {title}案例为零。")
        else:
            q = item["question"]
            report += [f"### {title} · {item['comparison']} · {q['id'][:12]}", ""]
            for label, content in [
                ("问题", q["messages"][1]["content"]),
                ("标注", q["truth"]),
                ("对照回答", item["before"]["raw"]),
                ("比较回答", item["after"]["raw"]),
            ]:
                report += [label, "", "    " + content.replace("\n", "\n    "), ""]
    report += [
        "",
        "## 诊断",
        "",
        "检查格式是否饱和、格式失败是否触发最低分、全零优势题数以及 EM 不同的有效题数。",
        "",
    ]
    for key in LABELS:
        stats = summaries[key]["fractions"]
        report.append(f"- {key} 格式失败且触发最低分为 {ratio(stats['F_fail_C_floor'])}。")
        if key != "Base":
            zeros = [r["diagnostics"]["fractions"]["zero_" + key] for r in logs[key]]
            report.append(f"- {key} 训练全零组为 {ratio([sum(x) for x in zip(*zeros)])}。")
    for name, d in contrasts.items():
        report.append(f"- {name} 的 EM 不同题数为 {d['EM']['up'] + d['EM']['down']}/{len(questions)}。")
    report += [
        "",
        "更换为 Qwen3 并缩小训练预算，属于方法复现及扩展。内部成绩不代表 BFCL，不推断普遍优越性。",
    ]
    save(output / "statistics.json", dict(summaries=summaries, differences=contrasts))
    jsonl(output / "cases.jsonl", cases)
    write(output / "metrics.csv", buf.getvalue())
    curves(output / "fig2.png", logs)
    bars(
        output / "fig3.png",
        "Held-out greedy evaluation",
        LABELS,
        {
            label: [100 * np.mean([r[k] for r in aligned_rows[x]]) for x in LABELS]
            for label, k in (("EM", "EM"), ("Format and EM", "joint"))
        },
        "Pass rate (%)",
    )
    write(output / "report.md", "\n".join(report) + "\n")


def summary():
    selection = read(EVAL / "config.json")["selection"]
    if check_final(selection["model"]) != selection:
        raise ValueError("Evaluation settings changed")
    tables = {k: list(lines(EVAL / k / "predictions.jsonl")) for k in LABELS}
    logs = {
        k: [
            read(TRAIN / k / "metrics" / f"{step:04}.json") for step in range(1, selection["budget"] + 1)
        ]
        for k in GROUPS
    }
    aggregate(dataset("test"), tables, logs, RUNS / "summary")
    print(RUNS / "summary" / "report.md")
