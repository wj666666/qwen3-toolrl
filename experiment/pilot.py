"""Only sampling and replay. Each model has its own process and resumable batches."""

import csv
import io
import subprocess
import sys
from .common import CFG, GROUPS, MODELS, ROOT, RUNS, SRC, experiment_id, freeze, jsonl, read, save, write
from .data import dataset
from .diagnostics import analyze, audit_sample, recommend
from .scoring import score

PILOT = RUNS / "pilot"


def batches(questions):
    size = CFG["questions"]
    if len(questions) != CFG["pilot_questions"] or len(set(r["id"] for r in questions)) != len(
        questions
    ):
        raise ValueError("Pilot must use distinct training prompts")
    for start in range(0, len(questions), size):
        yield start // size, questions[start : start + size]


def sample_model(model):
    from .runtime import Engine, gpu_check

    info = gpu_check()
    directory = PILOT / model
    freeze(directory / "env.json", info)
    engine = Engine(model)
    for step, block in batches(dataset("pilot")):
        path = directory / f"{step:03}.json"
        if not path.exists():
            rows, perf = engine.sample(block, step)
            save(path, dict(perf=perf, samples=rows))
            print(model, step + 1, "tokens/s", round(perf["tokens_s"], 1), flush=True)


def run():
    from .runtime import gpu_check

    gpu_check()
    dataset("pilot")
    freeze(PILOT / "config.json", dict(id=experiment_id(), sources=SRC, shared=CFG, groups=GROUPS))
    for model in MODELS:
        subprocess.run([sys.executable, "-m", "experiment.pilot", model], cwd=ROOT, check=True)
    report()


def replay(model, questions):
    rows = []
    elapsed, peak = 0, 0
    for step, block in batches(questions):
        obj = read(PILOT / model / f"{step:03}.json")
        records = obj["samples"]
        if len(records) != CFG["samples"] * len(block):
            raise ValueError("Wrong batch size")
        elapsed += obj["perf"]["generation_s"]
        peak = max(peak, obj["perf"]["generation_peak_GiB"])
        for i, r in enumerate(records):
            q = block[i // CFG["samples"]]
            if (
                r["id"] != q["id"]
                or r["step"] != step
                or r["model"] != model
                or r["sample"] != i % CFG["samples"]
                or len(r["token_ids"]) != r["length"]
            ):
                raise ValueError("Unexpected pilot stream")
            verified = score(r["raw"], q["truth"], q["ordered"], r["finish"] == "length")
            if any(r[k] != v for k, v in verified.items()):
                raise ValueError(f"Replay mismatch {r['id']} sample {r['sample']}")
            rows.append(r)
    result = analyze(rows)
    result["means"].update(
        tokens_s=sum(r["length"] for r in rows) / elapsed, generation_s=elapsed, generation_peak_GiB=peak
    )
    return rows, result


def ratio(pair):
    a, b = pair
    return f"{a}/{b} ({100 * a / b:.2f}%)" if b else "0/0 (无样本)"


def plot(results, path):
    from .plots import bars

    labels = [
        "active_F",
        "active_C",
        "active_N",
        "active_K",
        "active_V",
        "AB_different",
        "BC_different",
        "zero_A",
        "zero_B",
        "zero_C",
    ]
    values = {}
    for model, res in results.items():
        values[model] = [100 * res["fractions"][k][0] / res["fractions"][k][1] for k in labels]
    bars(path, "Pilot • variation and advantage differences", labels, values, "Prompts (%)")


def report():
    config = read(PILOT / "config.json")
    if config["id"] != experiment_id():
        raise ValueError("Experiment changed since sampling")
    questions = dataset("pilot")
    prompts = {q["id"]: q for q in questions}
    samples, audits, results, notes = [], [], {}, []
    for model in MODELS:
        rows, result = replay(model, questions)
        results[model] = result
        samples.extend(rows)
        review, missing = audit_sample(rows)
        audits.extend(
            dict(r, question=prompts[r["id"]]["messages"], truth=prompts[r["id"]]["truth"])
            for r in review
        )
        notes.append(f"- {model} 抽查 {len(review)} 条，未出现的类别为 {', '.join(missing) or '无'}。")
    chosen, reason = recommend(results)
    jsonl(PILOT / "pilot_samples.jsonl", samples)
    jsonl(PILOT / "review.jsonl", audits)
    save(
        PILOT / "suggestion.json",
        dict(id=config["id"], model=chosen, reason=reason, shared=CFG, metrics=results),
    )
    report_lines = [
        "# Qwen3 工具调用预实验",
        "",
        f"**建议模型为 {chosen}。** {reason}" if chosen else "**暂不选模。** " + reason,
        "",
        "仅使用训练集，两个模型各 256 题 × 4 次。所有生成逐条对照上游 F/C 并校验分解。",
        "先复核 review.jsonl 和各批次 perf.prefix。选模与预算由使用者确认，流程在此结束。",
        "",
        "![预实验](fig1.png)",
        "",
        "|指标|0.6B|1.7B|",
        "|---|---:|---:|",
    ]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["model", "metric", "numerator", "denominator", "value"])
    for category in ("fractions", "means"):
        for key in results[MODELS[0]][category]:
            table_row = [key]
            for model in MODELS:
                x = results[model][category][key]
                if category == "fractions":
                    writer.writerow([model, key, *x, x[0] / x[1] if x[1] else None])
                    table_row.append(ratio(x))
                else:
                    writer.writerow([model, key, "", "", x])
                    table_row.append(f"{x:.5g}" if x is not None else "—")
            report_lines.append("|" + "|".join(table_row) + "|")
    report_lines += [
        "",
        "## 复核与解读",
        "",
        *notes,
        "",
        "F_fail_C_floor 统计格式失败且原解析器触发最低分的回答。F_fail_EM 为格式失败但 EM 正确的回答。",
        "conflict、reverse、untie、tie 按全部回答对计数。sign 按回答计数。rank 为发生排序变化的题。",
        "direction 和 distance 只统计两边均非零的题，使用中心化单位向量的欧氏距离。",
        "different 统计排序或方向有变化的题，单侧及双侧零向量另列。比较两列的题数和实测 tokens/s 时需考虑生成长度。",
        "风险包括格式饱和、截断、格式和正确性解析耦合，以及无调用题的 C 恒为零。工程参考线仅用于筛选。",
    ]
    write(PILOT / "pilot_metrics.csv", buf.getvalue())
    plot(results, PILOT / "fig1.png")
    write(PILOT / "pilot_report.md", "\n".join(report_lines) + "\n")
    print(PILOT / "pilot_report.md", "suggestion", chosen, reason)


if __name__ == "__main__":
    sample_model(sys.argv[1])
