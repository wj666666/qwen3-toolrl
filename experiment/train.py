"""Explicitly selected group only. The first A launch always stops after the audit."""

from time import perf_counter
import numpy as np
from .advantage import training
from .common import CFG, DATA, GROUPS, RUNS, SRC, digest, experiment_id, freeze, jsonl, read, save
from .data import dataset
from .diagnostics import analyze, summarize
from .pilot import PILOT
from .runtime import Engine, gpu_check, inputs


def setup(model, group, budget):
    suggestion = read(PILOT / "suggestion.json")
    if suggestion["id"] != experiment_id() or not suggestion["model"]:
        raise ValueError("Pilot outdated, incomplete or insufficient signal. Inspect the report.")
    if not (PILOT / "pilot_report.md").exists():
        raise ValueError("Run pilot-report before model selection")
    root = RUNS / "training"
    if not CFG["audit_step"] <= budget <= CFG["steps"]:
        raise ValueError("Budget outside shared schedule")
    order = read(DATA / "order.json")[: budget * CFG["questions"]]
    shared = dict(
        id=experiment_id(),
        model=model,
        revision=SRC["models"][model]["revision"],
        budget=budget,
        shared=CFG,
        order=digest(order),
        repeated=len(order) - len(set(order)),
    )
    if group != "A" and not read(root / "A/audit.json")["passed"]:
        raise ValueError("Complete A audit first")
    freeze(root / "selection.json", shared)
    directory = root / group
    config = dict(shared, ablation=GROUPS[group])
    freeze(directory / "config.json", config)
    return directory, order, digest(config)


def validate_policy(directory, engine, step):
    t = perf_counter()
    questions = dataset("val")
    rows = []
    for i in range(0, len(questions), CFG["questions"]):
        batch, _ = engine.sample(questions[i : i + CFG["questions"]], step, greedy=True)
        rows.extend(batch)
    jsonl(directory / f"val_{step:04}.jsonl", rows)
    means, fractions = summarize(rows)
    return dict(means=means, fractions=fractions, seconds=perf_counter() - t)


def budget_estimate(logs, budget, test_size, price=0.0, evaluation_s=None):
    if price < 0 or (evaluation_s is not None and evaluation_s < 0):
        raise ValueError("Invalid hourly price or evaluation time")
    warm = logs[2:]
    avg = float(np.mean([r["step_s"] for r in warm]))
    saves = [r["save_s"] for r in logs if "save_s" in r]
    vals = [r["val"] for r in logs if "val" in r]
    val_s = float(np.mean([x["seconds"] for x in vals]))
    save_s = float(np.mean(saves))
    per_test = (
        evaluation_s if evaluation_s is not None else val_s * test_size / vals[-1]["fractions"]["EM"][1]
    )
    remaining = 3 * budget - len(logs)
    checkpoints = {i for i in range(1, budget + 1) if i % CFG["validate_every"] == 0} | {budget}
    remaining_checks = len(checkpoints) * 3 - len(checkpoints.intersection(range(1, len(logs) + 1)))
    seconds = remaining * avg + remaining_checks * (val_s + save_s) + 4 * per_test
    return dict(
        warm_step_s=avg,
        remaining_rollouts=remaining,
        seconds=seconds,
        hourly_price=price,
        cost=seconds / 3600 * price if price else None,
        validation_s=val_s,
        save_s=save_s,
        evaluation_s_per_model=per_test,
        evaluation_estimated=evaluation_s is None,
    )


def estimate(budget, price, eval_s):
    if not CFG["audit_step"] <= budget <= CFG["steps"]:
        raise ValueError("Use 10 to 125 rollout steps")
    path = RUNS / "training" / "A"
    logs = [read(path / "metrics" / f"{i:04}.json") for i in range(1, CFG["audit_step"] + 1)]
    return budget_estimate(logs, budget, len(read(DATA / "splits.json")["test"]), price, eval_s)


def audit(directory, budget, price, eval_s):
    logs = [read(directory / "metrics" / f"{i:04}.json") for i in range(1, CFG["audit_step"] + 1)]
    passed = (
        all(x["trainable"] > 0 and x["synced"] > 0 and len(x["ppo"]) == 2 for x in logs)
        and any(m["grad_norm"] > 0 for x in logs for m in x["ppo"])
        and logs[-1]["val"]["fractions"]["EM"][1] == len(read(DATA / "splits.json")["val"])
    )
    result = dict(
        passed=passed,
        trainable=logs[-1]["trainable"],
        estimate=budget_estimate(logs, budget, len(read(DATA / "splits.json")["test"]), price, eval_s),
    )
    save(directory / "audit.json", result)
    print("A audit", result, "Inspect validation and checkpoint before --resume.")
    if not passed:
        raise RuntimeError("Audit failed")


def build_actor(path):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")


def train(model, group, budget, resume=False, price=0, eval_s=None):
    import torch
    from .optimize import Policy

    info = gpu_check()
    directory, order, key = setup(model, group, budget)
    freeze(directory / "env.json", info)
    checkpoint = directory / "latest.pt"
    if resume != checkpoint.exists():
        raise ValueError(
            "Use --resume only with an existing checkpoint. Start fresh in a clean directory."
        )
    if (directory / "final.json").exists():
        raise ValueError("Group already completed")
    data = {r["id"]: r for r in dataset("train")}
    engine = Engine(model)
    actor = build_actor(engine.path)
    policy = Policy(actor, engine.tok.pad_token_id)
    size = CFG["questions"]
    start = 0
    if resume:
        start, cursor = policy.restore(checkpoint, key)
        if cursor != start * size or policy.updates != 2 * start:
            raise ValueError("Checkpoint data position mismatch")
        if group == "A" and start == CFG["audit_step"]:
            audit(directory, budget, price, eval_s)
    engine.sync(actor)
    for step in range(start + 1, budget + 1):
        t = perf_counter()
        questions = [data[k] for k in order[(step - 1) * size : step * size]]
        rows, perf = engine.sample(questions, step)
        examples = [
            (inputs(engine.tok, q), rows[i * CFG["samples"] + j]["token_ids"])
            for i, q in enumerate(questions)
            for j in range(CFG["samples"])
        ]
        adv = training(rows, group)
        diagnostics = analyze(rows)
        jsonl(directory / "samples" / f"{step:04}.jsonl", rows)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        update_t = perf_counter()
        ppo = policy.update(examples, adv)
        synced = engine.sync(actor)
        torch.cuda.synchronize()
        metrics = dict(
            step=step,
            updates=policy.updates,
            ppo=ppo,
            synced=synced,
            trainable=policy.count,
            **perf,
            diagnostics=diagnostics,
            F=float(np.mean([r["F"] for r in rows])),
            C=diagnostics["means"]["C"],
            mean_length=diagnostics["means"]["mean_length"],
            update_peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
            update_s=perf_counter() - update_t,
            step_s=perf_counter() - t,
        )
        is_audit = group == "A" and step == CFG["audit_step"]
        saving = is_audit or step % CFG["validate_every"] == 0 or step == budget
        if saving:
            metrics["val"] = validate_policy(directory, engine, step)
            save_t = perf_counter()
            policy.save(checkpoint, step, key, step * size)
            metrics.update(save_s=perf_counter() - save_t, checkpoint="latest.pt")
        save(directory / "metrics" / f"{step:04}.json", metrics)
        print(group, step, metrics["C"], metrics["F"], metrics["step_s"], flush=True)
        if is_audit:
            audit(directory, budget, price, eval_s)
            if budget > step:
                return
    final = directory / "final"
    actor.save_pretrained(final, safe_serialization=True)
    engine.tok.save_pretrained(final)
    save(
        directory / "final.json",
        dict(config_id=key, step=budget, updates=policy.updates, checkpoint="final", resume="latest.pt"),
    )
