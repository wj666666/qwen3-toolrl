"""Build a deterministic, length-filtered, disjoint cache from pinned parquet files."""

from collections import Counter, defaultdict
import json
import random
import re
import unicodedata

from .assets import model_dir, parquet
from .common import CACHE, CFG, DATA, MODELS, SRC, digest, dump, jsonl, lines, read, save, sha, write
from .scoring import gold, score


def normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprint(messages):
    system, user = (x["content"] for x in messages)
    tools = system.split("**Available Tools**")[-1].split("**Steps for Each Turn**")[0]
    blocks = re.split(r"(?m)^\d+\.\s+Name:\s*", tools)
    entries = []
    for block in blocks[1:] or blocks:
        name, sep, params = block.rpartition("Parameters: ")
        try:
            entries.append(normal(name + sep + dump(json.loads(params))))
        except ValueError:
            entries.append(normal(block))
    return digest([normal(user), sorted(entries)])


def depends_on_prior(calls):
    # RLLA represents simultaneous calls in one block. Explicit result references are ordered.
    return len(calls) > 1 and any(
        re.search(
            r'(\$\{|\$ref\b|[$#]\d{1,2}(?=[.\["])|<result\b|\b(?:result_of|call_\d+\.result))',
            dump(c["parameters"]),
            re.I,
        )
        for c in calls
    )


def schedule(ids, count):
    if not ids:
        raise ValueError("Empty training set")
    rng = random.Random(CFG["seed"])
    output = []
    while len(output) < count:
        epoch = ids.copy()
        rng.shuffle(epoch)
        output.extend(epoch)
    return output[:count]


def counts(rows):
    return dict(
        total=len(rows), **{k: sum(r["kind"] == k for r in rows) for k in ("none", "single", "multi")}
    )


def render(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=CFG["enable_thinking"]
    )
    if not text.endswith("<|im_start|>assistant\n"):
        raise ValueError("Unexpected assistant prefix, inspect template")
    return text


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokens = [AutoTokenizer.from_pretrained(model_dir(m), local_files_only=True) for m in MODELS]
    if tokens[0].chat_template != tokens[1].chat_template:
        raise ValueError("Template mismatch")
    write(DATA / "chat_template.jinja", tokens[0].chat_template)
    grouped = defaultdict(list)
    manifest = dict(
        sources=SRC,
        seed=CFG["seed"],
        max_input=CFG["max_input"],
        enable_thinking=CFG["enable_thinking"],
        files={},
    )
    for name in SRC["parquet"]:
        table = pq.ParquetFile(parquet(name)).read()
        examples = table.to_pylist()
        stats = manifest["files"][name] = dict(
            fields=table.column_names, example=examples[0], before=len(examples)
        )
        texts = [render(tokens[0], x["prompt"]) for x in examples]
        encoded = tokens[0](texts, add_special_tokens=False)["input_ids"]
        if (
            texts != [render(tokens[1], x["prompt"]) for x in examples]
            or encoded != tokens[1](texts, add_special_tokens=False)["input_ids"]
        ):
            raise ValueError("Tokenizer disagreement")
        lengths = sorted(map(len, encoded))
        stats.update(
            p95=lengths[int(0.95 * (len(lengths) - 1))],
            maximum=lengths[-1],
            too_long=sum(n > CFG["max_input"] for n in lengths),
        )
        rows = []
        stats["invalid_labels"] = []
        for i, (x, ids) in enumerate(zip(examples, encoded)):
            truth = x["reward_model"]["ground_truth"]
            calls = gold(truth)
            result = score(truth, truth)
            if not result["EM"]:
                stats["invalid_labels"].append(
                    dict(row=i, reason=result["parse"], empty_names=sum(not c["name"] for c in calls))
                )
                continue
            if len(ids) > CFG["max_input"]:
                continue
            key = fingerprint(x["prompt"])
            item = dict(
                id=key,
                source=name,
                row=i,
                truth=truth,
                messages=x["prompt"],
                length=len(ids),
                ordered=depends_on_prior(calls),
                kind="none" if not calls else "single" if len(calls) == 1 else "multi",
            )
            grouped[key].append(item)
            rows.append(item)
        stats["after_length"] = counts(rows)
    train, test, duplicates = [], [], []
    for key, group in grouped.items():
        # Hold-out examples have priority even in the event of overlap.
        group.sort(key=lambda x: x["source"] != "test.parquet")
        chosen = group[0]
        if len(group) > 1:
            duplicates.append(
                dict(
                    id=key,
                    locations=[[x["source"], x["row"]] for x in group],
                    distinct_labels=len({x["truth"] for x in group}),
                )
            )
        (test if chosen["source"] == "test.parquet" else train).append(chosen)
    if not test:
        raise ValueError("Pinned source lost its independent test split")
    rng = random.Random(CFG["seed"])
    rng.shuffle(train)
    split = round(len(train) * 0.1)
    parts = dict(train=train[split:], val=train[:split], test=test)
    ids = {k: [x["id"] for x in rows] for k, rows in parts.items()}
    pilot = random.Random(CFG["seed"]).sample(ids["train"], CFG["pilot_questions"])
    ids["pilot"] = pilot
    train_ids = schedule(ids["train"], CFG["questions"] * CFG["steps"])
    save(DATA / "splits.json", ids)
    save(DATA / "order.json", train_ids)
    manifest.update(
        duplicates=duplicates,
        splits={k: counts(v) for k, v in parts.items()},
        ordered_ids=[r["id"] for rows in parts.values() for r in rows if r["ordered"]],
        steps=CFG["steps"],
        draws=len(train_ids),
        repeats=len(train_ids) - len(set(train_ids)),
        occurrences=dict(Counter(Counter(train_ids).values())),
    )
    for key, rows in parts.items():
        jsonl(CACHE / f"{key}.jsonl", rows)
    example = next(x for x in parts["train"] if x["id"] == pilot[0])
    text = render(tokens[0], example["messages"])
    write(DATA / "pilot_prompt.txt", text)
    manifest["prompt_tail"] = text[-120:]
    manifest["sha256"] = {
        p.name: sha(p)
        for p in [
            DATA / "splits.json",
            DATA / "order.json",
            DATA / "chat_template.jinja",
            DATA / "pilot_prompt.txt",
            *(CACHE / f"{key}.jsonl" for key in parts),
        ]
    }
    save(DATA / "manifest.json", manifest)
    print(json.dumps(manifest["splits"]), "repeat draws", manifest["repeats"])


def dataset(split):
    manifest = read(DATA / "manifest.json")
    for k in ("max_input", "seed", "enable_thinking", "steps"):
        if manifest[k] != CFG[k]:
            raise ValueError(f"Changed {k}, rerun prepare")
    if manifest["sources"] != SRC:
        raise ValueError("Source revisions changed")
    source = "train" if split == "pilot" else split
    path = CACHE / f"{source}.jsonl"
    for f in [path, DATA / "splits.json", DATA / "order.json", DATA / "chat_template.jinja"]:
        if sha(f) != manifest["sha256"][f.name]:
            raise ValueError(f"Cache drift: {f}")
    rows = {x["id"]: x for x in lines(path)}
    return [rows[k] for k in read(DATA / "splits.json")[split]]
