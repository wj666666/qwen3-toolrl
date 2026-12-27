import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
DATA = ROOT / "data"
RUNS = Path(os.environ.get("TOOLRL_RUNS", ROOT / "runs")).resolve()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def save(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def jsonl(path, rows):
    write(path, "".join(dump(r) + "\n" for r in rows))


def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


CFG = read(ROOT / "config/shared.json")
SRC = read(ROOT / "config/sources.json")
GROUPS = {k: read(ROOT / f"config/{k}.json") for k in "ABC"}
MODELS = tuple(SRC["models"])


def validate():
    fixed = dict(
        samples=4,
        questions=32,
        seed=42,
        mini_questions=16,
        pilot_questions=256,
        ppo_epochs=1,
        std_correction=1,
        batch_unit="response",
        dtype="bfloat16",
        kl=0,
        entropy=0,
        optimizer="AdamW",
        reduction="token_mean",
        temperature=1,
        top_p=1,
        top_k=-1,
        enable_thinking=True,
        audit_step=10,
        bootstrap=10000,
    )
    for key, value in fixed.items():
        if CFG[key] != value:
            raise ValueError(f"Unsupported {key} for plan B")
    if not 10 <= CFG["steps"] <= 125 or not 0 < CFG["micro_responses"] <= 64:
        raise ValueError("Invalid training budget or micro batch")
    for group, cfg in GROUPS.items():
        if (
            cfg["group"] != group
            or cfg["algorithm"] != ("grpo" if group == "A" else "gdpo")
            or cfg["rewards"] != list("FNKV" if group == "C" else "FC")
        ):
            raise ValueError(f"Unexpected {group} ablation")


def experiment_id():
    """Freeze implementation, inputs, protocols, hyperparameters and shared schedule."""
    files = sorted((ROOT / "experiment").rglob("*.py")) + [ROOT / "gpu.lock"]
    return digest(
        [
            CFG,
            SRC,
            GROUPS,
            sha(DATA / "manifest.json"),
            {p.relative_to(ROOT).as_posix(): digest(p.read_text(encoding="utf8")) for p in files},
        ]
    )


def freeze(path, config):
    if path.exists() and read(path) != config:
        raise ValueError(f"Configuration changed at {path}. Use a new run directory.")
    save(path, config)
