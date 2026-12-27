from pathlib import Path
import time
import requests
from .common import CACHE, SRC, sha


def fetch(url, path: Path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        for attempt in range(3):
            try:
                offset = tmp.stat().st_size if tmp.exists() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with requests.get(url, stream=True, headers=headers, timeout=(15, 120)) as res:
                    if res.status_code == 416 and offset:
                        if sha(tmp) == expected:
                            tmp.replace(path)
                            return path
                        tmp.unlink()
                    res.raise_for_status()
                    partial = res.status_code == 206
                    if partial and not res.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise ValueError("Unexpected partial download range")
                    with tmp.open("ab" if partial else "wb") as f:
                        for block in res.iter_content(2**20):
                            f.write(block)
                if sha(tmp) != expected:
                    tmp.unlink()
                    raise ValueError(f"SHA-256 mismatch for {url}")
                tmp.replace(path)
                return path
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if sha(path) != expected:
        raise ValueError(f"Invalid cache file: {path}")
    return path


def parquet(name):
    rel = "dataset/rlla_4k/" + name
    return fetch(
        f"https://raw.githubusercontent.com/qiancheng0/ToolRL/{SRC['toolrl']}/{rel}",
        CACHE / "ToolRL" / rel,
        SRC["parquet"][name],
    )


def model_dir(model, weights=False):
    spec = SRC["models"][model]
    path = CACHE / f"Qwen3-{model}"
    files = dict(SRC["tokenizer"], **{"config.json": spec["config"]})
    if weights:
        files.update(spec["weights"])
    for f, h in files.items():
        url = f"https://huggingface.co/Qwen/{path.name}/resolve/{spec['revision']}/{f}"
        fetch(url, path / f, h)
    return path
