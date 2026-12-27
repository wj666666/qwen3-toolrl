"""ToolRL-compatible training rewards and an independent, type-strict EM."""

from collections import Counter
from contextlib import redirect_stdout
from functools import lru_cache
import io
import json
import os
import re
from .common import dump
from .vendor import rlla


def reference(text, truth):
    if not __debug__:
        raise RuntimeError("Upstream scorer requires Python assertions. Disable -O.")
    for k in (
        "REFINEDREWARD",
        "COARSEREWARD",
        "INTERMEDIATEREWARD",
        "WITHLENGTH",
        "SCHEDULEREWARD",
        "CORRECTMAX1",
        "MAX1STEP30MAX3",
    ):
        if os.getenv(k) == "1":
            raise ValueError(f"Unset {k} before scoring")
    previous = os.environ.get("EXPERIMENT_NAME")
    try:
        os.environ["EXPERIMENT_NAME"] = "qwen3"
        with redirect_stdout(io.StringIO()):
            _, f, c, _ = rlla.compute_score(text, truth)
        return f, c
    finally:
        if previous is None:
            os.environ.pop("EXPERIMENT_NAME", None)
        else:
            os.environ["EXPERIMENT_NAME"] = previous


def format_score(text, truth):
    pattern = r"^<think>.*?</think>"
    for tag, body in (("tool_call", r"\n.*?\n"), ("response", ".*?")):
        if f"<{tag}>" in truth:
            if text.count(f"<{tag}>") != 1 or text.count(f"</{tag}>") != 1:
                return 0
            pattern += rf"\n<{tag}>{body}</{tag}>"
    return int(re.search(pattern + "$", text, re.S) is not None)


def _original_calls(text):
    if "<tool_call>" not in text or "</tool_call>" not in text:
        raise ValueError("missing delimiter")
    first = text.split("<tool_call>")[1].split("</tool_call>")[0].strip()
    return [json.loads(x) for x in first.split("\n")]


@lru_cache(maxsize=8192)
def gold(truth):
    return _original_calls(truth) if "<tool_call>" in truth else []


def _match(expected, actual):
    """A single greedy assignment for all three raw dimensions, including ties."""
    name = rlla.match_score([t["name"] for t in expected], [t["name"] for t in actual])
    keys = values = 0
    used = set()
    for target in expected:
        params = target["parameters"]
        best, best_i = (0, 0), None
        for i, tool in enumerate(actual):
            if i in used or tool["name"] != target["name"]:
                continue
            args = tool["parameters"]
            k = rlla.match_score(list(params), list(args.keys()))
            v = sum(key in args and args[key] == val for key, val in params.items())
            if k + v > sum(best):
                best, best_i = (k, v), i
        if best_i is not None:
            used.add(best_i)
            keys += best[0]
            values += best[1]
    return name, keys, values


def decompose(text, expected):
    if not expected:
        return 0.0, 0.0, 0.0, "no_call_target"
    capacities = (1, len(expected), sum(len(t["parameters"]) for t in expected))
    try:
        raw = _match(expected, _original_calls(text))
        state = "parsed"
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError, OverflowError):
        raw = (0, 0, 0)
        state = "minimum"
    # Each available raw point contributes -3/D at zero and +3/D at one.
    # This reproduces the affine offset, including the parser's floor at zero raw points.
    return (*(3 * (2 * x - cap) / sum(capacities) for x, cap in zip(raw, capacities)), state)


def _unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate JSON key")
    return d


def _invalid(value):
    raise ValueError(f"non-JSON constant {value}")


def parse_calls(text):
    """Parse complete payloads only. A broken <think> layout can still have correct calls."""
    blocks = list(re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.S))
    tags = re.findall(r"</?tool_call\b[^>]*>", text)
    if len(re.findall(r"</?tool_call\b", text)) != 2 * len(blocks) or len(tags) != 2 * len(blocks):
        return None, "broken_tag"
    if not blocks:
        return [], "absent"
    decoder = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_invalid)
    calls = []
    try:
        for block in blocks:
            payload = block[1].strip()
            if not payload:
                return None, "invalid_json"
            while payload:
                item, pos = decoder.raw_decode(payload)
                if (
                    not isinstance(item, dict)
                    or set(item) != {"name", "parameters"}
                    or not isinstance(item["name"], str)
                    or not item["name"].strip()
                    or not isinstance(item["parameters"], dict)
                ):
                    return None, "invalid_schema"
                dump(item)  # Reject overflow to infinity.
                calls.append(item)
                if payload[pos:] and not payload[pos].isspace():
                    return None, "invalid_json"
                payload = payload[pos:].lstrip()
    except (ValueError, RecursionError, OverflowError):
        return None, "invalid_json"
    return calls, "parsed"


def exact(text, expected, ordered=False):
    calls, status = parse_calls(text)
    return _exact_parsed(text, expected, ordered, calls, status)


def _exact_parsed(text, expected, ordered, calls, status):
    if "<|im_start|>" in text or "<|im_end|>" in text:
        return 0, "embedded_control"
    if calls is None:
        return 0, status
    if not expected:
        ok = (
            not calls
            and text.count("<response>") == text.count("</response>") == 1
            and text.count("<think>") == text.count("</think>") == 1
            and re.fullmatch(r"<think>.*?</think>\s*<response>\s*\S.*?</response>", text, re.S)
        )
        return int(bool(ok)), "valid_no_call" if ok else "invalid_no_call"
    # Never accept calls mentioned solely inside a closed thought or a prose response.
    body = re.sub(r"<(think|response)>.*?</\1>", "", text, flags=re.S)
    if body.count("<tool_call>") != text.count("<tool_call>"):
        return 0, "embedded"
    a, b = [dump(x) for x in calls], [dump(x) for x in expected]
    return int(a == b if ordered else Counter(a) == Counter(b)), status


def score(raw, truth, ordered=False, truncated=False):
    text = raw.split("<|im_start|>assistant")[-1].split("<|im_end|>")[0].strip()
    expected = gold(truth)
    f = format_score(text, truth)
    n, k, v, reward_parse = decompose(text, expected)
    original_f, c = reference(raw, truth)
    if original_f != f or not -3 <= c <= 3 or not abs(c - n - k - v) < 1e-6:
        raise ValueError(f"Upstream mismatch, stop before training: {f, original_f, c, n, k, v}")
    # The upstream extractor keeps only the last assistant turn. Do not let EM
    # discard extra calls when the model itself emits a second turn boundary.
    completion = raw.strip().removeprefix("<|im_start|>assistant").removesuffix("<|im_end|>").strip()
    parsed, state = parse_calls(completion)
    em, status = _exact_parsed(completion, expected, ordered, parsed, state)
    same_names = (
        bool(expected)
        and parsed is not None
        and Counter(t["name"] for t in parsed) == Counter(t["name"] for t in expected)
    )
    return dict(
        raw=raw,
        score_input=text,
        F=f,
        C=c,
        N=n,
        K=k,
        V=v,
        EM=em,
        joint=f * em,
        parse=status,
        reward_parse=reward_parse,
        same_names=same_names,
        invalid_json=int(status == "invalid_json"),
        truncated=int(truncated),
    )
