import json
import pytest
from experiment.scoring import score

A = {"name": "alpha", "parameters": {"a": 1, "b": "s"}}
B = {"name": "beta", "parameters": {"x": [1, 2]}}
NONE = "<think>ok</think>\n<response>Please specify a time.</response>"


def call(*items):
    return "<think>ok</think>\n<tool_call>\n" + "\n".join(map(json.dumps, items)) + "\n</tool_call>"


@pytest.mark.parametrize(
    "items,expected",
    [
        ([A], 1),
        ([dict(A, name="z")], 0),
        ([dict(A, parameters={"a": 1})], 0),
        ([dict(A, parameters=dict(A["parameters"], b="z"))], 0),
        ([dict(A, parameters=dict(A["parameters"], c=4))], 0),
        ([dict(A, parameters={"b": "s", "a": 1})], 1),
        ([A, A], 0),
        ([dict(A, parameters={"a": True, "b": "s"})], 0),
        ([dict(A, parameters={"a": 1.0, "b": "s"})], 0),
        ([dict(A, parameters={"a": "1", "b": "s"})], 0),
        ([{"name": "alpha"}], 0),
        ([dict(A, extra=1)], 0),
        ([{"parameters": {}}], 0),
        ([dict(A, parameters=[])], 0),
        ([None], 0),
    ],
)
def test_call(items, expected):
    r = score(call(*items), call(A))
    assert r["EM"] == expected and r["F"] == 1
    assert r["C"] == pytest.approx(sum(r[x] for x in "NKV"))
    if expected:
        assert r["C"] == 3 and r["joint"] == 1


def test_multiset_and_greedy():
    assert score(call(B, A), call(A, B))["EM"]
    assert not score(call(B, A), call(A, B), ordered=True)["EM"]
    assert not score(call(A, B), call(A, A, B))["EM"]
    assert score(call(B, A, A), call(A, A, B))["EM"]
    assert not score(call(dict(B, parameters={"x": [2, 1]})), call(B))["EM"]
    other = dict(A, parameters={"a": 2, "b": "s"})
    assert score(call(other, A), call(A, other))["C"] == 3
    assert score(call(A, A), call(A))["C"] == pytest.approx(2.25)
    assert score(call(A), call(A))["V"] == 1.5
    assert score(call(dict(A, name="z")), call(A))["C"] == -3


def test_no_call():
    assert score(NONE, NONE)["joint"] == 1
    for x in (
        "",
        "<think>x</think>",
        call(A),
        NONE[:-4],
        NONE.replace("Please specify a time.", " "),
        NONE + "<tool_call>",
        call(A).replace('"alpha"', "invalid"),
        "junk",
    ):
        r = score(x, NONE)
        assert not r["EM"] and all(r[k] == 0 for k in "CNKV")


def test_broken_and_decoupled():
    text = call(A)
    for t in (text[:-3], text.replace("<tool_call>", ""), "", NONE):
        r = score(t, text, truncated=True)
        assert not r["EM"] and r["C"] == -3 and r["truncated"]
    for t in (
        text.replace('"alpha"', "undefined"),
        text.replace('"a": 1', '"a": 0,"a": 1'),
        text.replace('"a": 1', '"a": NaN'),
    ):
        r = score(t, text)
        assert r["invalid_json"] and not r["EM"]
    r = score(text.replace("<think>", ""), text)
    assert r["EM"] and not r["F"] and r["C"] == 3
    r = score(text + text, text)
    assert not r["EM"] and r["C"] == 3
    assert not score("<think>" + text.split("</think>")[1] + "</think>", text)["EM"]
    assert score("<|im_start|>assistant\n" + text + "<|im_end|>", text)["score_input"] == text


def test_env(monkeypatch):
    monkeypatch.setenv("COARSEREWARD", "1")
    with pytest.raises(ValueError):
        score(call(A), call(B))


def test_embedded_turn_cannot_hide_extra_call():
    r = score(call(B) + "<|im_start|>assistant\n" + call(A), call(A))
    assert r["C"] == 3 and r["EM"] == 0 and r["parse"] == "embedded_control"
