import pytest
from experiment import pilot
from experiment.__main__ import main
from experiment.common import CFG, DATA, MODELS, experiment_id, read, save
from experiment.data import fingerprint, schedule, depends_on_prior
from experiment.evaluation import aggregate, aligned, paired
from experiment.scoring import score

TRUTH = '<think>ok</think>\n<tool_call>\n{"name":"x","parameters":{"x":2}}\n</tool_call>'


def fake_question(i):
    return dict(id=str(i), truth=TRUTH, messages=[{}, {"content": "example"}], ordered=False)


def fake(q, text, j=0, m="0.6B", step=0):
    return dict(
        id=q["id"],
        model=m,
        sample=j,
        step=step,
        token_ids=[0],
        length=1,
        finish="stop",
        **score(text, TRUTH),
    )


def test_data_and_schedule():
    order = schedule(["a", "b", "c"], 7)
    assert set(order[:3]) == set("abc") and order == schedule(["a", "b", "c"], 7)
    ids = read(DATA / "splits.json")
    full = ids["train"] + ids["val"] + ids["test"]
    assert len(set(full)) == len(full)
    assert set(ids["pilot"]) <= set(ids["train"]) and len(ids["pilot"]) == 256
    assert read(DATA / "order.json") == schedule(ids["train"], CFG["steps"] * 32)
    assert depends_on_prior([{"parameters": {}}, {"parameters": {"arg": "call_1.result"}}])
    assert not depends_on_prior([{"parameters": {}}, {"parameters": {"hex": "#000000"}}])
    a = [
        {"content": '1. Name: A\nParameters: {"a":1,"b":2}\n2. Name: B\nParameters: {}'},
        {"content": "  What  time? "},
    ]
    b = [
        {"content": '1. Name: B\nParameters: {}\n2. Name: A\nParameters: {"b":2,"a":1}'},
        {"content": "what time?"},
    ]
    assert fingerprint(a) == fingerprint(b)


def test_default_only_pilot(monkeypatch):
    calls = []
    monkeypatch.setattr(pilot, "run", lambda: calls.append(True))
    main([])
    assert calls == [True]
    with pytest.raises(SystemExit):
        main(["train", "--group", "A"])
    with pytest.raises(SystemExit):
        main(["train", "--model", "0.6B"])


def test_summary_alignment(tmp_path):
    questions = list(map(fake_question, range(4)))
    a = [fake(q, TRUTH if i < 2 else "") for i, q in enumerate(questions)]
    b = [fake(q, TRUTH if i > 0 else "") for i, q in enumerate(questions)]
    assert aligned(questions, b[::-1]) == b
    for broken in [a[:-1], a[:-1] + [a[0]]]:
        with pytest.raises(ValueError):
            aligned(questions, broken)
    with pytest.raises(ValueError):
        paired(a, b[::-1])
    d = paired(b, a)["EM"]
    assert d["delta"] == 25 and d["up"] == 2 and d["down"] == 1
    assert paired(a, a)["EM"]["ci"] == [0, 0]
    logs = {
        k: [dict(step=1, C=0, F=0.5, diagnostics={"fractions": {"zero_" + k: [1, 32]}})] for k in "ABC"
    }
    aggregate(questions, dict(Base=a, A=a, B=b, C=b), logs, tmp_path)
    assert all(
        (tmp_path / name).stat().st_size > 0
        for name in ("fig2.png", "fig3.png", "report.md", "cases.jsonl", "metrics.csv")
    )
    assert read(tmp_path / "statistics.json")["differences"]["B−A"]["EM"] == d


def test_pilot_report(tmp_path, monkeypatch):
    questions = list(map(fake_question, range(256)))
    monkeypatch.setattr(pilot, "PILOT", tmp_path)
    monkeypatch.setattr(pilot, "dataset", lambda s: questions)
    save(tmp_path / "config.json", dict(id=experiment_id()))
    for m in MODELS:
        for i, block in pilot.batches(questions):
            raw = [TRUTH, TRUTH[7:], TRUTH.replace('"x":2', '"x":0'), ""]
            rows = [fake(q, text, j, m, i) for q in block for j, text in enumerate(raw)]
            save(
                tmp_path / m / f"{i:03}.json",
                dict(samples=rows, perf=dict(generation_s=10, generation_peak_GiB=5)),
            )
    pilot.report()
    assert len((tmp_path / "pilot_samples.jsonl").read_text(encoding="utf8").splitlines()) == 2048
    assert len((tmp_path / "review.jsonl").read_text(encoding="utf8").splitlines()) == 40
    assert (tmp_path / "fig1.png").stat().st_size > 0
    assert read(tmp_path / "suggestion.json")["model"] in (None, "1.7B")
