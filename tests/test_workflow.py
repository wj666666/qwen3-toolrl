"""No real generation or checkpoints. Run the production orchestration with a tiny CPU model."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from experiment import evaluation, train
from experiment.common import CFG, DATA, experiment_id, read, save
from experiment.scoring import score

GOLD = '<think>x</think>\n<tool_call>\n{"name":"demo","parameters":{"a":1}}\n</tool_call>'


def tiny_actor(path):
    torch.manual_seed(42)
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=24,
            hidden_size=16,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            tie_word_embeddings=True,
        )
    )


class DummyEngine:
    def __init__(self, model, checkpoint=None):
        self.model = model
        self.path = checkpoint or "fake"
        self.tok = SimpleNamespace(pad_token_id=0, save_pretrained=lambda p: None)

    def sync(self, actor):
        return len(list(actor.parameters()))

    def sample(self, questions, step, greedy=False):
        rows = []
        for q in questions:
            for j, raw in enumerate([GOLD] if greedy else [GOLD, "", GOLD[7:], GOLD[:-10]]):
                rows.append(
                    dict(
                        id=q["id"],
                        model=self.model,
                        sample=j,
                        step=step,
                        length=1,
                        finish="stop",
                        token_ids=[j + 1],
                        **score(raw, GOLD),
                    )
                )
        return rows, dict(generation_s=1, tokens_s=1, generation_peak_GiB=0)


def test_workflow(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setitem(CFG, "micro_responses", 64)
    monkeypatch.setitem(CFG, "gradient_checkpointing", False)
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(train, "PILOT", tmp_path / "pilot")
    monkeypatch.setattr(train, "inputs", lambda tok, q: [7, 8])
    monkeypatch.setattr(train, "build_actor", tiny_actor)
    monkeypatch.setattr(evaluation, "EVAL", tmp_path / "eval")
    monkeypatch.setattr(evaluation, "TRAIN", tmp_path / "training")
    monkeypatch.setattr(evaluation, "RUNS", tmp_path)
    ids = read(DATA / "splits.json")
    for mod in (train, evaluation):
        monkeypatch.setattr(mod, "Engine", DummyEngine)
        monkeypatch.setattr(mod, "gpu_check", lambda: {"simulated": True})
        monkeypatch.setattr(
            mod, "dataset", lambda s: [dict(id=i, truth=GOLD, ordered=False) for i in ids[s]]
        )
    for name in ("reset_peak_memory_stats", "synchronize", "empty_cache", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    save(train.PILOT / "suggestion.json", dict(id=experiment_id(), model="0.6B"))
    (train.PILOT / "pilot_report.md").touch()
    with pytest.raises(FileNotFoundError):
        train.train("0.6B", "B", 11)
    train.train("0.6B", "A", 11, price=3.5)
    folder = tmp_path / "training" / "A"
    assert read(folder / "audit.json")["passed"]
    cost = train.estimate(11, 3.5, 10)
    assert cost["remaining_rollouts"] == 23
    assert cost["cost"] == pytest.approx(cost["seconds"] / 3600 * 3.5)
    assert not cost["evaluation_estimated"]
    assert not (folder / "final.json").exists()
    with pytest.raises(ValueError):
        train.train("0.6B", "A", 12, resume=True)
    with pytest.raises(ValueError):
        train.train("1.7B", "A", 11, resume=True)
    train.train("0.6B", "A", 11, resume=True)
    assert read(folder / "final.json")["updates"] == 22
    for k in "BC":
        train.train("0.6B", k, 11)
    for k in evaluation.LABELS:
        evaluation.evaluate("0.6B", k)
        with pytest.raises(ValueError):
            evaluation.evaluate("0.6B", k)
    evaluation.summary()
    assert (tmp_path / "summary/report.md").exists()
