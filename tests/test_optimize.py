import random
import pytest
import numpy as np

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from experiment.optimize import Policy, log_probs


def tiny():
    cfg = Qwen3Config(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(cfg)


def test_update_resume(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    p = Policy(tiny(), pad=0, micro=2)
    examples = [([5, 6, 9], [4, 5]), ([2, 7], [8]), ([1, 2], [5, 3, 7]), ([8], [9])]
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])
    alone, _ = log_probs(p.actor, examples[1:2], 0)
    together, mask = log_probs(p.actor, examples, 0)
    torch.testing.assert_close(alone[0, 0], together[1, 0])
    assert mask.sum() == 7
    origin = p.params[0].clone()
    metrics = p.update(examples, adv, mini=2)
    assert len(metrics) == 2 and all(m["grad_norm"] > 0 for m in metrics)
    assert not torch.equal(origin, p.params[0])
    path = tmp_path / "latest.pt"
    p.save(path, 1, "ABC", 4)
    rng = (torch.rand(1).item(), random.random(), np.random.rand())
    p.update(examples, adv, mini=2)
    q = Policy(tiny(), pad=0, micro=2)
    assert q.restore(path, "ABC") == (1, 4)
    assert rng == (torch.rand(1).item(), random.random(), np.random.rand())
    q.update(examples, adv, mini=2)
    assert p.updates == q.updates == 4
    for a, b in zip(p.params, q.params):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError):
        q.restore(path, "different")


def test_variable_microbatch():
    torch.manual_seed(123)
    torch.set_num_threads(1)
    import copy

    actor = tiny()
    first, second = Policy(actor, 0, 1), Policy(copy.deepcopy(actor), 0, 3)
    examples = [([1, 5], [4, 5]), ([2, 7], [8]), ([1, 2], [5, 3, 7]), ([8], [9])]
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])
    a, b = [p.update(examples, adv, mini=4)[0] for p in (first, second)]
    assert a["loss"] == pytest.approx(b["loss"])
    assert a["grad_norm"] == pytest.approx(b["grad_norm"])
