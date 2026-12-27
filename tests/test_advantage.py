import numpy as np
import pytest
from experiment.advantage import offline, training
from experiment.diagnostics import compare, analyze, recommend


def group(i, f, c, k=None):
    if k is None:
        k = [0] * 4
    return [
        dict(
            id=str(i),
            sample=j,
            F=f[j],
            C=c[j],
            N=c[j] - k[j],
            K=k[j],
            V=0,
            EM=0,
            joint=0,
            invalid_json=0,
            truncated=0,
            length=10 + j,
            reward_parse="parsed",
        )
        for j in range(4)
    ]


def batch():
    f = [1, 1, 0, 0]
    return (
        group(0, f, [-1, -1, 0, 0])
        + group(1, f, [0, 0, 0, 0])
        + group(2, [1] * 4, [2] * 4)
        + group(3, f, [-2, 0, 0, 2], [1, 1, -1, -1])
    )


def test_signals():
    out = offline(batch())
    for x in out.values():
        np.testing.assert_allclose(x[[0, 2]], 0, atol=1e-9)
        assert np.all(x[1, :2] > 0)
    assert not np.allclose(out["A"][3], out["B"][3])
    for x in offline(group(0, [1] * 4, [1] * 4)).values():
        assert not x.any()
    with pytest.raises(ValueError):
        offline(batch()[:-1])


def test_verl():
    torch = pytest.importorskip("torch")
    from experiment.vendor.torch_functional import masked_whiten

    for rows in [batch(), group(0, [1] * 4, [1] * 4), batch() * 8]:
        for name, expected in offline(rows).items():
            np.testing.assert_allclose(training(rows, name).numpy(), expected.ravel(), atol=1e-6)
    # Upstream's final token whitening differs whenever response lengths vary.
    v = torch.tensor([[-1.0, 0.0], [1.0, 1.0]])
    m = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    assert not torch.allclose(masked_whiten(v, m)[:, 0], torch.tensor([-0.7071, 0.7071]))


def test_comparisons():
    a = np.array([1.0, 0.0, -1.0, 0.0])
    assert not compare(a, a * 2)["different"]
    assert compare(a, -a)["reverse"] == 5
    assert compare(a, a * 0)["tie"] == 5
    assert compare(a * 0, a)["untie"] == 5
    assert compare(a * 0, a)["one_zero"]
    out = analyze(batch() * 8)
    assert out["fractions"]["both"] == [16, 32]
    assert out["fractions"]["conflict"][1] == 192
    data = {"0.6B": out, "1.7B": out}
    assert recommend(data)[0] == "1.7B"
    out["fractions"]["truncated"] = [7, 128]
    assert recommend(data)[0] is None


def test_no_signal_and_fallback():
    weak = analyze(group(0, [1] * 4, [1] * 4) * 32)
    assert recommend({"1.7B": weak, "0.6B": weak})[0] is None
    assert recommend({"1.7B": weak, "0.6B": analyze(batch() * 8)})[0] == "0.6B"


def test_one_zero_vector():
    change = compare(np.zeros(4), np.array([1.0, 0.0, 0.0, -1.0]))
    assert change["one_zero"] and change["rank"] and not change["nonzero"]
