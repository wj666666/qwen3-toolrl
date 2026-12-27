"""One scalar per response, normalized before token broadcast or mini-batching."""

import numpy as np
from .common import CFG, GROUPS

EPS = CFG["epsilon"]


def z(values, axis):
    centered = values - values.mean(axis=axis, keepdims=True)
    sd = values.std(axis=axis, ddof=1, keepdims=True)
    return np.where(np.ptp(values, axis=axis, keepdims=True) == 0, 0, centered / (sd + EPS))


def arrays(rows):
    g = CFG["samples"]
    if not rows or len(rows) % g:
        raise ValueError("Incomplete groups")
    for start in range(0, len(rows), g):
        group = rows[start : start + g]
        if len({r["id"] for r in group}) != 1 or [r["sample"] for r in group] != list(range(g)):
            raise ValueError("Invalid prompt grouping")
    rewards = {key: np.array([r[key] for r in rows], dtype=np.float64).reshape(-1, g) for key in "FCNKV"}
    if not all(np.isfinite(v).all() for v in rewards.values()) or np.any(
        abs(rewards["C"] - sum(rewards[x] for x in "NKV")) >= EPS
    ):
        raise ValueError("Invalid reward decomposition")
    return rewards


def offline(rows):
    r = arrays(rows)
    result = {}
    for group, cfg in GROUPS.items():
        dims = [r[x] for x in cfg["rewards"]]
        if cfg["algorithm"] == "grpo":
            result[group] = z(sum(dims), 1)
        else:
            result[group] = z(sum(z(x, 1) for x in dims), None)
    return result


def training(rows, group):
    """Run the pinned verl operator with one valid location per response."""
    import torch
    from .vendor.core_algos import compute_grpo_outcome_advantage

    values = arrays(rows)
    cfg = GROUPS[group]
    ids = np.arange(len(rows)) // CFG["samples"]

    def normalize(x):
        t = torch.from_numpy(x.reshape(-1, 1))
        result, _ = compute_grpo_outcome_advantage(t, torch.ones_like(t), ids, EPS)
        return result.flatten()

    dims = [values[k] for k in cfg["rewards"]]
    if cfg["algorithm"] == "grpo":
        out = normalize(sum(dims))
    else:
        combined = sum(normalize(x) for x in dims)
        out = (combined - combined.mean()) / (combined.std(correction=1) + EPS)
    np.testing.assert_allclose(out.numpy(), offline(rows)[group].ravel(), atol=1e-7, rtol=1e-7)
    return out.float()
