"""Single-device PPO using the pinned verl loss and full-precision AdamW master copies."""

import random
from pathlib import Path

import numpy as np
import torch

from .common import CFG
from .vendor.core_algos import compute_policy_loss
from .vendor.torch_functional import logprobs_of_labels_v2


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def log_probs(actor, examples, pad):
    device = next(actor.parameters()).device
    left = max(len(p) for p, _ in examples)
    right = max(len(r) for _, r in examples)
    ids = torch.full((len(examples), left + right), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, (p, r) in enumerate(examples):
        start, end = left - len(p), left + len(r)
        ids[i, start:end] = torch.tensor(p + r, device=device)
        mask[i, start:end] = 1
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    # The final prompt token predicts the first response token. Include sampled EOS.
    logits = (
        actor(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            use_cache=False,
            logits_to_keep=right + 1,
        )
        .logits[:, :-1]
        .float()
    )
    return logprobs_of_labels_v2(logits, ids[:, left:]), mask[:, left:]


class Policy:
    def __init__(self, actor, pad, micro=None):
        self.actor = actor.train()
        self.pad = pad
        self.micro = micro or CFG["micro_responses"]
        self.params = list(actor.parameters())
        self.count = sum(p.numel() for p in self.params)
        if not all(p.requires_grad for p in self.params):
            raise ValueError("All parameters must be trainable")
        if CFG["gradient_checkpointing"]:
            actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # 1e-6 updates can vanish under BF16 rounding. Only the forward copy is rounded.
        self.master = [torch.nn.Parameter(p.detach().float().clone()) for p in self.params]
        self.optim = torch.optim.AdamW(
            self.master, lr=CFG["lr"], weight_decay=CFG["weight_decay"], foreach=False
        )
        self.updates = 0

    @torch.no_grad()
    def refresh(self):
        for a, b in zip(self.params, self.master):
            a.copy_(b)

    @torch.no_grad()
    def old_policy(self, examples):
        records = []
        for batch in chunks(examples, self.micro):
            logp, _ = log_probs(self.actor, batch, self.pad)
            records.extend(row[: len(r)].clone() for row, (_, r) in zip(logp, batch))
        return records

    def update(self, examples, advantages, mini=None):
        mini = mini or CFG["mini_questions"] * CFG["samples"]
        if len(examples) != len(advantages) or len(examples) % mini:
            raise ValueError("Incomplete PPO minibatch")
        # Cache the SAME old policy for both PPO minibatches before any optimizer update.
        old = self.old_policy(examples)
        metrics = []
        for indices in chunks(list(range(len(examples))), mini):
            total = sum(len(examples[i][1]) for i in indices)
            self.optim.zero_grad(set_to_none=True)
            stats = np.zeros(3)
            for ids in chunks(indices, self.micro):
                batch = [examples[i] for i in ids]
                logp, mask = log_probs(self.actor, batch, self.pad)
                previous = torch.nn.utils.rnn.pad_sequence([old[i] for i in ids], batch_first=True)
                adv = advantages[ids].to(logp.device)[:, None]
                loss, clip, kl = compute_policy_loss(previous, logp, adv, mask, CFG["clip"])
                # Recover token-mean over the full minibatch, independent of padding/micro size.
                scale = sum(len(r) for _, r in batch) / total
                (loss * scale).backward()
                stats += np.array([loss.item(), clip.item(), kl.item()]) * scale
                for p, master in zip(self.params, self.master):
                    if p.grad is None:
                        raise RuntimeError("Disconnected trainable parameter")
                    if master.grad is None:
                        master.grad = p.grad.float()
                    else:
                        master.grad.add_(p.grad)
                    p.grad = None
                del logp, loss, clip, kl
            norm = torch.nn.utils.clip_grad_norm_(self.master, CFG["grad_clip"], error_if_nonfinite=True)
            self.optim.step()
            self.optim.zero_grad(set_to_none=True)
            self.refresh()
            self.updates += 1
            metrics.append(
                dict(
                    grad_norm=norm.item(),
                    loss=float(stats[0]),
                    clipfrac=float(stats[1]),
                    approx_kl=float(stats[2]),
                )
            )
        return metrics

    def save(self, path: Path, step, config_id, cursor):
        tmp = path.with_suffix(".tmp")
        state = dict(
            step=step,
            config_id=config_id,
            cursor=cursor,
            updates=self.updates,
            master=[p.detach() for p in self.master],
            optimizer=self.optim.state_dict(),
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if self.master[0].is_cuda else [],
        )
        torch.save(state, tmp)
        tmp.replace(path)

    @torch.no_grad()
    def restore(self, path, config_id):
        # Only load the experiment's own local checkpoint. No user-supplied pickle path.
        data = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if data["config_id"] != config_id:
            raise ValueError("Checkpoint configuration mismatch")
        for p, saved in zip(self.master, data["master"], strict=True):
            p.copy_(saved)
        self.refresh()
        self.optim.load_state_dict(data["optimizer"])
        self.updates = data["updates"]
        random.setstate(data["python"])
        np.random.set_state(data["numpy"])
        torch.set_rng_state(data["torch"])
        if data["cuda"]:
            torch.cuda.set_rng_state_all(data["cuda"])
        return data["step"], data["cursor"]
