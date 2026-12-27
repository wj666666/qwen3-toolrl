"""Local-only model loading. No tool dispatch, chat server or remote model code."""

import importlib.metadata
import os
import platform
import random
import subprocess
from time import perf_counter

import numpy as np

from .assets import model_dir
from .common import CFG, DATA, ROOT, SRC, save
from .data import dataset, render
from .scoring import score


def environment():
    result = dict(
        platform=platform.platform(), python=platform.python_version(), verl_gdpo=SRC["gdpo"], gpu=None
    )
    for package in ("torch", "vllm", "transformers", "numpy", "tokenizers", "pyarrow"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    if result["torch"]:
        import torch

        result["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            result.update(
                gpu=p.name,
                memory_GiB=round(p.total_memory / 2**30, 2),
                capability=list(torch.cuda.get_device_capability(0)),
                torch_archs=torch.cuda.get_arch_list(),
                bf16=torch.cuda.is_bf16_supported(),
                visible_devices=torch.cuda.device_count(),
            )
            try:
                result["driver"] = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
                ).strip()
            except (OSError, subprocess.CalledProcessError):
                result["driver"] = None
    return result


def gpu_check():
    info = environment()
    if (
        not info["gpu"]
        or not info["vllm"]
        or not info["bf16"]
        or platform.system() != "Linux"
        or info["visible_devices"] != 1
    ):
        raise RuntimeError("Requires Linux, vLLM, and one visible CUDA BF16 GPU. Run 'check' first.")
    for key in ("torch", "transformers", "vllm", "tokenizers"):
        if f"{key}=={info[key].split('+')[0]}" not in (ROOT / "gpu.lock").read_text().splitlines():
            raise RuntimeError(f"Install gpu.lock before running, found {key}={info[key]}")
    import torch

    sm = "sm_" + "".join(map(str, info["capability"]))
    if sm not in info["torch_archs"]:
        print(f"Check CUDA compatibility: {sm} not listed in {info['torch_archs']}", flush=True)
    torch.ones((8, 8), device="cuda", dtype=torch.bfloat16).sum().item()
    return info


def seed_all():
    import torch

    random.seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])


def inputs(tokenizer, question):
    ids = tokenizer.encode(render(tokenizer, question["messages"]), add_special_tokens=False)
    if len(ids) != question["length"] or len(ids) > CFG["max_input"]:
        raise ValueError("Prompt length mismatch")
    return ids


def check_prefix(tokenizer, example, text):
    tail = render(tokenizer, example["messages"])[-90:]
    return dict(
        id=example["id"],
        prompt_tail=tail,
        start=text[:100],
        starts_think=text.lstrip().startswith("<think>"),
        duplicate_start=text.lstrip().startswith(("<think>\n<think>", "<think><think>")),
        empty_think=text.lstrip().startswith("<think>\n\n</think>"),
    )


def cpu_smoke(model, limit=24):
    """A prefix check on one training prompt, explicitly excluded from all pilot metrics."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed_all()
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    path = model_dir(model, weights=True)
    question = dataset("pilot")[0]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = inputs(tok, question)
    net = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, local_files_only=True
    ).eval()
    t = perf_counter()
    with torch.inference_mode():
        prompt = torch.tensor([ids])
        seq = net.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            max_new_tokens=limit,
            do_sample=True,
            top_p=1.0,
            temperature=1.0,
            top_k=0,
            pad_token_id=tok.pad_token_id,
        )
    generated = seq[0, len(ids) :].tolist()
    prefix = check_prefix(tok, question, tok.decode(generated, skip_special_tokens=True))
    record = dict(
        model=model,
        cpu_smoke_only=True,
        seconds=perf_counter() - t,
        prompt_tokens=len(ids),
        output_tokens=len(generated),
        token_ids=generated,
        **prefix,
    )
    save(DATA / f"cpu_prefix_{model}.json", record)
    print(
        model,
        "prompt tokens",
        len(ids),
        "starts_think",
        prefix["starts_think"],
        "duplicate",
        prefix["duplicate_start"],
        "empty",
        prefix["empty_think"],
    )


class Engine:
    """Single GPU. Keep the worker local so synchronization never pickles CUDA tensors."""

    def __init__(self, model, checkpoint=None):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["VLLM_USE_V1"] = "1"
        from vllm import LLM
        from transformers import AutoTokenizer

        seed_all()
        self.model = model
        self.path = checkpoint or model_dir(model, weights=True)
        self.tok = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.llm = LLM(
            model=str(self.path),
            dtype=CFG["dtype"],
            tensor_parallel_size=1,
            generation_config="vllm",
            seed=CFG["seed"],
            trust_remote_code=False,
            gpu_memory_utilization=CFG["gpu_memory_utilization"],
            enforce_eager=True,
            enable_prefix_caching=False,
            max_num_seqs=CFG["max_num_seqs"],
            max_model_len=CFG["max_input"] + CFG["max_output"],
        )

    def sync(self, actor):
        import torch

        @torch.inference_mode()
        def copy(model):
            loaded = model.load_weights(actor.named_parameters())
            missing = set(dict(model.named_parameters())) - loaded
            if missing:
                raise RuntimeError(f"Incomplete weight sync: {sorted(missing)[:5]}")
            # Probe a non-fused layer, shared embedding and a packed attention projection.
            actor_params = dict(actor.named_parameters())
            names = [
                "model.norm.weight",
                "model.embed_tokens.weight",
                "model.layers.0.self_attn.q_proj.weight",
            ]
            worker_params = dict(model.named_parameters())
            for name in names:
                expected = actor_params[name]
                actual = worker_params[name.replace("q_proj", "qkv_proj")][: expected.shape[0]]
                if not torch.equal(actual, expected):
                    raise RuntimeError(f"Weight sync check failed for {name}")
            return len(loaded)

        verified = self.llm.apply_model(copy)
        if len(verified) != 1 or not verified[0]:
            raise RuntimeError("Expected one synchronized vLLM worker")
        return verified[0]

    def sample(self, questions, step, greedy=False):
        import torch
        from vllm import SamplingParams

        n = 1 if greedy else CFG["samples"]
        prompts = [inputs(self.tok, q) for q in questions]
        # Explicit per-request seeds remain reproducible across checkpoint restarts.
        requests, params = [], []
        for i, ids in enumerate(prompts):
            for j in range(n):
                requests.append({"prompt_token_ids": ids})
                params.append(
                    SamplingParams(
                        n=1,
                        temperature=0.0 if greedy else CFG["temperature"],
                        top_p=CFG["top_p"],
                        top_k=CFG["top_k"],
                        max_tokens=CFG["max_output"],
                        stop_token_ids=[151645, 151643],
                        skip_special_tokens=False,
                        seed=CFG["seed"] + (step * CFG["questions"] + i) * n + j,
                    )
                )
        torch.cuda.reset_peak_memory_stats()
        free_before, total = torch.cuda.mem_get_info()
        t = perf_counter()
        outputs = self.llm.generate(requests, params, use_tqdm=False)
        torch.cuda.synchronize()
        duration = perf_counter() - t
        peak = torch.cuda.max_memory_allocated() / 2**30
        rows = []
        if len(outputs) != len(requests):
            raise RuntimeError("Lost vLLM responses")
        for index, request in enumerate(outputs):
            i, j = divmod(index, n)
            q = questions[i]
            out = request.outputs[0]
            ids = list(out.token_ids)
            if not ids or out.finish_reason not in ("stop", "length"):
                raise RuntimeError(f"Unexpected generation end {out.finish_reason}")
            keep = ids[:-1] if ids[-1] in (151645, 151643) else ids
            raw = self.tok.decode(keep, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            r = score(raw, q["truth"], q["ordered"], out.finish_reason == "length")
            rows.append(
                dict(
                    model=self.model,
                    id=q["id"],
                    sample=j,
                    step=step,
                    seed=params[index].seed,
                    length=len(ids),
                    finish=out.finish_reason,
                    prompt_length=len(prompts[i]),
                    token_ids=ids,
                    **r,
                )
            )
        perf = dict(
            generation_s=duration,
            generation_peak_GiB=peak,
            device_before_GiB=(total - free_before) / 2**30,
            device_after_GiB=(total - torch.cuda.mem_get_info()[0]) / 2**30,
            tokens_s=sum(x["length"] for x in rows) / duration,
            prefix=check_prefix(self.tok, questions[0], rows[0]["raw"]),
        )
        return rows, perf
