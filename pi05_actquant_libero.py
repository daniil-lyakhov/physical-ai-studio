#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Apply ActQuant (HSIC bit allocation + Fisher imatrix, GGML quants) to a physicalai Pi0.5, then run LIBERO.

Same recipe as the released ActQuant-Pi05-LIBERO-3bpw, run on any Pi0.5 checkpoint (--checkpoint):
  1. Calibration: one flow-matching fwd/bwd per LIBERO frame (with its GT action chunk).
     - Fisher imatrix: per-element mean grad^2 of the 126 PaliGemma LLM linears.
     - HSIC `sens` of each linear: mean-pooled in/out activations vs prefix input X and GT actions Y.
  2. Greedy L2 bit allocation (Q2_K..Q4_K at 2.94 bpw); unchanged tensors get llama-quantize's Q2_K rules.
  3. GGML quantize -> dequantize: LLM with per-row Fisher imatrix, SigLIP Q3_K, token embedding Q8_0.
     Action expert, projector and norms stay FP.
Weight-only simulation: matmuls run in torch on the dequantized weights.

Needs ActQuant's ggml built as a shared lib (CPU-only is enough)::

    cd ActQuant && cmake -B build_ggml -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DLLAMA_BUILD_TOOLS=OFF \\
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF \\
        && cmake --build build_ggml --target ggml-base -j

    VLA_Q_ROOT=/path/to/experimental_vla_q python pi05_actquant_libero.py --checkpoint <hf id or dir> --calib-repo <dataset>

Calibration reads the dataset's parquet files directly, so it needs image (not video) features.
"""

from __future__ import annotations

import argparse
import ctypes
import io
import logging
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from PIL import Image

from pi05_quant_scope import VLA_Q_ROOT

ACTQUANT = f"{VLA_Q_ROOT}/ActQuant"  # ActQuant checkout with build_ggml/ built
sys.path[:0] = [f"{ACTQUANT}/gguf-py", f"{ACTQUANT}/tools/hsic"]

from allocate_pi05 import QUANT_BY_NAME, QUANT_TYPES_ALL, deduplicate_quant_menu, greedy_l2_allocate  # noqa: E402
from gguf import GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

from physicalai.benchmark.gyms import LiberoBenchmark  # noqa: E402
from physicalai.data import Observation  # noqa: E402
from physicalai.policies.pi05 import Pi05  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

BASE, MAX = "Q2_K", "Q4_K"  # release recipe; its target bpw 2.9402 = Q2_K heuristic block bpw

PALI = "paligemma_with_expert.paligemma.model"
OPS = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
HEURISTIC = {"attn_v": "Q4_K", "attn_output": "Q3_K", "ffn_down": "Q3_K"}  # llama-quantize Q2_K rules, n_gqa=8
VISION_RE = re.compile(r"vision_tower\..*encoder\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|mlp\.fc[12])\.weight$")

ggml = ctypes.CDLL(f"{ACTQUANT}/build_ggml/bin/libggml-base.so")
ggml.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
ggml.ggml_quantize_chunk.restype = ctypes.c_size_t
ggml.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
ggml.ggml_row_size.restype = ctypes.c_size_t


def fake_quant(w: torch.Tensor, qtype: str, imatrix: torch.Tensor | None = None) -> torch.Tensor:
    """GGML quantize + dequantize. Rows are zero-padded to a multiple of 256 (K-quant block), then cropped."""
    t = GGMLQuantizationType[qtype]
    rows, cols = w.shape
    pad = -cols % 256
    x = np.ascontiguousarray(F.pad(w.detach().float().cpu(), (0, pad)).numpy())
    out = np.empty((rows, ggml.ggml_row_size(t, cols + pad)), np.uint8)
    if imatrix is None:
        ggml.ggml_quantize_chunk(t, x.ctypes.data, out.ctypes.data, 0, rows, cols + pad, None)
    else:  # ActQuant per-weight imatrix: each row is quantized with its own importance slice
        im = np.ascontiguousarray(F.pad(imatrix.float().cpu(), (0, pad)).numpy())
        for r in range(rows):
            ggml.ggml_quantize_chunk(t, x[r].ctypes.data, out[r].ctypes.data, 0, 1, cols + pad, im[r].ctypes.data)
    return torch.from_numpy(dequantize(out, t)[:, :cols])


def calib_frames(args: argparse.Namespace, chunk: int):
    """Random frames whose full GT action chunk stays inside one episode, from data files spread over the dataset."""
    meta = LeRobotDatasetMetadata(args.calib_repo)
    task_of = {i: s for s, i in meta.tasks.task_index.items()}
    files = sorted(f for f in HfApi().list_repo_files(args.calib_repo, repo_type="dataset") if f.startswith("data/"))
    rng = np.random.default_rng(args.seed)
    for f in files[:: max(1, len(files) // args.calib_files)][: args.calib_files]:
        t = pq.read_table(hf_hub_download(args.calib_repo, f, repo_type="dataset")).to_pydict()
        ep = np.array(t["episode_index"])
        ok = np.flatnonzero(ep[: len(ep) - chunk + 1] == ep[chunk - 1 :])
        for i in rng.choice(ok, min(args.frames_per_file, len(ok)), replace=False):
            images = {
                key.removeprefix("observation.images."): torch.from_numpy(
                    np.array(Image.open(io.BytesIO(t[key][i]["bytes"])))
                ).permute(2, 0, 1)[None].float()
                / 255.0
                for key in meta.camera_keys
            }
            yield Observation(
                images=images,
                state=torch.tensor(t["observation.state"][i])[None],
                task=[task_of[t["task_index"][i]]],
                action=torch.tensor(t["action"][i : i + chunk])[None],
            )


def calibrate(policy: Pi05, lin: dict[str, torch.nn.Module], args: argparse.Namespace) -> tuple[dict, dict]:
    """Fisher imatrix and HSIC sens for every LLM linear, from one flow-matching fwd/bwd per frame."""
    model = policy.model
    for p in model.parameters():
        p.requires_grad_(False)
    params = [m.weight.requires_grad_(True) for m in lin.values()]
    fisher = [torch.zeros_like(p, dtype=torch.float32) for p in params]

    acts = defaultdict(list)  # mean-pooled over prefix tokens, like ActQuant compute_hsic_pi05.py

    def pool(x: torch.Tensor) -> torch.Tensor:
        return x.detach().float().mean(1).cpu()

    layer0 = model.get_submodule(f"{PALI}.language_model.layers.0.input_layernorm")
    hooks = [layer0.register_forward_pre_hook(lambda _m, a: acts["X"].append(pool(a[0])))]
    for name, m in lin.items():
        hook = lambda _m, a, o, name=name: acts[name].append((pool(a[0]), pool(o)))  # noqa: E731
        hooks.append(m.register_forward_hook(hook))
    n = 0
    try:
        for obs in calib_frames(args, policy.config.chunk_size):
            acts["Y"].append(obs.action.flatten(1).float())
            loss, _ = model.compute_loss(policy._preprocessor(obs.to(policy.device).to_dict()))  # noqa: SLF001
            # last layer's o_proj/MLP don't feed the action expert -> no grad (ActQuant: floor-only imatrix)
            for f, g in zip(fisher, torch.autograd.grad(loss, params, allow_unused=True), strict=True):
                if g is not None:
                    f += g.float().square()
            n += 1
            if n % 64 == 0:
                print(f"[calib] {n} frames, loss={loss.item():.4f}", flush=True)
    finally:
        for h in hooks:
            h.remove()
        for p in params:
            p.requires_grad_(False)

    imatrix = {}
    for name, f in zip(lin, fisher, strict=True):
        f /= n
        floor = f[f > 0].mean() * 1e-6 if f.any() else 1e-20  # ActQuant floor: avoids degenerate IQ blocks
        imatrix[name] = f.clamp_min(floor).cpu()
    del fisher

    # HSIC (rbf/median kernel on hidden states, linear kernel on standardized Y), ActQuant hsic_utils
    def centered(z: torch.Tensor, rbf: bool = True) -> torch.Tensor:
        z = z.to(policy.device)
        k = z @ z.T
        if rbf:
            d = (k.diag()[:, None] + k.diag()[None] - 2 * k).clamp_min(0)
            s = d[torch.triu_indices(n, n, 1, device=d.device).unbind()].median().clamp_min(1e-2)
            k = torch.exp(-d / (2 * s * s))
        return k - k.mean(0)

    def hsic(a: torch.Tensor, b: torch.Tensor) -> float:
        return (a * b.T).sum().item() / (n - 1) ** 2

    y = torch.cat(acts.pop("Y"))
    hy = centered((y - y.mean(0)) / (y.std(0, correction=0) + 1e-8), rbf=False)
    hx = centered(torch.cat(acts.pop("X")))
    sens = {}
    for name, pairs in acts.items():
        h_in, h_out = (centered(torch.cat(z)) for z in zip(*pairs, strict=True))
        sens[name] = (-hsic(hx, h_out) + hsic(h_out, hy)) - (-hsic(hx, h_in) + hsic(h_in, hy))
    return imatrix, sens


@torch.no_grad()
def quantize(policy: Pi05, args: argparse.Namespace) -> None:
    layers = policy.model.get_submodule(f"{PALI}.language_model.layers")
    lin = {f"blk.{i}.{gg}.weight": layer.get_submodule(op) for i, layer in enumerate(layers) for op, gg in OPS.items()}
    with torch.enable_grad():
        imatrix, sens = calibrate(policy, lin, args)

    lo, hi = QUANT_BY_NAME[BASE].bpw, QUANT_BY_NAME[MAX].bpw
    menu = deduplicate_quant_menu([q for q in QUANT_TYPES_ALL if lo <= q.bpw <= hi], keep=[BASE, MAX])
    alloc, bpw, _ = greedy_l2_allocate(sens, menu, args.target_bpw, BASE)
    types = {n: t if t != BASE else HEURISTIC.get(n.split(".")[2], BASE) for n, t in alloc.items()}
    print(f"[alloc] {bpw:.4f} bpw, {sorted(Counter(types.values()).items())}", flush=True)

    named = dict(policy.model.named_parameters())
    jobs = [(f"{n} {types[n]}", m.weight, types[n], imatrix[n]) for n, m in lin.items()]
    jobs += [(f"{n} Q3_K", p, "Q3_K", None) for n, p in named.items() if VISION_RE.search(n)]
    jobs += [("embed_tokens Q8_0", named[f"{PALI}.language_model.embed_tokens.weight"], "Q8_0", None)]
    for k, (label, p, qtype, im) in enumerate(jobs, 1):
        q, ref = fake_quant(p, qtype, im), p.float().cpu()
        rel = ((q - ref).norm() / ref.norm()).item()
        assert rel < 0.6, f"{label}: rel err {rel:.2f}"
        p.copy_(q)
        if k % 25 == 0 or k == len(jobs):
            print(f"[quant] {k}/{len(jobs)} {label} rel_err={rel:.3f}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="lerobot/pi05_libero_finetuned_v044", help="HF id or local dir")
    ap.add_argument("--calib-repo", default="HuggingFaceVLA/libero", help="LeRobot dataset the policy was trained on")
    # ponytail: the paper calibrates on 60 full episodes; defaults give 16 files x 64 random frames.
    ap.add_argument("--calib-files", type=int, default=16, help="data files sampled, spread over the dataset")
    ap.add_argument("--frames-per-file", type=int, default=64)
    ap.add_argument("--target-bpw", type=float, default=2.9402, help="avg bpw over the 126 LLM linears")
    ap.add_argument("--task-suite", default="libero_10")
    ap.add_argument("--num-episodes", type=int, default=10, help="per task")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--video-dir", default="pi05_actquant_videos")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    print(f"[main] loading {args.checkpoint}", flush=True)
    policy = Pi05(pretrained_name_or_path=args.checkpoint)
    policy.to(args.device)
    policy.eval()
    quantize(policy, args)

    benchmark = LiberoBenchmark(
        task_suite=args.task_suite,
        num_episodes=args.num_episodes,
        seed=args.seed,
        video_dir=args.video_dir,
    )
    print(f"[main] evaluating {args.task_suite}, {args.num_episodes} episodes/task on {args.device}", flush=True)
    results = benchmark.evaluate(policy)

    print("\n" + results.summary())
    print(f"\nOverall success rate: {results.overall_success_rate:.1f}%")


if __name__ == "__main__":
    main()
