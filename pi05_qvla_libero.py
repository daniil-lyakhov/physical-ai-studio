#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pi0.5 LIBERO eval with QVLA channel-wise weight-only quantization (CUDA).

Ports QVLA's OpenVLA-OFT route (QVLA/openvla-oft/qvla) to Pi0.5:
  1. Action-sensitivity calibration (calibrate_actions.py): per LeRobot LIBERO frame, backprop a Rademacher
     projection of the native action chunk; per Linear output channel c and bit b in {0, 4, 8}:
     score_b[c] = ||dA/dy_c||^2 * mean((y_b - y)_c^2)  (variance-times-Jacobian proxy).
  2. Global greedy {0,4,8,16} bit allocation to TARGET_AVG_BITS, <=1% pruned channels per layer
     (assign_gates_from_sensitivity.py).
  3. Per-output-channel symmetric RTN weight fake quant (quantization.apply_gates). Activations stay BF16/FP32.

Scope: self_attn/mlp Linears of the SigLIP vision tower, PaliGemma LLM and action expert.
Projector, embeddings, norms and action/time projections stay FP.

Run with the CUDA env that has physicalai-train[libero] installed::

    env/bin/python pi05_qvla_libero.py
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import sys
import types
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from filelock import FileLock
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0, "/home/dlyakhov/Projects/experimental_vla_q/QVLA/openvla-oft")

import qvla.quantization  # noqa: E402
from qvla.action_scores import variance_jacobian_score  # noqa: E402
from qvla.assign_gates_from_sensitivity import greedy_allocate  # noqa: E402
from qvla.quantization import SUPPORTED_BITS, apply_gates, quantize_rows  # noqa: E402

from physicalai.benchmark.gyms import LiberoBenchmark  # noqa: E402
from physicalai.data import Observation  # noqa: E402
from physicalai.policies.pi05 import Pi05  # noqa: E402
from pi05_quant_scope import ALIGNED_RE  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"
TASK_SUITE = "libero_10"
NUM_EPISODES = 10
SEED = 42

TARGET_RE = re.compile(
    r"^paligemma_with_expert\.(paligemma\.model\.(vision_tower|language_model)|gemma_expert\.model)\."
    r".*layers\.\d+\.(self_attn|mlp)\.\w+$"
)
QBITS = [b for b in SUPPORTED_BITS if b != 16]


def target_modules(model: torch.nn.Module) -> dict[str, torch.nn.Linear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and TARGET_RE.match(n)}


# QVLA hardcodes OpenVLA prefixes here; apply_gates looks it up at call time.
qvla.quantization.target_modules = target_modules

CALIB_REPO = "HuggingFaceVLA/libero"
# Episodes of task_index 0..9 (libero_10) live in data files 0..~145; read directly (see pi05_omega_qvla_libero.py).
CALIB_FILES = range(0, 140, 5)
FRAMES_PER_FILE = 8  # 28 files x 8 = 224 frames (QVLA uses 512)


def calib_frames() -> list[Observation]:
    """FRAMES_PER_FILE evenly spaced frames per CALIB_FILES data file, as batched Observations like LiberoGym's."""
    task_of = {i: s for s, i in LeRobotDatasetMetadata(CALIB_REPO).tasks.task_index.items()}
    frames = []
    for i, k in enumerate(CALIB_FILES, 1):
        print(f"[calib] data file {i}/{len(CALIB_FILES)}", flush=True)
        path = hf_hub_download(CALIB_REPO, f"data/chunk-000/file-{k:03d}.parquet", repo_type="dataset")
        table = pq.read_table(path)
        for row in table.take(np.linspace(0, table.num_rows - 1, FRAMES_PER_FILE).astype(int)).to_pylist():
            images = {
                cam: torch.from_numpy(np.array(Image.open(io.BytesIO(row[f"observation.images.{cam}"]["bytes"]))))
                .permute(2, 0, 1)[None]
                .float()
                / 255.0
                for cam in ("image", "image2")
            }
            state = torch.tensor(row["observation.state"])[None]
            frames.append(Observation(images=images, state=state, task=[task_of[row["task_index"]]]))
    return frames


def calibrate(policy: Pi05, frames: list[Observation]) -> dict[str, dict[int, torch.Tensor]]:
    """QVLA action-sensitivity proxies {name: {bit: (out_features,)}} for every TARGET_RE Linear reached by dA."""
    model = policy.model
    modules = target_modules(model)
    assert modules, "no layers matched TARGET_RE"
    scores = {n: {b: torch.zeros(m.out_features, device=policy.device, dtype=torch.float64) for b in QBITS} for n, m in modules.items()}
    active: set[str] = set()
    stats: dict[str, dict] = {}  # per frame; a module called several times (cameras, denoise steps) is summed first

    def forward_hook(name: str):
        def hook(mod: torch.nn.Linear, inputs: tuple, out: torch.Tensor) -> None:
            if not out.requires_grad:
                return
            x, y = inputs[0].detach(), out.detach()

            @torch.no_grad()
            def backward(grad: torch.Tensor) -> None:
                s = stats.setdefault(name, {"gain": 0, "noise": dict.fromkeys(QBITS, 0), "n": 0})
                s["gain"] += grad.float().square().flatten(0, -2).sum(0).double()
                s["n"] += y.numel() // y.shape[-1]
                for b in QBITS:
                    delta = F.linear(x, quantize_rows(mod.weight, b), mod.bias).float() - y.float()
                    s["noise"][b] += delta.square().flatten(0, -2).sum(0).double()

            out.register_hook(backward)

        return hook

    handles = [m.register_forward_hook(forward_hook(n)) for n, m in modules.items()]
    # Params are frozen, so start the graph at the vision embeddings (patch conv is out of scope anyway).
    embeddings = model.paligemma_with_expert.paligemma.model.vision_tower.embeddings
    handles.append(embeddings.register_forward_hook(lambda _m, _a, out: out.requires_grad_()))
    # Both inference entry points are @torch.no_grad; call the undecorated functions.
    model.sample_actions = types.MethodType(type(model).sample_actions.__wrapped__, model)
    predict = Pi05.predict_action_chunk.__wrapped__
    try:
        for i, obs in enumerate(frames):
            stats.clear()
            torch.manual_seed(SEED + i)
            with torch.enable_grad():
                actions = predict(policy, obs)
                gen = torch.Generator(device=actions.device).manual_seed(SEED + i)
                r = torch.randint(0, 2, actions.shape, device=actions.device, generator=gen) * 2 - 1
                (actions.float() * r / math.sqrt(actions.numel())).sum().backward()
            for name, s in stats.items():
                for b in QBITS:
                    scores[name][b] += variance_jacobian_score(s["gain"], s["noise"][b], s["n"])
            active |= stats.keys()
            print(f"[calib] frame {i + 1}/{len(frames)}: {len(stats)}/{len(modules)} layers scored", flush=True)
    finally:
        del model.sample_actions
        for h in handles:
            h.remove()
    return {
        n: {16: torch.zeros(modules[n].out_features, dtype=torch.float64)} | {b: (v / len(frames)).cpu() for b, v in scores[n].items()}
        for n in active
    }


def quantize(policy: Pi05, target_avg_bits: float = 4.0, max_prune_ratio: float = 0.01, aligned: bool = False) -> None:
    """QVLA calibrate + greedy bit allocation (cached per params, delete to recalibrate) + apply gates in place.

    ``aligned``: quantize ``pi05_quant_scope.ALIGNED_RE`` layers instead of TARGET_RE (drops the vision tower).
    """
    global TARGET_RE  # noqa: PLW0603  one quantize() per process
    if aligned:
        TARGET_RE = re.compile(ALIGNED_RE)
    policy.requires_grad_(False)
    gates = Path(f"qvla_gates_pi05_libero_w{target_avg_bits:g}_p{max_prune_ratio:g}{'_aligned' * aligned}.json")
    with FileLock(f"{gates}.lock"):  # concurrent same-params runs: one calibrates, the rest reuse
        if not gates.exists():
            proxies = calibrate(policy, calib_frames())
            print(f"[alloc] {len(proxies)} layers -> {target_avg_bits:g} avg bits", flush=True)
            assignment, stats = greedy_allocate(proxies, list(SUPPORTED_BITS), target_avg_bits, max_prune_ratio)
            gates.write_text(json.dumps({"assign": assignment, "stats": stats}))
    count = apply_gates(policy.model, gates)
    print(f"[quant] {count} layers, {json.loads(gates.read_text())['stats']}", flush=True)


def main() -> None:
    if not torch.cuda.is_available():
        msg = "CUDA is not available."
        raise RuntimeError(msg)
    torch.manual_seed(SEED)

    print(f"[load] {CHECKPOINT}", flush=True)
    policy = Pi05(pretrained_name_or_path=CHECKPOINT)
    policy.to("cuda")
    policy.eval()
    quantize(policy)

    benchmark = LiberoBenchmark(
        task_suite=TASK_SUITE,
        num_episodes=NUM_EPISODES,
        seed=SEED,
        video_dir="pi05_qvla_videos",
    )
    print(f"[eval] {TASK_SUITE}, {NUM_EPISODES} episodes per task", flush=True)
    results = benchmark.evaluate(policy)

    print("\n" + results.summary())
    print(f"\nOverall success rate: {results.overall_success_rate:.1f}%")


if __name__ == "__main__":
    main()
