#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pi0.5 LIBERO eval with the Omega-QVLA W4A4 recipe (README §5, METHOD=hybrid).

  - Action expert ("DiT"): offline pack = A2-lite svd_hadamard rotation + RTN residual
    + per-denoising-step activation scale table (tools/build_pi05_a2lite_gptq_perstep.py
    with --use-rtn), loaded through GptqLinear.
  - PaliGemma LLM: runtime DuQuant svd_hadamard W4A4.
  - Vision tower, norms, embeddings, action/time projections stay FP.

Calibration data comes from the LeRobot LIBERO dataset (HuggingFaceVLA/libero, libero_10
portion) instead of an openpi obs dump. Run with an env that has physicalai-train[libero] installed::

    python pi05_omega_qvla_libero.py
"""

from __future__ import annotations

import io
import logging
import sys
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch
from filelock import FileLock
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from PIL import Image

from pi05_quant_scope import VLA_Q_ROOT

sys.path.insert(0, f"{VLA_Q_ROOT}/Omega-QVLA")

from gr00t.quantization import DuQuantConfig, GptqConfig, select_targets, wrap_duquant, wrap_gptq  # noqa: E402
from gr00t.quantization.dit_step_context import get_current_dit_step, set_dit_quant_step  # noqa: E402
from gr00t.quantization.duquant_preprocess import qmax  # noqa: E402
from gr00t.quantization.gptq_layers import gptq_quantize_weight  # noqa: E402
from tools.build_pi05_a2lite_gptq_perstep import build_a2lite_rotation  # noqa: E402

from physicalai.benchmark.gyms import LiberoBenchmark  # noqa: E402
from physicalai.data import Observation  # noqa: E402
from physicalai.policies.pi05 import Pi05  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"
TASK_SUITE = "libero_10"
NUM_EPISODES = 10
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu"

# Omega-QVLA README §5 values are the quantize() defaults.
EXPERT_RE = r".*paligemma_with_expert\.gemma_expert\.model\.layers\.[0-9]+\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj).*"
PALI_RE = r".*paligemma_with_expert\.paligemma\.model\.language_model\.layers\.[0-9]+\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj).*"
EXCLUDE = r"(?:^|\.)(vision_tower|vision_model|embeddings|embed_tokens|norm|layernorm|lm_head)(?:\.|$)"

CALIB_REPO = "HuggingFaceVLA/libero"
# Episodes 0..378 (task_index 0..9) are libero_10 and live in data files 0..~145. Files are read
# directly (~100 MB each, images embedded) because the repo's meta/episodes file_index is stale,
# which breaks LeRobotDataset(episodes=...). 10 files -> 10 frames (builder default: 10 samples).
CALIB_FILES = range(0, 140, 14)


def install_step_context(model: torch.nn.Module) -> int:
    """Run each denoise_step under set_dit_quant_step(t) so GptqLinear picks its per-step scale row."""
    n = model.snapflow_num_inference_steps(model._num_inference_steps)  # noqa: SLF001
    denoise = model.denoise_step

    def denoise_step(*args, timestep: torch.Tensor, **kwargs) -> torch.Tensor:
        # sample_actions: time = 1 - step / n
        with set_dit_quant_step(round((1.0 - float(timestep[0])) * n), total=n):
            return denoise(*args, timestep=timestep, **kwargs)

    model.denoise_step = denoise_step
    return n


def calib_frames() -> list[Observation]:
    """Middle frame of each CALIB_FILES data file, as batched Observations matching LiberoGym output."""
    task_of = {i: s for s, i in LeRobotDatasetMetadata(CALIB_REPO).tasks.task_index.items()}
    frames = []
    for i, k in enumerate(CALIB_FILES, 1):
        print(f"[calib] frame {i}/{len(CALIB_FILES)} (data file {k})", flush=True)
        path = hf_hub_download(CALIB_REPO, f"data/chunk-000/file-{k:03d}.parquet", repo_type="dataset")
        table = pq.read_table(path)
        row = table.slice(table.num_rows // 2, 1).to_pylist()[0]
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


def predict_frames(policy: Pi05, frames: list) -> None:
    """One action chunk per frame, same noise each pass."""
    with torch.inference_mode():
        for obs in frames:
            torch.manual_seed(SEED)
            policy.predict_action_chunk(obs.to(policy.device))


@torch.no_grad()
def build_expert_pack(
    policy: Pi05,
    frames: list,
    n_steps: int,
    names: list[str],
    path: str,
    w_bits: int,
    a_bits: int,
    block: int,
    act_pct: float,
) -> None:
    """Per-step FP activation capture -> A2-lite rotation -> RTN -> per-step act table (Omega builder, --use-rtn)."""
    mods = dict(policy.model.named_modules())
    acts: dict[str, dict[int, list[torch.Tensor]]] = {n: defaultdict(list) for n in names}

    def capture(name: str):
        def hook(_m, args):
            if (t := get_current_dit_step()) is not None:
                acts[name][t].append(args[0].detach().float().flatten(0, -2).cpu())

        return hook

    handles = [mods[n].register_forward_pre_hook(capture(n)) for n in names]
    try:
        predict_frames(policy, frames)
    finally:
        for h in handles:
            h.remove()

    pack = {}
    for i, name in enumerate(names, 1):
        if i % 20 == 0 or i == len(names):
            print(f"[expert] quantized {i}/{len(names)} layers", flush=True)
        w = mods[name].weight.float()
        rot, rot_out, r_in_blocks, perm, r_out_blocks = build_a2lite_rotation(w, block, block, w.device)
        w_r = w @ rot if rot_out is None else rot_out @ w @ rot
        x = [torch.cat(acts[name].pop(t)).to(w.device) @ rot for t in range(n_steps)]
        x_all = torch.cat(x)
        h = x_all.T @ x_all / len(x_all)
        w_q = gptq_quantize_weight(w_r, h, bits=w_bits, block_size=128, damp_percent=0.05, err_comp_gamma=0.0)
        table = torch.stack([torch.quantile(xt.abs(), act_pct / 100, dim=0).clamp_min(1e-6) for xt in x]) / qmax(a_bits)
        pack[name] = {
            "weight_res_q": w_q.half().cpu(),
            "act_scale_table": table.cpu(),
            "duquant_rotation_blocks": r_in_blocks.half().cpu(),
            "duquant_rotation_perm": perm.cpu(),
        }
        if r_out_blocks is not None:
            pack[name]["duquant_rotation_out_blocks"] = r_out_blocks.half().cpu()
    torch.save(pack, path)
    logging.info("Expert pack (%d layers, %d frames) written to %s", len(pack), len(frames), path)


def quantize(policy: Pi05, w_bits: int = 4, a_bits: int = 4, block: int = 64, act_pct: float = 99.9) -> None:
    """Expert: GPTQ-pack per-step. PaliGemma: runtime DuQuant svd_hadamard. Packs are keyed by the params."""
    tag = f"w{w_bits}a{a_bits}_b{block}_p{act_pct:g}"
    expert_pack = f"omega_qvla_pi05_libero_expert_{tag}.pt"
    model = policy.model
    expert = [n for n, _ in select_targets(model, include_regex=EXPERT_RE, exclude_regex=EXCLUDE)]
    pali = [n for n, _ in select_targets(model, include_regex=PALI_RE, exclude_regex=EXCLUDE)]
    assert expert and pali, "no layers matched EXPERT_RE / PALI_RE"

    print(f"[quant] {len(expert)} expert + {len(pali)} PaliGemma layers", flush=True)
    n_steps = install_step_context(model)
    print("[quant] loading calibration frames", flush=True)
    frames = calib_frames()
    print("[quant] building expert pack", flush=True)
    gcfg = GptqConfig(enabled=True, path=expert_pack, weight_bits=w_bits, act_bits=a_bits, missing="error")
    with FileLock(f"{expert_pack}.lock"):  # same-params runs: write + read of the pack must not interleave
        build_expert_pack(policy, frames, n_steps, expert, expert_pack, w_bits, a_bits, block, act_pct)
        wrap_gptq(model, expert, gcfg)
    dcfg = DuQuantConfig(
        weight_bits=w_bits,
        act_bits=a_bits,
        block_size=block,
        block_out_size=block,
        enable_permute=True,
        row_rot_mode="restore",
        act_percentile=act_pct,
        calib_batches=len(frames),  # one prefix pass per frame fills the calibrator
        lambda_smooth=0.15,
        perm_score="weight",
        rot_mode="svd_hadamard",
        act_scale_mode="percentile",
        pack_dir=f"omega_qvla_pi05_libero_paligemma_{tag}",  # rotation cache
    )
    print("[quant] wrapping PaliGemma with DuQuant", flush=True)
    with FileLock(f"{dcfg.pack_dir}.lock"):
        wrap_duquant(model, pali, dcfg)
    policy.to(policy.device)  # DuQuant / GPTQ buffers are built on CPU
    print("[quant] calibrating PaliGemma activation scales", flush=True)
    predict_frames(policy, frames)  # freeze PaliGemma activation scales before eval
    print("[quant] done", flush=True)


def main() -> None:
    torch.manual_seed(SEED)
    print(f"[main] loading {CHECKPOINT} on {DEVICE}", flush=True)
    policy = Pi05(pretrained_name_or_path=CHECKPOINT)
    policy.to(DEVICE)
    policy.eval()
    quantize(policy)

    benchmark = LiberoBenchmark(
        task_suite=TASK_SUITE,
        num_episodes=NUM_EPISODES,
        seed=SEED,
        video_dir="pi05_omega_qvla_videos",
    )
    print(f"[main] evaluating {TASK_SUITE}, {NUM_EPISODES} episodes/task", flush=True)
    results = benchmark.evaluate(policy)

    print("\n" + results.summary())
    print(f"\nOverall success rate: {results.overall_success_rate:.1f}%")


if __name__ == "__main__":
    main()
