#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pi0.5 LIBERO eval with QuantVLA DuQuant W4A8 fake quantization (CUDA).

Mirrors QuantVLA's run_quantvla.sh layout on Pi0.5:
  - PaliGemma LLM: all q/k/v/o + gate/up/down projections -> W4A8
  - Action expert ("DiT" analogue): gate/up/down only, attention stays FP
  - Vision tower, norms, action/time projections stay FP

Then QuantVLA ATM/OHB calibration on the action expert (stats via NNCF hooks):
  - FP rollouts collect LIBERO calibration frames
  - FP pass and quantized pass record per-layer pre-softmax logit std per head
    and o_proj output RMS on the same frames/noise
  - alpha = clamp(std_fp / std_q), beta = clamp(rms_fp / rms_q) (QuantVLA rules)
  - alpha scales expert q_proj outputs per head (commutes with RoPE), beta o_proj outputs (forward hooks)

Run with a CUDA env that has physicalai-train[libero,nncf] installed::

    python pi05_quantvla_libero.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
from collections.abc import Callable

import torch
from filelock import FileLock
from nncf.common.tensor_statistics.collectors import MeanAggregator, TensorCollector, TensorReducerBase
from nncf.tensor import Tensor
from nncf.torch.function_hook import register_pre_function_hook, wrap_model
from nncf.torch.function_hook.statistics.aggregator import StatisticCollectorModule

sys.path.insert(0, "/home/dlyakhov/Projects/experimental_vla_q/QuantVLA")

from gr00t.quantization import DuQuantConfig, DuQuantLinear, select_targets, wrap_duquant  # noqa: E402

from physicalai.benchmark.gyms import LiberoBenchmark  # noqa: E402
from physicalai.gyms import create_libero_gyms  # noqa: E402
from physicalai.policies.pi05 import Pi05  # noqa: E402
from pi05_quant_scope import ALIGNED_RE  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"
TASK_SUITE = "libero_10"
NUM_EPISODES = 10
SEED = 42

# Same values as QuantVLA run_quantvla.sh.
QCFG = {
    "weight_bits": 4,
    "act_bits": 8,
    "block_size": 64,
    "block_out_size": 64,
    "enable_permute": False,
    "row_rot_mode": "restore",
    "act_percentile": 99.9,
    "calib_batches": 32,
    "lambda_smooth": 0.15,
}
INCLUDE = (
    r"^paligemma_with_expert\.("
    r"paligemma\.model\.language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
    r"|gemma_expert\.model\.layers\.\d+\.mlp\.(gate|up|down)_proj"
    r")$"
)
EXCLUDE = r"vision"

# ATM/OHB calibration, same clamps as QuantVLA tools/calibrate_atm_dit.py.
CALIB_FRAMES_PER_TASK = 3  # x10 libero_10 tasks = 30 frames (QuantVLA uses 32)
CALIB_STRIDE = 20  # env steps between kept frames
ALPHA_MIN, ALPHA_MAX, ALPHA_NEUTRAL = 0.7, 1.4, 0.02
BETA_LOG_CLAMP, BETA_NEUTRAL = 0.30, 0.03


def wrap_layers(model: torch.nn.Module, qcfg: DuQuantConfig) -> None:
    """Swap selected nn.Linear layers for QuantVLA DuQuantLinear in place."""
    names = [n for n, _ in select_targets(model, include_regex=INCLUDE, exclude_regex=EXCLUDE)]
    assert names, "no layers matched INCLUDE regex"
    device = next(model.parameters()).device
    with FileLock(f"{qcfg.pack_dir}.lock"):  # packs are built/saved/loaded here; serialize same-config runs
        wrap_duquant(model, names, qcfg)
    model.to(device)  # DuQuantLinear registers rotation/perm buffers on CPU
    for m in model.modules():
        if isinstance(m, DuQuantLinear):
            # Forward only reads _W_t_quantized; drop the FP clone and rotated copy (3x -> 1x weight memory).
            # The cache key only checks _weight's device/dtype, so it is not rebuilt.
            m._maybe_update_weight_cache()
            m._weight = m._weight.new_empty(0)
            m._W_t = m._W_t.new_empty(0)
    torch.cuda.empty_cache()
    swapped = sum(type(m).__name__ == "DuQuantLinear" for m in model.modules())
    assert swapped == len(names), f"swapped {swapped} of {len(names)}"
    print(f"[quant] {swapped} linear layers -> DuQuant W{qcfg.weight_bits}A{qcfg.act_bits}", flush=True)


class LogitStd(TensorReducerBase):
    """Per-head std of softmax input over unmasked keys: (B,H,Q,K) -> (H,). As QuantVLA _compute_logits_std."""

    def _reduce_out_of_place(self, x: list[Tensor]) -> list[Tensor]:
        t = x[0].data.float()
        valid = t >= -1e4  # additive mask is ~-2e38
        n = valid.sum((-1, -2)).clamp_min(1)
        mean = torch.where(valid, t, 0).sum((-1, -2)) / n
        var = torch.where(valid, t - mean[..., None, None], 0).pow(2).sum((-1, -2)) / n
        return [Tensor(var.clamp_min(1e-12).sqrt().mean(0))]


class RMS(TensorReducerBase):
    """Scalar RMS. As QuantVLA _compute_rms."""

    def _reduce_out_of_place(self, x: list[Tensor]) -> list[Tensor]:
        return [Tensor(x[0].data.float().pow(2).mean().add(1e-12).sqrt())]


def collect_stats(expert: torch.nn.Module, run: Callable[[], None]) -> dict[str, list[torch.Tensor]]:
    """Run `run()` with NNCF hooks on every expert layer, return per-layer logit std (H,) and o_proj RMS.

    NNCF op names drop the un-called ModuleList, so ops count up across layers:
    layer i -> ``self_attn/softmax/{i}`` and gated residual ``/mul/{2i}`` (port 0 = o_proj output).
    """
    wrap_model(expert)
    collectors: dict[str, list[TensorCollector]] = {"std": [], "rms": []}
    handles = []
    for i in range(len(expert.layers)):
        for key, op, reducer in (("std", f"self_attn/softmax/{i}", LogitStd()), ("rms", f"/mul/{2 * i}", RMS())):
            c = TensorCollector()
            c.register_statistic_branch(key, reducer, MeanAggregator())
            handles.append(register_pre_function_hook(expert, op, 0, StatisticCollectorModule(c)))
            collectors[key].append(c)
    try:
        run()
    finally:
        for h in handles:
            h.remove()
    return {k: [c.get_statistics()[k].data for c in cs] for k, cs in collectors.items()}


def atm_factors(fp: dict[str, list[torch.Tensor]], q: dict[str, list[torch.Tensor]]) -> list[dict]:
    """QuantVLA compute_alpha_json + compute_beta_values, per expert layer."""
    out = []
    for std_fp, std_q, rms_fp, rms_q in zip(fp["std"], q["std"], fp["rms"], q["rms"], strict=True):
        alpha = (std_fp / (std_q + 1e-6)).clamp(ALPHA_MIN, ALPHA_MAX)
        alpha = torch.where((alpha - 1).abs() < ALPHA_NEUTRAL, 1.0, alpha)
        log_beta = max(-BETA_LOG_CLAMP, min(BETA_LOG_CLAMP, math.log(float(rms_fp) / float(rms_q))))
        out.append({"all": alpha.tolist(), "beta": 1.0 if abs(log_beta) < BETA_NEUTRAL else math.exp(log_beta)})
    return out


@torch.no_grad()
def apply_atm(expert: torch.nn.Module, factors: list[dict]) -> None:
    """Scale q_proj outputs per head by alpha (RoPE is per-head linear) and o_proj outputs by beta.

    Output hooks instead of folding into weights, so it also works when q/o_proj are DuQuantLinear (aligned).
    """
    for layer, f in zip(expert.layers, factors, strict=True):
        attn = layer.self_attn
        alpha = torch.tensor(f["all"]).repeat_interleave(attn.head_dim)
        attn.q_proj.register_forward_hook(lambda _m, _a, y, s=alpha: y * s.to(y))
        if f["beta"] != 1.0:
            attn.o_proj.register_forward_hook(lambda _m, _a, y, b=f["beta"]: y * b)


def calib_frames(policy: Pi05) -> list:
    """Roll the FP policy on each LIBERO task, keep every CALIB_STRIDE-th observation."""
    frames = []
    gyms = create_libero_gyms(TASK_SUITE)
    for t, gym in enumerate(gyms, 1):
        print(f"[calib] collecting frames: task {t}/{len(gyms)}", flush=True)
        obs, _ = gym.reset(seed=SEED)
        policy.reset()
        for step in range(CALIB_FRAMES_PER_TASK * CALIB_STRIDE):
            if step % CALIB_STRIDE == 0:
                frames.append(obs)
            with torch.inference_mode():
                action = policy.select_action(obs.to(policy.device))
            obs, _, terminated, truncated, _ = gym.step(action.squeeze(0))
            if terminated or truncated:
                break
        gym.close()
    return frames


def predict_frames(policy: Pi05, frames: list) -> None:
    """One action chunk per frame, same noise each pass."""
    with torch.inference_mode():
        for obs in frames:
            torch.manual_seed(SEED)
            policy.predict_action_chunk(obs.to(policy.device))


def quantize(policy: Pi05, atm: bool = True, aligned: bool = False, **duquant: object) -> None:
    """DuQuant the model (``duquant`` overrides QCFG), then optionally ATM/OHB-calibrate the action expert.

    ``aligned``: quantize ``pi05_quant_scope.ALIGNED_RE`` layers (adds expert attention) instead of INCLUDE.
    Rotation pack and ATM factors are cached under a hash of the merged config.
    """
    global INCLUDE  # noqa: PLW0603  one quantize() per process
    if aligned:
        INCLUDE = ALIGNED_RE
    cfg = QCFG | duquant
    # atm in the key too: parallel atm on/off runs must not write the same pack files at once.
    key = json.dumps(cfg | {"atm": atm} | ({"aligned": True} if aligned else {}), sort_keys=True).encode()
    tag = f"w{cfg['weight_bits']}a{cfg['act_bits']}_{hashlib.md5(key).hexdigest()[:8]}"
    qcfg = DuQuantConfig(**cfg, pack_dir=f"duquant_packed_pi05_libero_{tag}")
    if not atm:
        wrap_layers(policy.model, qcfg)  # activation scales come from the first calib_batches eval forwards
        return
    expert = policy.model.paligemma_with_expert.gemma_expert.model
    frames = calib_frames(policy)
    print(f"[calib] FP stats pass on {len(frames)} frames", flush=True)
    fp = collect_stats(expert, lambda: predict_frames(policy, frames))
    # Also sets DuQuant activation scales from the first calibration frame.
    wrap_layers(policy.model, qcfg)
    print(f"[calib] quantized stats pass on {len(frames)} frames", flush=True)
    q = collect_stats(expert, lambda: predict_frames(policy, frames))
    del expert.forward  # drop NNCF wrapper: no FunctionHookMode overhead during eval
    factors = atm_factors(fp, q)
    atm_json = f"atm_alpha_beta_pi05_libero_{tag}.json"
    with FileLock(f"{atm_json}.lock"), open(atm_json, "w") as f:
        json.dump({f"layers.{i}.self_attn": v for i, v in enumerate(factors)}, f, indent=1)
    apply_atm(expert, factors)
    alphas = [a for f in factors for a in f["all"]]
    betas = [f["beta"] for f in factors]
    print(
        f"[calib] ATM/OHB applied: alpha {min(alphas):.3f}..{max(alphas):.3f}, "
        f"beta {min(betas):.3f}..{max(betas):.3f} -> {atm_json}",
        flush=True,
    )


def main() -> None:
    if not torch.cuda.is_available():
        msg = "CUDA is not available."
        raise RuntimeError(msg)
    torch.manual_seed(SEED)

    print(f"[load] {CHECKPOINT}", flush=True)
    policy = Pi05(pretrained_name_or_path=CHECKPOINT)
    policy.to("cuda")
    policy.eval()
    # After .to("cuda") so SVD packing runs on GPU and quant buffers land on CUDA.
    quantize(policy)

    benchmark = LiberoBenchmark(
        task_suite=TASK_SUITE,
        num_episodes=NUM_EPISODES,
        seed=SEED,
        video_dir="pi05_quantvla_videos",
    )
    print(f"[eval] {TASK_SUITE}, {NUM_EPISODES} episodes per task", flush=True)
    results = benchmark.evaluate(policy)

    print("\n" + results.summary())
    print(f"\nOverall success rate: {results.overall_success_rate:.1f}%")


if __name__ == "__main__":
    main()
