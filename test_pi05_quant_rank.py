# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Check that every ``[[run]]`` of a pi05_quant_rank.py sweep really quantizes Pi0.5, through the sweep's own code path.

Per run, in a fresh process like a sweep worker (QuantVLA's and Omega-QVLA's ``gr00t`` packages clash in one process):
load FP, probe an action chunk, ``apply_method`` with the run's TOML keys, then check that

- the method's compressed layers are in the model: counts, compressed storage (NNCF), weights on a b-bit grid,
  activation scales frozen;
- every quantized module runs in ``predict_action_chunk``, and the output leaves FP but stays sane;
- a second probe is bit-identical: nothing keeps calibrating on eval data.

    env/bin/python -m pytest test_pi05_quant_rank.py                        # all runs of pi05_quant_rank.toml, GPU
    env/bin/python test_pi05_quant_rank.py pi05_quant_rank.toml qvla_w4     # one run
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

TOML = os.environ.get("PI05_QUANT_RANK_TOML", "pi05_quant_rank.toml")
RUNS = [r["name"] for r in tomllib.loads(Path(TOML).read_text())["run"] if "method" in r]
LAYERS = 18  # PaliGemma LLM and action expert depth; 7 projections per layer


def row_levels(w, group: int | None = None):
    """Distinct values per row (per ``group`` columns); <= 2**b for a symmetric b-bit grid."""
    w = w.detach().reshape(-1, group or w.shape[-1]).sort(dim=1).values
    return (w[:, 1:] != w[:, :-1]).sum(1) + 1


def check_nncf_wc(policy, run: dict, regex: str | None = None, n_layers: int = 2 * 7 * LAYERS) -> dict:
    """Weights stored as uint8 (INT8 or packed INT4) with an NNCF decompressor on each; scope ``regex`` (aligned)."""
    import torch
    from nncf.torch.function_hook import get_hook_storage

    from pi05_quant_scope import ALIGNED_RE

    model = policy.model
    decomp = {
        n.removeprefix("post_hooks.").rsplit("__", 1)[0].replace(":", "."): m
        for n, m in get_hook_storage(model).named_modules()
        if "Decompressor" in type(m).__name__
    }
    int8 = run.get("mode", "int8_asym").startswith("int8")
    kinds = ("INT8",) if int8 else ("INT4",) if "ratio" not in run else ("INT4", "INT8")
    scope = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and re.match(regex or ALIGNED_RE, n)]
    assert len(scope) == n_layers, len(scope)
    for n in scope:
        assert model.get_parameter(f"{n}.weight").dtype == torch.uint8, n
        assert type(decomp[f"{n}.weight"]).__name__.startswith(kinds), (n, type(decomp[f"{n}.weight"]))
    assert all(p.is_floating_point() for n, p in model.named_parameters() if "patch_embedding" in n)
    print(f"[nncf] {len(decomp)} compressed weights, {len(scope)} LLM/expert projections in {kinds}")
    return decomp


def check_nncf_ptq(policy, run: dict) -> dict:
    """INT8 fake-quant: per-output-channel weight quantizers on exactly the scope's weights, per-tensor activation
    quantizers (one per expert call: 10 denoising steps), SmoothQuant on the PaliGemma layers only."""
    import torch
    from nncf.torch.function_hook import get_hook_storage

    from pi05_nncf_ptq_libero import SCOPES
    from pi05_quant_rank import probe_actions

    model = policy.model
    mods = {
        n: m
        for n, m in get_hook_storage(model).named_modules()
        if n.count(".") == 2 and "Decompressor" not in type(m).__name__  # nncf_hybrid: the expert's WC
    }
    w_q = {n: m for n, m in mods.items() if n.startswith("pre_hooks.") and n.endswith("__1.0")}  # linear port 1
    a_q = {n: m for n, m in mods.items() if "Quantizer" in type(m).__name__ and n not in w_q}
    sq = {n: m for n, m in mods.items() if type(m).__name__ == "SQMultiply"}
    assert len(w_q) + len(a_q) + len(sq) == len(mods), sorted(set(mods) - set(w_q) - set(a_q) - set(sq))[:3]

    # Which weight each quantizer sees (op names carry no layer index).
    ptr = {p.data_ptr(): n.removesuffix(".weight") for n, p in model.named_parameters()}
    seen = {}
    hooks = [m.register_forward_hook(lambda _m, i, _o, n=n: seen.update({n: ptr.get(i[0].data_ptr())})) for n, m in w_q.items()]
    probe_actions(policy)
    for h in hooks:
        h.remove()
    scope = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and re.match(SCOPES[run["scope"]], n)}
    expert = run["scope"] == "aligned"
    assert len(scope) == (2 if expert else 1) * 7 * LAYERS, len(scope)
    assert set(seen.values()) == scope, (sorted(set(seen.values()) - scope)[:3], sorted(scope - set(seen.values()))[:3])
    for n, m in w_q.items():
        out = model.get_parameter(f"{seen[n]}.weight").shape[0]
        assert m.num_bits == 8 and m.per_channel and tuple(m.scale.shape) == (out, 1), (n, m)
    for n, m in a_q.items():
        assert m.num_bits == 8 and not m.per_channel, (n, m)

    # SmoothQuant pairs q/k/v and gate/up (shared input): 4 per PaliGemma layer; the expert's weights are shared
    # across steps, which SmoothQuant skips. Hence 7 A quantizers per PaliGemma layer, 4 per expert layer and step.
    n_steps = model.snapflow_num_inference_steps(model._num_inference_steps)  # noqa: SLF001
    assert len(sq) == 4 * LAYERS, len(sq)
    assert len(a_q) == 7 * LAYERS + expert * 4 * LAYERS * n_steps, len(a_q)
    assert len(w_q) == 7 * LAYERS + expert * 7 * LAYERS * n_steps, len(w_q)
    print(f"[nncf_ptq] {len(scope)} weights INT8 per channel ({len(w_q)} calls), {len(a_q)} A quantizers per tensor, {len(sq)} SmoothQuant")
    return mods


def check_nncf_hybrid(policy, run: dict) -> dict:
    """check_nncf_ptq on the VLM (no quantizer on the expert) + check_nncf_wc on the expert, and nothing else compressed."""
    from pi05_quant_scope import EXPERT_RE

    decomp = check_nncf_wc(policy, run, EXPERT_RE, 7 * LAYERS)
    assert len(decomp) == 7 * LAYERS, sorted(n for n in decomp if not re.match(EXPERT_RE, n.removesuffix(".weight")))[:3]
    return check_nncf_ptq(policy, {**run, "scope": "vlm"}) | decomp


def check_qvla(policy, run: dict) -> dict:
    """Each row zero or on a 4/8-bit per-row grid (else FP); parameter-weighted average bits within budget."""
    import pi05_qvla_libero as m

    bits, n_params, n_quant = 0, 0, 0
    for lin in m.target_modules(policy.model).values():
        w = lin.weight
        lv = row_levels(w)
        b = (lv > 1) * 4 + (lv > 16) * 4 + (lv > 256) * 8  # 1 level (all zero) = pruned
        if (b < 16).any():  # layers the gradient never reached (e.g. last LLM layer's tail) stay all-FP
            n_quant += 1
            bits += int((b * w.shape[1]).sum())
            n_params += w.numel()
    avg, target = bits / max(n_params, 1), run.get("target_avg_bits", 4.0)
    print(f"[qvla] {n_quant} layers on low-bit grids, {avg:.2f} average bits (target {target})")
    assert n_quant > 0
    assert avg <= target + 0.25, avg
    return {}  # in-place weights: nothing extra to see run


def check_quantvla(policy, run: dict) -> dict:
    """DuQuantLinear in the QuantVLA scope, rotated W on a b-bit grid, A scales frozen, ATM hooks on the expert."""
    import pi05_quantvla_libero as m

    mods = {n: q for n, q in policy.model.named_modules() if type(q).__name__ == "DuQuantLinear"}
    assert len(mods) == 7 * LAYERS + (7 if run.get("aligned") else 3) * LAYERS, len(mods)
    w_bits = run.get("weight_bits", m.QCFG["weight_bits"])
    for n, q in mods.items():
        assert q._weight_quantized_cached and int(row_levels(q._W_t_quantized).max()) <= 2**w_bits, n  # noqa: SLF001
        assert q._act_scale_initialized == (q.cfg.act_bits > 0), n  # noqa: SLF001
    if run.get("atm", True):
        expert = policy.model.paligemma_with_expert.gemma_expert.model
        assert all(layer.self_attn.q_proj._forward_hooks for layer in expert.layers)  # noqa: SLF001
    scale = q._act_scale  # noqa: SLF001
    print(f"[quantvla] {len(mods)} DuQuantLinear W{w_bits}A{q.cfg.act_bits}, A scale {None if scale is None else tuple(scale.shape)}")
    return mods


def check_omega_qvla(policy, run: dict) -> dict:
    """Expert: GptqLinear, W on a b-bit grid per 128-column block, one A scale row per denoising step.

    PaliGemma: DuQuantLinear, W on a per-row b-bit grid, A scales frozen.
    """
    model = policy.model
    gptq = {n: q for n, q in model.named_modules() if type(q).__name__ == "GptqLinear"}
    duq = {n: q for n, q in model.named_modules() if type(q).__name__ == "DuQuantLinear"}
    assert len(gptq) == len(duq) == 7 * LAYERS, (len(gptq), len(duq))
    assert all("gemma_expert" in n for n in gptq) and all("language_model" in n for n in duq)
    w_bits = run.get("w_bits", 4)
    n_steps = model.snapflow_num_inference_steps(model._num_inference_steps)  # noqa: SLF001
    for n, q in gptq.items():
        assert q._quant_available and q._has_act_scale_table, n  # noqa: SLF001
        assert q._act_scale_table.shape[0] == n_steps, n  # noqa: SLF001
        assert int(row_levels(q._weight_q, 128).max()) <= 2**w_bits, n  # noqa: SLF001
    for n, q in duq.items():
        assert q._weight_quantized_cached and int(row_levels(q._W_t_quantized).max()) <= 2**w_bits, n  # noqa: SLF001
        assert q._act_scale_initialized, n  # noqa: SLF001
    print(f"[omega_qvla] {len(gptq)} GptqLinear ({n_steps}-step A table) + {len(duq)} DuQuantLinear, W{w_bits}")
    return gptq | duq


def audit(toml: str, name: str) -> None:
    import torch

    from pi05_quant_rank import apply_method, load_config, load_policy, probe_actions

    cfg = load_config(toml)
    run = next(r for r in cfg["run"] if r["name"] == name)
    policy = load_policy(cfg)
    fp = probe_actions(policy, cfg["benchmark"]).float()
    apply_method(policy, run, cfg)
    mods = globals()[f"check_{run['method']}"](policy, run)

    ran = set()
    hooks = [m.register_forward_hook(lambda *_, n=n: ran.add(n)) for n, m in mods.items()]
    q = probe_actions(policy).float()
    for h in hooks:
        h.remove()
    assert ran == set(mods), f"{len(mods) - len(ran)} quantized modules never ran, e.g. {sorted(set(mods) - ran)[:3]}"
    assert torch.equal(probe_actions(policy).float(), q), "second probe differs: quantizer state changes at eval"
    assert not torch.equal(q, fp), "output equals FP: quantization is not in the predict path"
    rel = float((q - fp).norm() / fp.norm())
    print(f"[{name}] {len(mods)} quantized modules ran; action chunk rel. L2 error vs FP {rel:.3f}")
    assert torch.isfinite(q).all() and rel < 1.0, rel


@pytest.mark.long
@pytest.mark.parametrize("name", RUNS)
def test_run_is_quantized(name: str) -> None:
    r = subprocess.run([sys.executable, __file__, TOML, name], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]


if __name__ == "__main__":
    audit(*sys.argv[1:3])
