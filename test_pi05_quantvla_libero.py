#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pi05_quantvla_libero: DuQuantLinear numerics and ATM/OHB calibration.

Model-level checks (layers swapped, scales frozen) are in test_pi05_quant_rank.py.
"""

from __future__ import annotations

import copy

import pytest
import torch
from transformers import CONFIG_MAPPING

import pi05_quantvla_libero as m  # noqa: E402
from gr00t.quantization import DuQuantLinear  # noqa: E402

from physicalai.policies.pi05.pi_gemma import PiGemmaForCausalLM  # noqa: E402


def _duquant(tmp_path, w_bits: int, a_bits: int) -> tuple[torch.nn.Linear, DuQuantLinear, torch.Tensor]:
    """Tiny Linear wrapped with the script's QCFG, activation scale calibrated on one batch."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 128)
    x = torch.randn(64, 256)
    cfg = m.DuQuantConfig(**m.QCFG | {"weight_bits": w_bits, "act_bits": a_bits, "calib_batches": 1, "pack_dir": str(tmp_path)})
    q = DuQuantLinear(lin, "tiny", cfg)
    q(x)  # fills the calibrator, scale frozen from here on
    return lin, q, x


def test_duquant_rotation_is_exact(tmp_path) -> None:
    """No quantization (bits 0): permutation, rotation and row restore cancel, so all error is quantization error."""
    lin, q, x = _duquant(tmp_path, 0, 0)
    torch.testing.assert_close(q(x), lin(x), rtol=0, atol=1e-4)


def test_duquant_w4a8(tmp_path) -> None:
    """W4: <=16 levels per rotated weight row; A8 scale frozen after calibration; error bounded."""
    lin, q, x = _duquant(tmp_path, 4, 8)
    w = q._W_t_quantized.sort(dim=1).values  # noqa: SLF001
    assert int(((w[:, 1:] != w[:, :-1]).sum(1) + 1).max()) <= 16
    assert q._act_scale_initialized  # noqa: SLF001
    y = q(x)
    torch.testing.assert_close(q(x), y, rtol=0, atol=0)  # no state change at eval
    rel = (y - lin(x)).norm() / lin(x).norm()
    assert 0 < rel < 0.3, rel


@pytest.mark.xfail(strict=True, reason="act scale is static per input channel: Q(x/s)*s @ Q(W)^T has no integer GEMM")
def test_act_quant_is_int_gemm_realizable(tmp_path) -> None:
    """Deployable A-quant needs a per-tensor/per-token scale (or s folded into W before W is quantized)."""
    _, q, _ = _duquant(tmp_path, 4, 8)
    assert q._act_scale.numel() != q.in_features  # noqa: SLF001


def test_atm_calibration_tiny_expert() -> None:
    """Tiny Pi0.5-style expert: hooks fire per layer, alpha/beta undo a known drift, NNCF wrapper is removable."""
    torch.manual_seed(0)
    cfg = CONFIG_MAPPING["gemma"](
        head_dim=8, hidden_size=32, intermediate_size=64, num_attention_heads=8, num_hidden_layers=3,
        num_key_value_heads=1, vocab_size=10, use_adarms=True, adarms_cond_dim=32,
    )  # fmt: skip
    cfg._attn_implementation = "eager"  # noqa: SLF001
    fp = PiGemmaForCausalLM(cfg).model.eval().requires_grad_(False)
    q = copy.deepcopy(fp)
    for layer in q.layers:  # fake "quantization" drift: logits x0.8, attn output x0.9
        layer.self_attn.k_proj.weight.mul_(0.8)
        layer.self_attn.o_proj.weight.mul_(0.9)

    mask = torch.zeros(1, 1, 5, 5)
    mask[..., -1] = -2.38e38  # one masked key, must be excluded from the std
    x = {
        "inputs_embeds": torch.randn(1, 5, 32), "adarms_cond": torch.randn(1, 32),
        "position_ids": torch.arange(5)[None], "attention_mask": mask, "use_cache": False,
    }  # fmt: skip

    def stats(model: torch.nn.Module) -> dict[str, list[torch.Tensor]]:
        return m.collect_stats(model, lambda: [model.forward(**x) for _ in range(2)])

    s_fp, s_q = stats(fp), stats(q)
    assert [t.shape for t in s_fp["std"]] == [torch.Size([8])] * 3  # every layer hooked, per head
    assert len(s_fp["rms"]) == 3
    assert all(torch.isfinite(t).all() for t in s_fp["std"] + s_fp["rms"])

    factors = m.atm_factors(s_fp, s_q)
    # Layer 0 sees identical inputs, so alpha is exactly 1/0.8; deeper layers see drifted inputs.
    assert factors[0]["all"] == pytest.approx([1.25] * 8, rel=1e-3)
    assert all(m.ALPHA_MIN <= a <= m.ALPHA_MAX for f in factors for a in f["all"])
    assert factors[0]["beta"] > 1.0  # o_proj was shrunk

    m.apply_atm(q, factors)
    s_q2 = stats(q)
    torch.testing.assert_close(s_q2["std"][0], s_fp["std"][0], rtol=1e-3, atol=0)
    assert float(s_q2["rms"][0]) == pytest.approx(float(s_fp["rms"][0]), rel=0.05)

    del q.forward  # same unwrap as quantize_and_calibrate
    assert q(**x).last_hidden_state.shape == (1, 5, 32)
