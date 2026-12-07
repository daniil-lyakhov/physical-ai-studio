#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pi05_quantvla_libero: DuQuant patching (long) and ATM/OHB calibration (fast).

Quick run: ``pytest test_pi05_quantvla_libero.py -m "not long"``
"""

from __future__ import annotations

import copy
import sys

import pytest
import torch
from transformers import CONFIG_MAPPING

sys.path.insert(0, "/home/dlyakhov/Projects/experimental_vla_q/QuantVLA")

import pi05_quantvla_libero as m  # noqa: E402
from gr00t.quantization import DuQuantLinear  # noqa: E402

from physicalai.policies.pi05.pi_gemma import PiGemmaForCausalLM  # noqa: E402


@pytest.mark.long
def test_quantize_patches_pi05(tmp_path) -> None:
    m.QCFG.pack_dir = str(tmp_path)  # don't touch the real rotation cache
    policy = m.Pi05(pretrained_name_or_path=m.CHECKPOINT)
    policy.to("cuda" if torch.cuda.is_available() else "cpu")
    m.quantize(policy.model)

    patched = {n for n, mod in policy.model.named_modules() if isinstance(mod, DuQuantLinear)}
    llm = "paligemma_with_expert.paligemma.model.language_model.layers"
    expert = "paligemma_with_expert.gemma_expert.model.layers"

    assert len(patched) == 18 * 7 + 18 * 3
    assert f"{llm}.0.self_attn.q_proj" in patched
    assert f"{llm}.17.mlp.down_proj" in patched
    assert f"{expert}.0.mlp.gate_proj" in patched
    assert f"{expert}.0.self_attn.q_proj" not in patched  # expert attention stays FP
    assert not any("vision" in n for n in patched)
    assert not any("layernorm" in n for n in patched)
    assert "action_out_proj" not in patched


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
