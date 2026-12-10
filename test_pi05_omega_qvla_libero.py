#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pi05_omega_qvla_libero: step context and the expert pack's GptqLinear numerics."""

from __future__ import annotations

import pytest
import torch

import pi05_omega_qvla_libero as m
from gr00t.quantization import GptqConfig, GptqLinear


class _FakeModel:
    _num_inference_steps = 10

    def snapflow_num_inference_steps(self, default: int) -> int:
        return default

    def denoise_step(self, *, timestep: torch.Tensor) -> int | None:
        return m.get_current_dit_step()


def test_step_context() -> None:
    model = _FakeModel()
    n = m.install_step_context(model)
    dt = -1.0 / n
    seen = [model.denoise_step(timestep=torch.tensor(1.0 + s * dt).expand(2)) for s in range(n)]
    assert seen == list(range(n))
    assert m.get_current_dit_step() is None


def _packed(tmp_path, w_bits: int, a_bits: int) -> tuple[torch.nn.Linear, GptqLinear, list[torch.Tensor]]:
    """Tiny Linear packed by m.pack_layer (2 denoising steps) and loaded as GptqLinear, like quantize() does.

    Bits 0 = off (GptqLinear runtime switch; the pack is then built with an unused A8 table).
    """
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 128)
    steps = [torch.randn(64, 256) * (t + 1) for t in range(2)]
    torch.save({"tiny": m.pack_layer(lin.weight, steps, w_bits, a_bits or 8, 64, 99.9)}, tmp_path / "pack.pt")
    cfg = GptqConfig(enabled=True, path=str(tmp_path / "pack.pt"), weight_bits=w_bits, act_bits=a_bits, missing="error")
    return lin, GptqLinear(lin, "tiny", cfg), steps


def test_pack_rotation_is_exact(tmp_path) -> None:
    """No quantization (bits 0): the stored rotations undo each other, so all W4A4 error is quantization error."""
    lin, q, steps = _packed(tmp_path, 0, 0)
    torch.testing.assert_close(q(steps[0]), lin(steps[0]), rtol=0, atol=2e-2)  # fp16-stored rotation blocks


def test_pack_w4a4(tmp_path) -> None:
    """W4: <=16 levels per (row, 128-column GPTQ block); A4: per-step scale row is the one applied."""
    lin, q, steps = _packed(tmp_path, 4, 4)
    w = q._weight_q.reshape(-1, 128).sort(dim=1).values  # noqa: SLF001
    assert int(((w[:, 1:] != w[:, :-1]).sum(1) + 1).max()) <= 16
    assert q._act_scale_table.shape == (2, 256)  # noqa: SLF001
    ys = []
    for t in range(2):
        with m.set_dit_quant_step(t, total=2):
            ys.append(q(steps[1]))
    assert not torch.equal(ys[0], ys[1])  # step context selects the table row
    rel = (ys[1] - lin(steps[1])).norm() / lin(steps[1]).norm()
    assert 0 < rel < 0.5, rel


@pytest.mark.xfail(strict=True, reason="act scale is static per input channel: Q(x/s)*s @ Q(W)^T has no integer GEMM")
def test_act_quant_is_int_gemm_realizable(tmp_path) -> None:
    """Deployable A-quant needs a per-tensor/per-token scale (or s folded into W before W is quantized)."""
    _, q, _ = _packed(tmp_path, 4, 4)
    assert q._act_scale_table.shape[-1] != q.in_features  # noqa: SLF001
