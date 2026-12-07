#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Check that pi05_omega_qvla_libero.install_step_context maps Pi0.5 timesteps to step indices."""

from __future__ import annotations

import torch

import pi05_omega_qvla_libero as m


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
