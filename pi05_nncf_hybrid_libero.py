# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pi0.5 hybrid, for ``pi05_quant_rank.py``: W8A8 PTQ on the VLM, weight compression on the action expert.

1. ``pi05_nncf_ptq_libero.quantize(scope="vlm")``: INT8 weights + activations with SmoothQuant on the PaliGemma LLM,
   everything else ignored.
2. ``nncf.compress_weights`` on top, on the expert projections only (``EXPERT_RE``). Data-aware modes calibrate on
   the PTQ model, so the expert's statistics see the INT8 VLM's KV cache, as at deployment.
"""

from __future__ import annotations

from typing import Any

from nncf import CompressWeightsMode

import pi05_nncf_ptq_libero as ptq
from physicalai.policies.pi05 import Pi05
from pi05_nncf_wc_libero import compress, hook_predict, scope_ignored
from pi05_quant_scope import EXPERT_RE


def quantize(
    policy: Pi05,
    preset: str | None = None,
    sq_alpha: float = 0.95,
    target_device: str = "CPU",
    mode: str = CompressWeightsMode.INT8_ASYM.value,
    **wc_kwargs: Any,
) -> None:
    """PTQ the VLM, then compress the expert in ``mode``; ``wc_kwargs`` go to ``nncf.compress_weights``."""
    ptq.quantize(policy, scope="vlm", preset=preset, sq_alpha=sq_alpha, target_device=target_device)
    # Undo hook_predict: eval forward() calls predict_action_chunk, so WC's trace would nest FunctionHookMode.
    del policy.model.predict_action_chunk

    mode = CompressWeightsMode(mode)
    calib = ptq.calib_inputs(policy, 1 if mode in {CompressWeightsMode.INT8_ASYM, CompressWeightsMode.INT8_SYM} else None)
    print(f"[nncf_hybrid] expert mode={mode.value} {wc_kwargs} on {len(calib)} calib frames", flush=True)
    model, ignored = scope_ignored(policy.model, calib[0], EXPERT_RE)
    policy.model = compress(model, calib, mode=mode, ignored_scope=ignored, **wc_kwargs)
    hook_predict(policy.model)
