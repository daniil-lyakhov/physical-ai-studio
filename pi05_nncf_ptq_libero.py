# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pi0.5 W8A8 with NNCF post-training quantization (``nncf.quantize``), for ``pi05_quant_rank.py``.

INT8 weights per output channel, INT8 activations per tensor, SmoothQuant first (``ModelType.TRANSFORMER``).
Only the linears in the scope are quantized; every other op is ignored. The expert runs once per denoising step,
so it gets one activation quantizer per step; SmoothQuant skips it (shared weights).
"""

from __future__ import annotations

import nncf
import torch
from nncf.quantization.advanced_parameters import AdvancedQuantizationParameters, AdvancedSmoothQuantParameters
from nncf.quantization.algorithms.smooth_quant.algorithm import SmoothQuant
from nncf.tensor import TensorDataType

import calibration
from physicalai.data.constants import NOISE
from physicalai.policies.pi05 import Pi05
from pi05_nncf_wc_libero import hook_predict, scope_ignored
from pi05_quant_scope import ALIGNED_RE, VLM_RE

SCOPES = {"aligned": ALIGNED_RE, "vlm": VLM_RE}

_scale_and_ratio = SmoothQuant._calculate_scale_and_ratio  # noqa: SLF001


def _scale_and_ratio_f32(activations, weights, alpha, quantile=0.1):  # noqa: ANN001, ANN202
    """NNCF 3.4 bug workaround: its torch quantile goes through numpy, which has no bf16. Compute in f32."""
    f32 = TensorDataType.float32
    scales, ratio = _scale_and_ratio(activations.astype(f32), weights.astype(f32), alpha, quantile)
    return scales.astype(activations.dtype), ratio


SmoothQuant._calculate_scale_and_ratio = staticmethod(_scale_and_ratio_f32)  # noqa: SLF001
_nodes_to_smooth = SmoothQuant._get_nodes_to_smooth_data  # noqa: SLF001


def calib_inputs(policy: Pi05, n: int | None = None) -> list[dict]:
    """Preprocessed calibration frames, noise as an input (as in the rollouts): sampled inside the model, NNCF sees
    the first denoising step's expert layer-0 q/k/v input as a constant and leaves it unquantized."""
    shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
    return [
        {**policy._preprocessor(f.to(policy.device).to_dict()), NOISE: torch.randn(shape, device=policy.device)}  # noqa: SLF001
        for f in calibration.frames(n)
    ]


def quantize(
    policy: Pi05, scope: str = "aligned", preset: str | None = None, sq_alpha: float = 0.95, target_device: str = "CPU"
) -> None:
    """``nncf.quantize`` ``policy.model`` on the calibration frames; ``scope`` is ``aligned`` or ``vlm``."""
    calib = calib_inputs(policy)
    print(f"[nncf_ptq] scope={scope} preset={preset} sq_alpha={sq_alpha} on {len(calib)} calib frames", flush=True)
    wrapped, ignored = scope_ignored(policy.model, calib[0], SCOPES[scope], weighted_only=False)
    # NNCF 3.4 SmoothQuant does not get the ignored scope: it would also smooth the vision tower.
    names = set(ignored.names)
    SmoothQuant._get_nodes_to_smooth_data = lambda self, graph, metatypes: [  # noqa: SLF001
        d for d in _nodes_to_smooth(self, graph, metatypes) if d[0].node_name not in names
    ]
    # nncf.quantize deep-copies the model first; two Pi0.5 copies do not fit a 24 GB GPU. Quantize in place.
    wrapped.model.__deepcopy__ = lambda memo: wrapped.model
    policy.model = nncf.quantize(
        wrapped.model,
        nncf.Dataset(calib, lambda x: (x,)),
        preset=nncf.QuantizationPreset(preset) if preset else None,
        target_device=nncf.TargetDevice(target_device),
        subset_size=len(calib),
        model_type=nncf.ModelType.TRANSFORMER,
        ignored_scope=ignored,
        advanced_parameters=AdvancedQuantizationParameters(
            smooth_quant_alphas=AdvancedSmoothQuantParameters(matmul=sq_alpha)
        ),
    )
    del policy.model.__deepcopy__
    hook_predict(policy.model)
