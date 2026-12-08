# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared layer scope for ``aligned=True`` in the pi05_*_libero quantization scripts.

All attention/MLP projections of the PaliGemma LLM and the action expert (Omega-QVLA's own scope).
Vision tower, embeddings, norms, lm_head and action/time/state projections stay FP.
Matched against ``policy.model.named_modules()`` names.
"""

ALIGNED_RE = (
    r"^paligemma_with_expert\.(paligemma\.model\.language_model|gemma_expert\.model)\.layers\.\d+\."
    r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$"
)
