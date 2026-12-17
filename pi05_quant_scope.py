# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared layer scope for ``aligned=True`` in the pi05_*_libero quantization scripts.

All attention/MLP projections of the PaliGemma LLM and the action expert (Omega-QVLA's own scope).
Vision tower, embeddings, norms, lm_head and action/time/state projections stay FP.
Matched against ``policy.model.named_modules()`` names.

Also ``VLA_Q_ROOT``: the folder with the method repos (QVLA, QuantVLA, Omega-QVLA, ActQuant). Env var ``VLA_Q_ROOT``,
default ``../experimental_vla_q`` next to this repo.
"""

import os

VLA_Q_ROOT = os.environ.get("VLA_Q_ROOT", f"{os.path.dirname(os.path.abspath(__file__))}/../experimental_vla_q")

ALIGNED_RE = (
    r"^paligemma_with_expert\.(paligemma\.model\.language_model|gemma_expert\.model)\.layers\.\d+\."
    r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$"
)

# The PaliGemma LLM half of ALIGNED_RE (no action expert).
VLM_RE = (
    r"^paligemma_with_expert\.paligemma\.model\.language_model\.layers\.\d+\."
    r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$"
)

# The action-expert half of ALIGNED_RE.
EXPERT_RE = (
    r"^paligemma_with_expert\.gemma_expert\.model\.layers\.\d+\."
    r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$"
)
