#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pi0.5 LIBERO eval with NNCF weight compression (CUDA).

`compress()` is standalone: pass any torch module plus a list of its forward inputs.
Here it gets `policy.model` (Pi05Model, eval forward = action chunk) and preprocessed LIBERO frames.

    env/bin/python pi05_nncf_wc_libero.py                                            # INT8_ASYM, data-free
    env/bin/python pi05_nncf_wc_libero.py --mode int8_sym
    env/bin/python pi05_nncf_wc_libero.py --mode int4_sym                            # INT4 RTN, group 128
    env/bin/python pi05_nncf_wc_libero.py --mode int4_sym --awq --scale-estimation
    env/bin/python pi05_nncf_wc_libero.py --mode int4_asym --ratio 0.8 --sensitivity-metric hessian_input_activation
    env/bin/python pi05_nncf_wc_libero.py --mode int4_sym --gptq                     # needs NNCF with torch GPTQ
"""

from __future__ import annotations

import argparse
import io
import logging
import re
from typing import Any

import nncf
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from nncf import BackupMode, CompressWeightsMode, SensitivityMetric
from nncf.quantization.algorithms.weight_compression.awq import AWQ
from nncf.torch.function_hook import get_hook_storage
from nncf.torch.function_hook.hook_executor_mode import FunctionHookMode
from nncf.torch.model_creation import wrap_model
from PIL import Image

from physicalai.benchmark.gyms import LiberoBenchmark
from physicalai.data import Observation
from physicalai.policies.pi05 import Pi05
from pi05_quant_scope import ALIGNED_RE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"
SEED = 42
CALIB_REPO = "HuggingFaceVLA/libero"
# Episodes of task_index 0..9 (libero_10) live in data files 0..~145 (see pi05_qvla_libero.py).
CALIB_FILES = range(0, 140, 10)
FRAMES_PER_FILE = 8  # 14 files x 8 = 112 frames
MODES = [CompressWeightsMode.INT8_ASYM, CompressWeightsMode.INT8_SYM, CompressWeightsMode.INT4_ASYM, CompressWeightsMode.INT4_SYM]

_get_awq_data = AWQ._get_awq_data  # noqa: SLF001


def _awq_data_same_call(self: AWQ, graph: Any, all_weight_params: list) -> dict:
    """NNCF 3.4 bug workaround: the expert's layers run once per denoising step, so the graph has one node per call
    sharing a weight. AWQ may pair the compressed (first-call) node with a later call's merge node, which has no
    statistics (KeyError). Use the merge weight's compressed node instead: same call as the target."""
    data = _get_awq_data(self, graph, all_weight_params)
    node_of = {wp.weight_name: wp.node_with_weight for wp in all_weight_params}
    for info in data.values():
        if names := self._backend_entity.get_weight_names_and_port_ids(info.merge_node, graph):  # noqa: SLF001
            info.merge_node = node_of.get(names[0][0], info.merge_node)
    return data


AWQ._get_awq_data = _awq_data_same_call  # noqa: SLF001


def compress(model: torch.nn.Module, calib: list[Any], **kwargs: Any) -> torch.nn.Module:
    """``nncf.compress_weights`` on a torch module; ``kwargs`` go straight to it (mode, ratio, awq, ...).

    ``calib`` items are single forward inputs (``model(item)``). At least one is needed for tracing;
    INT8 modes ignore the rest, data-aware INT4 (AWQ, scale estimation, GPTQ, Hessian mixed precision) uses them.
    """
    kwargs.setdefault("subset_size", len(calib))
    return nncf.compress_weights(model, dataset=nncf.Dataset(calib, lambda x: (x,)), **kwargs)


def calib_frames(files: range) -> list[Observation]:
    """FRAMES_PER_FILE evenly spaced LeRobot LIBERO frames per data file, as batched Observations like LiberoGym's."""
    task_of = {i: s for s, i in LeRobotDatasetMetadata(CALIB_REPO).tasks.task_index.items()}
    frames = []
    for k in files:
        path = hf_hub_download(CALIB_REPO, f"data/chunk-000/file-{k:03d}.parquet", repo_type="dataset")
        table = pq.read_table(path)
        for row in table.take(np.linspace(0, table.num_rows - 1, FRAMES_PER_FILE).astype(int)).to_pylist():
            images = {
                cam: torch.from_numpy(np.array(Image.open(io.BytesIO(row[f"observation.images.{cam}"]["bytes"]))))
                .permute(2, 0, 1)[None]
                .float()
                / 255.0
                for cam in ("image", "image2")
            }
            state = torch.tensor(row["observation.state"])[None]
            frames.append(Observation(images=images, state=state, task=[task_of[row["task_index"]]]))
    return frames


def quantize(policy: Pi05, mode: str = CompressWeightsMode.INT8_ASYM.value, aligned: bool = False, **kwargs: Any) -> None:
    """Compress ``policy.model`` in place; ``kwargs`` are ``nncf.compress_weights`` args, enums as their string values.

    ``aligned``: compress only ``pi05_quant_scope.ALIGNED_RE`` layers (default: every weight but the patch embedding).
    """
    mode = CompressWeightsMode(mode)
    for key, enum in (("sensitivity_metric", SensitivityMetric), ("backup_mode", BackupMode)):
        if key in kwargs:
            kwargs[key] = enum(kwargs[key])
    # INT8 only needs one sample to trace the model.
    frames = calib_frames(CALIB_FILES if mode in {CompressWeightsMode.INT4_ASYM, CompressWeightsMode.INT4_SYM} else CALIB_FILES[:1])
    calib = [policy._preprocessor(f.to(policy.device).to_dict()) for f in frames]  # noqa: SLF001
    print(f"[nncf] mode={mode.value} aligned={aligned} {kwargs} on {len(calib)} calib frames", flush=True)
    model = policy.model
    if aligned:
        # Op node names drop ModuleList indices, so match on the traced weight node feeding each op instead.
        model = wrap_model(model, example_input=(calib[0],), trace_parameters=True)
        graph = model.get_graph()
        ignored = []
        for node in graph.get_all_nodes():
            weights = [p.node_name for p in graph.get_previous_nodes(node) if p.node_name.endswith(".weight")]
            if weights and not re.match(ALIGNED_RE, weights[0].removesuffix(".weight")):
                ignored.append(node.node_name)
        kwargs["ignored_scope"] = nncf.IgnoredScope(names=ignored)
    else:
        # SigLIP casts pixels to patch_embedding.weight.dtype, which compression turns into uint8.
        kwargs.setdefault("ignored_scope", nncf.IgnoredScope(patterns=[".*patch_embedding.*"]))
    model = policy.model = compress(model, calib, mode=mode, **kwargs)

    # NNCF decompresses weights only inside the wrapped forward(); the policy calls predict_action_chunk directly.
    predict = model.predict_action_chunk

    def predict_action_chunk(batch: dict[str, Any]) -> torch.Tensor:
        with FunctionHookMode(model=model, hook_storage=get_hook_storage(model)):
            return predict(batch)

    model.predict_action_chunk = predict_action_chunk


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default=CompressWeightsMode.INT8_ASYM.value, choices=[m.value for m in MODES])
    p.add_argument("--group-size", type=int, help="NNCF default: -1 (per-channel) for INT8, 128 for INT4")
    p.add_argument("--ratio", type=float, help="mixed precision: share of layers in --mode, rest in --backup-mode")
    p.add_argument("--sensitivity-metric", choices=[m.value for m in SensitivityMetric])
    p.add_argument("--backup-mode", choices=[m.value for m in BackupMode])
    p.add_argument("--all-layers", action="store_true", help="also compress embeddings/last layer in --mode")
    p.add_argument("--awq", action="store_true")
    p.add_argument("--scale-estimation", action="store_true")
    p.add_argument("--gptq", action="store_true")
    p.add_argument("--task-suite", default="libero_10")
    p.add_argument("--num-episodes", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        msg = "CUDA is not available."
        raise RuntimeError(msg)
    torch.manual_seed(SEED)

    print(f"[load] {CHECKPOINT}", flush=True)
    policy = Pi05(pretrained_name_or_path=CHECKPOINT)
    policy.to("cuda")
    policy.eval()

    skip = {"task_suite", "num_episodes"}
    quantize(policy, **{k: v for k, v in vars(args).items() if k not in skip and v not in (None, False)})

    tag = args.mode + "".join(f"_{k}" for k in ("awq", "scale_estimation", "gptq") if getattr(args, k))
    tag += f"_r{args.ratio:g}" if args.ratio is not None else ""
    benchmark = LiberoBenchmark(
        task_suite=args.task_suite,
        num_episodes=args.num_episodes,
        seed=SEED,
        video_dir=f"pi05_nncf_{tag}_videos",
    )
    print(f"[eval] {args.task_suite}, {args.num_episodes} episodes per task, {tag}", flush=True)
    results = benchmark.evaluate(policy)

    print("\n" + results.summary())
    print(f"\nOverall success rate: {results.overall_success_rate:.1f}%")


if __name__ == "__main__":
    main()
