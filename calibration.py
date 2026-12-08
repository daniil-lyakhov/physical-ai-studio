# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Calibration frames shared by the pi05_*_libero quantization methods (LIBERO and LIBERO-MAX sweeps alike).

QVLA's recipe: one random frame from each of ``n`` distinct LeRobot LIBERO training trajectories, balanced across
the four suites (Pi0.5 LIBERO is one model for all of them; libero_10 alone has 379 trajectories). Deterministic in
every process, and ``frames(k)`` is a prefix-balanced subset of ``frames(n)`` for k < n. The first call downloads the
picked episodes into the HF cache (~20 MB each, ~12 GB for 512).
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import chain, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from physicalai.data import Observation

# v2.1 has one parquet per episode; v3.0 holds the same frames but its meta/episodes file offsets are stale.
REPO, REVISION = "HuggingFaceVLA/libero", "v2.1"
N, SEED = 512, 42
SUITE_TASKS = {  # dataset task_index ranges, checked against libero.libero.benchmark task.language
    "libero_spatial": range(30, 40),
    "libero_object": range(20, 30),
    "libero_goal": range(10, 20),
    "libero_10": range(10),
}


def tag(n: int = N) -> str:
    """Short id of ``frames(n)``, for cache names and sweep identity."""
    return hashlib.md5(repr((REPO, REVISION, n, SEED, SUITE_TASKS)).encode()).hexdigest()[:8]  # noqa: S324


def frames(n: int = N) -> list[Observation]:
    """``n`` single-frame Observations (LiberoGym layout), suites interleaved so any prefix stays balanced."""
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image

    from physicalai.data import Observation

    get = partial(hf_hub_download, REPO, repo_type="dataset", revision=REVISION)
    info = json.loads(Path(get("meta/info.json")).read_text())
    task_index = {t["task"]: t["task_index"] for t in map(json.loads, Path(get("meta/tasks.jsonl")).read_text().splitlines())}
    episodes = [json.loads(line) for line in Path(get("meta/episodes.jsonl")).read_text().splitlines()]

    picked = []
    for i, (suite, tasks) in enumerate(SUITE_TASKS.items()):
        pool = [e for e in episodes if task_index[e["tasks"][0]] in tasks]
        random.Random(f"{SEED}-{suite}").shuffle(pool)
        picked.append(pool[: n // len(SUITE_TASKS) + (i < n % len(SUITE_TASKS))])
    picked = [e for e in chain.from_iterable(zip_longest(*picked)) if e]
    assert len(picked) == n, f"only {len(picked)} trajectories for n={n}"

    def load(e: dict) -> Observation:
        ep = e["episode_index"]
        path = get(info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep))
        row = pq.read_table(path).slice(random.Random(f"{SEED}-{ep}").randrange(e["length"]), 1).to_pylist()[0]
        images = {
            cam: torch.from_numpy(np.array(Image.open(io.BytesIO(row[f"observation.images.{cam}"]["bytes"]))))
            .permute(2, 0, 1)[None]
            .float()
            / 255.0
            for cam in ("image", "image2")
        }
        return Observation(images=images, state=torch.tensor(row["observation.state"])[None], task=[e["tasks"][0]])

    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(load, picked))
