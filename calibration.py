# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Calibration frames for the pi05_*_libero quantization methods: one ``FrameSet`` class per benchmark's dataset.

QVLA's recipe: one random frame from each of ``n`` distinct LeRobot training trajectories. Every set is deterministic in
every process, and ``frames(k)`` is a prefix of ``frames(n)`` for k < n, balanced across the set's groups.
The methods call ``tag()`` / ``frames()`` on the active set; pi05_quant_rank.apply_method picks it with ``use(name)``.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import chain, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from physicalai.data import Observation


class FrameSet:
    """``n`` single-frame Observations from ``n`` distinct episodes of a LeRobot dataset."""

    N, SEED = 512, 42

    def tag(self, n: int) -> str:
        """Short id of ``frames(n)``, for cache names and sweep identity."""
        raise NotImplementedError

    def frames(self, n: int) -> list[Observation]:
        raise NotImplementedError

    def pick(self, groups: dict[str, list], n: int) -> list:
        """``n`` items balanced across ``groups``: each group shuffled, then interleaved, so any prefix stays balanced."""
        picked = []
        for i, (name, pool) in enumerate(groups.items()):
            pool = list(pool)
            random.Random(f"{self.SEED}-{name}").shuffle(pool)
            picked.append(pool[: n // len(groups) + (i < n % len(groups))])
        picked = [x for x in chain.from_iterable(zip_longest(*picked)) if x is not None]
        assert len(picked) == n, f"only {len(picked)} episodes for n={n}"
        return picked

    @staticmethod
    def observation(images: dict, state, task: str) -> Observation:
        """uint8 HWC images -> the gyms' (and real2sim_server's) layout: float [1, 3, H, W] in [0, 1]."""
        import torch

        from physicalai.data import Observation

        images = {cam: torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255.0 for cam, img in images.items()}
        return Observation(images=images, state=torch.tensor(state)[None], task=[task])


class Libero(FrameSet):
    """``HuggingFaceVLA/libero``, balanced across the four suites (Pi0.5 LIBERO is one model for all of them; libero_10
    alone has 379 trajectories). The first call downloads the picked episodes into the HF cache (~12 GB for 512)."""

    # v2.1 has one parquet per episode; v3.0 holds the same frames but its meta/episodes file offsets are stale.
    REPO, REVISION = "HuggingFaceVLA/libero", "v2.1"
    SUITE_TASKS = {  # dataset task_index ranges, checked against libero.libero.benchmark task.language
        "libero_spatial": range(30, 40),
        "libero_object": range(20, 30),
        "libero_goal": range(10, 20),
        "libero_10": range(10),
    }

    def tag(self, n: int) -> str:
        return hashlib.md5(repr((self.REPO, self.REVISION, n, self.SEED, self.SUITE_TASKS)).encode()).hexdigest()[:8]  # noqa: S324

    def frames(self, n: int) -> list[Observation]:
        import numpy as np
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        from PIL import Image

        get = partial(hf_hub_download, self.REPO, repo_type="dataset", revision=self.REVISION)
        info = json.loads(Path(get("meta/info.json")).read_text())
        tasks = map(json.loads, Path(get("meta/tasks.jsonl")).read_text().splitlines())
        task_index = {t["task"]: t["task_index"] for t in tasks}
        episodes = [json.loads(line) for line in Path(get("meta/episodes.jsonl")).read_text().splitlines()]
        groups = {s: [e for e in episodes if task_index[e["tasks"][0]] in ts] for s, ts in self.SUITE_TASKS.items()}

        def load(e: dict) -> Observation:
            ep = e["episode_index"]
            path = get(info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep))
            row = pq.read_table(path).slice(random.Random(f"{self.SEED}-{ep}").randrange(e["length"]), 1).to_pylist()[0]
            images = {
                cam: np.array(Image.open(io.BytesIO(row[f"observation.images.{cam}"]["bytes"])))
                for cam in ("image", "image2")
            }
            return self.observation(images, row["observation.state"], e["tasks"][0])

        with ThreadPoolExecutor(16) as ex:
            return list(ex.map(load, self.pick(groups, n)))


class BucketSort(FrameSet):
    """``iMaxxgx/bucket-sort-mix-s26b``: the real2sim SPS model's training mix (sim, real and DAgger episodes; the eval
    seeds and held-out lights were never recorded into it). Frames are streamed from the AV1 videos with HTTP range
    reads (~4 s each, no 34 GB download); the decoded set is cached in ``CACHE`` for every later call."""

    NAME = "bucket_sort"
    REPO, REVISION = "iMaxxgx/bucket-sort-mix-s26b", "a5cac3cfb4298a29898b79291872285124f56796"
    CAMERAS = ("overview", "gripper")
    CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pi05_calibration"

    def tag(self, n: int) -> str:
        return hashlib.md5(repr((self.REPO, self.REVISION, n, self.SEED)).encode()).hexdigest()[:8]  # noqa: S324

    @staticmethod
    def groups(episodes: list[dict]) -> dict[str, list[dict]]:
        """Groups ``pick`` balances across."""
        return {"all": episodes}

    def frames(self, n: int) -> list[Observation]:
        import numpy as np

        path = self.CACHE / f"{self.NAME}_{self.tag(n)}.npz"
        self.CACHE.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # one worker streams, the others wait and read its cache (HF rate limits)
            if not path.exists():
                print(f"[calibration] {self.NAME}: streaming {n} frames into {path}", flush=True)
                tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
                np.savez(tmp, **self.decode(n))
                tmp.replace(path)
        with np.load(path) as z:
            a = {k: z[k] for k in z.files}
        return [self.observation({c: a[c][i] for c in self.CAMERAS}, a["state"][i], str(a["task"][i])) for i in range(n)]

    def decode(self, n: int) -> dict:
        """The picked frames as arrays: one per camera [n, H, W, 3] uint8, ``state`` [n, D], ``task`` [n]."""
        import av
        import numpy as np
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem, hf_hub_download

        get = partial(hf_hub_download, self.REPO, repo_type="dataset", revision=self.REVISION)
        info = json.loads(Path(get("meta/info.json")).read_text())
        vk = [f"videos/observation.images.{c}/{k}" for c in self.CAMERAS for k in ("chunk_index", "file_index", "from_timestamp")]
        cols = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index", "dataset_from_index", *vk]
        episodes = pq.read_table(get("meta/episodes/chunk-000/file-000.parquet"), columns=cols).to_pylist()
        assert len(episodes) == info["total_episodes"], "meta/episodes spans several files"
        picked = self.pick(self.groups(episodes), n)
        frame = [random.Random(f"{self.SEED}-{e['episode_index']}").randrange(e["length"]) for e in picked]

        rows = {}  # global frame index -> data row, from the (few, ~100 MB) data files the picks are in
        want = pa.array([e["dataset_from_index"] + i for e, i in zip(picked, frame, strict=True)])
        for c, f in sorted({(e["data/chunk_index"], e["data/file_index"]) for e in picked}):
            cols = ["index", "episode_index", "frame_index", "observation.state"]
            table = pq.read_table(get(info["data_path"].format(chunk_index=c, file_index=f)), columns=cols)
            rows |= {r["index"]: r for r in table.filter(pc.is_in(table["index"], want)).to_pylist()}
        state = []
        for e, i in zip(picked, frame, strict=True):
            r = rows[e["dataset_from_index"] + i]
            assert (r["episode_index"], r["frame_index"]) == (e["episode_index"], i), (r, e["episode_index"], i)
            state.append(r["observation.state"])

        total = len(self.CAMERAS) * n
        fs, done = HfFileSystem(), iter(range(1, total + 1))

        def image(job: tuple[dict, int, str]) -> np.ndarray:
            e, i, cam = job
            if (k := next(done)) % 64 == 0 or k == total:
                print(f"[calibration] {self.NAME}: {k}/{total} images", flush=True)
            k = f"videos/observation.images.{cam}"
            p = info["video_path"].format(
                video_key=f"observation.images.{cam}", chunk_index=e[f"{k}/chunk_index"], file_index=e[f"{k}/file_index"]
            )
            ts = e[f"{k}/from_timestamp"] + i / info["fps"]
            with fs.open(f"datasets/{self.REPO}@{self.REVISION}/{p}", "rb", block_size=2**20) as fh, av.open(fh) as c:
                s = c.streams.video[0]
                c.seek(int(ts / s.time_base), stream=s, backward=True)
                for fr in c.decode(s):
                    if fr.time >= ts - 0.5 / info["fps"]:
                        return fr.to_ndarray(format="rgb24")
            msg = f"no frame at {ts} s in {p}"
            raise ValueError(msg)

        jobs = [(e, i, cam) for cam in self.CAMERAS for e, i in zip(picked, frame, strict=True)]
        with ThreadPoolExecutor(16) as ex:
            images = list(ex.map(image, jobs))
        arrays = {cam: np.stack(images[k * n : (k + 1) * n]) for k, cam in enumerate(self.CAMERAS)}
        return arrays | {"state": np.asarray(state, np.float32), "task": np.array([e["tasks"][0] for e in picked])}


class SO101(BucketSort):
    """``5hadytru/so101_bench_sim_WM``: the SO-101 Bench pi05 checkpoint's training set (sim; the val-set layouts are
    held out). Same AV1 streaming and cache as ``BucketSort``; the ``*_init`` cameras are each episode's first frame."""

    NAME = "so101"
    REPO, REVISION = "5hadytru/so101_bench_sim_WM", "0dfa3372ceb63a7db9859c939afdfac9a99d735a"
    CAMERAS = ("overhead", "wrist", "overhead_init", "wrist_init")


class RoboCasa(BucketSort):
    """``lerobot/robocasa_target_human_unified`` (h264): the 50 target tasks ``lerobot/pi05_robocasa`` was trained on,
    balanced across tasks (~10 frames each for 512). Its prompts are class names (``CloseFridge``), not ``ep_meta["lang"]``."""

    NAME = "robocasa"
    REPO, REVISION = "lerobot/robocasa_target_human_unified", "a1c7cba1a128f5dd8d3084012ba366d10ce174d9"
    CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")  # the checkpoint's order
    # dataset state is base_pos, base_quat, eef_pos, eef_quat, gripper; the checkpoint's is eef_pos, eef_quat, base_pos,
    # base_quat, gripper (rank_robocasa.STATE_ORDER)
    STATE_PERM = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]

    @staticmethod
    def groups(episodes: list[dict]) -> dict[str, list[dict]]:
        out = {}
        for e in episodes:
            out.setdefault(e["tasks"][0], []).append(e)
        return out

    def frames(self, n: int) -> list[Observation]:  # the cache keeps the dataset's raw layout
        out = super().frames(n)
        for o in out:
            o.state = o.state[..., self.STATE_PERM]
        return out


SETS = {"libero": Libero(), "bucket_sort": BucketSort(), "so101": SO101(), "robocasa": RoboCasa()}
_active = SETS["libero"]


def use(name: str) -> None:
    """Make ``SETS[name]`` the set ``tag()`` and ``frames()`` default to (pi05_quant_rank.apply_method calls it)."""
    global _active  # noqa: PLW0603
    _active = SETS[name]


def tag(n: int | None = None, name: str | None = None) -> str:
    """Short id of ``frames(n, name)``, for cache names and sweep identity."""
    s = SETS[name] if name else _active
    return s.tag(n or s.N)


def frames(n: int | None = None, name: str | None = None) -> list[Observation]:
    """``n`` (default: the set's N) calibration Observations of set ``name`` (default: the active one)."""
    s = SETS[name] if name else _active
    print(f"[calibration] {type(s).__name__}: {n or s.N} frames, tag {s.tag(n or s.N)}", flush=True)
    return s.frames(n or s.N)
