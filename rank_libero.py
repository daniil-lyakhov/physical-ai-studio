# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""``benchmark = "libero"`` for pi05_quant_rank.py: a case is ``"task/ep"`` of a LIBERO suite (LiberoBenchmark).

Every ``rank_<benchmark>.py`` module defines the same names; pi05_quant_rank.py's docstring lists them.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

DEFAULTS = {
    "checkpoint": "lerobot/pi05_libero_finetuned_v044",
    "task_suite": "libero_10",
    "num_episodes": 50,  # budget: episodes per task (LIBERO has 50 init states; more reuse them with new noise)
}
PROBE = (("image", "image2"), 8, "put both the alphabet soup and the tomato sauce in the basket")
CALIBRATION = "libero"  # calibration.py frame set
SHUFFLE = True
N_TASKS = {"libero_spatial": 10, "libero_object": 10, "libero_goal": 10, "libero_10": 10, "libero_90": 90}


def sources(cfg: dict) -> list[str | None]:
    return [None]


def cases(cfg: dict) -> list[list]:
    return [[f"{t}/{e}", None] for t in range(N_TASKS[cfg["task_suite"]]) for e in range(cfg["num_episodes"])]


def identity(cfg: dict) -> dict:
    # The keys LIBERO sweeps have always had in order.json (also the LIBERO-MAX ones): changing them breaks resuming.
    return {
        "task_suite": cfg["task_suite"],
        "manifest": cfg.get("manifest", "benchmark/lite/libero_max_lite.json"),
        "query_interval": cfg.get("query_interval", 5),
    }


def job_env(cfg: dict, source: str | None) -> dict:
    return {}


def prepare() -> None:
    pass


def report_extra(records: dict, cases: dict) -> dict:
    return {}


def feed_noise(policy, bench, seed: int, log: dict) -> None:
    """Give episode (task, ep) start noise seeded by (seed, task, ep), whatever the budget, and log action hashes."""
    import torch

    from physicalai.data.constants import NOISE

    c = policy.config
    steps = bench.max_steps or max(g.get_max_episode_steps() for g in bench.gyms)  # RoboCasa: per-task horizons
    shape = (math.ceil(steps / c.n_action_steps), 1, c.chunk_size, c.max_action_dim)

    cur = {}
    for i, gym in enumerate(bench.gyms):

        def reset(*args, _i=i, _reset=gym.reset, episode_index=0, **kwargs):
            gen = torch.Generator().manual_seed(seed * 10**6 + _i * 10**3 + episode_index)
            cur.update(task=_i, ep=episode_index, k=0, noise=torch.randn(shape, generator=gen))
            log[f"{_i}/{episode_index}"] = []
            return _reset(*args, episode_index=episode_index, **kwargs)

        gym.reset = reset

    predict = policy.model.predict_action_chunk  # after quantize(): wraps e.g. NNCF's hook wrapper

    def predict_with_noise(batch):
        actions = predict({**batch, NOISE: cur["noise"][cur["k"]].to(policy.device)})
        cur["k"] += 1
        log[f"{cur['task']}/{cur['ep']}"].append(hashlib.sha1(actions.float().cpu().numpy().tobytes()).hexdigest()[:12])
        return actions

    policy.model.predict_action_chunk = predict_with_noise


def runner(policy, cfg: dict, out: Path, job: str, source: str | None):
    """``run(cases)`` -> (case, record): per case the rollout ``LiberoBenchmark.evaluate`` does for that episode."""
    from physicalai.benchmark.gyms import LiberoBenchmark

    bench = LiberoBenchmark(task_suite=cfg["task_suite"], num_episodes=cfg["num_episodes"], seed=cfg["seed"])
    return play(policy, bench, cfg, out, job)


def play(policy, bench, cfg: dict, out: Path, job: str):
    """``run(cases)`` -> (case, record): case ``"task/ep"`` is episode ``ep`` of ``bench.gyms[task]``.

    ``bench``: anything with ``gyms``, ``max_steps`` (None: each gym's own) and ``frame_key``, e.g. a Benchmark.
    """
    from physicalai.benchmark.gyms import VideoRecorder
    from physicalai.eval.rollout import rollout

    chunk_log = {}
    feed_noise(policy, bench, cfg["seed"], chunk_log)
    mode = cfg["save_video"]

    def one(case: str) -> dict:
        task, ep = map(int, case.split("/"))
        gym, video = bench.gyms[task], None
        if mode != "none":
            video = VideoRecorder(
                output_dir=out / job / f"task_{task:02d}", fps=30, record_mode=mode, caption=gym.task_description
            )
            video.start_episode(f"episode_{ep:03d}")
        r = rollout(
            gym,
            policy,
            seed=cfg["seed"] + ep,
            max_steps=bench.max_steps,
            frame_key=bench.frame_key,
            video_recorder=video,
            rollout_idx=ep,
        )
        success = bool(r["success"][0])
        if video is not None:
            video.finish_episode(success=success)
        return {"success": int(success), "steps": int(r["episode_length"]), "chunks": chunk_log.pop(case)}

    def run(cases: list[str]):
        for case in cases:
            yield case, one(case)

    return run
