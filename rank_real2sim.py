# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""``benchmark = "real2sim"`` for pi05_quant_rank.py: the real2sim kit's MuJoCo bucket-sort eval (real2sim/eval.sh).

A case is a held-out seed from 900001. Each worker serves its model over HTTP (real2sim_server.py) to
``sims_per_gpu`` sim processes. Videos and kit logs: out_dir/<name>/real2sim/<seed0>_<n>/.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

DEFAULTS = {
    "checkpoint": "iMaxxgx/pi05-bucket-sort-runs/s26c/step16000.ckpt",  # SPS model: 48/60 on seeds 900001-060
    "num_episodes": 100,  # number of seeds
    "real2sim_root": "real2sim",
    "sims_per_gpu": 5,  # sim processes per worker, all served by its one model
    "light": "r24",  # r24 | heldout_backleft | heldout_dim | heldout_backleft_dim
}
PROBE = (("overview", "gripper"), 7, "put the red cube in the blue bucket")
CALIBRATION = "bucket_sort"  # frames of the model's training mix (calibration.BucketSort)
SHUFFLE = False  # each seed is already a random scene; unshuffled, a round's seeds are one contiguous eval.sh range
SEED0 = 900001  # the kit's held-out eval seeds; never record training data with them


def sources(cfg: dict) -> list[str | None]:
    return [None]


def cases(cfg: dict) -> list[list]:
    return [[str(SEED0 + i), None] for i in range(cfg["num_episodes"])]


def identity(cfg: dict) -> dict:
    return {"light": cfg["light"]}


def job_env(cfg: dict, source: str | None) -> dict:
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}  # GPU ids as the kit's env.sh counts them


def prepare() -> None:
    pass


def report_extra(records: dict, cases: dict) -> dict:
    return {}


def runner(policy, cfg: dict, out: Path, job: str, source: str | None):
    """``run(cases)`` -> (seed, record) pairs: real2sim/eval.sh on the seeds, against this worker's model over HTTP."""
    import real2sim_server

    root = Path(cfg["real2sim_root"]).resolve()
    if not (root / ".venv-sim" / "bin" / "python").exists():  # else every seed ends as "no result"
        msg = f"{root}/.venv-sim/bin/python not found (a dangling link?): run bash {root}/setup.sh"
        raise FileNotFoundError(msg)
    _, url = real2sim_server.serve(policy, info={"ckpt": cfg["checkpoint"], "run": job})
    script = root / "eval.sh"
    env = os.environ | {
        "GPU": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),  # sims render on the worker's GPU
        "LIGHT": cfg["light"],
        "VIDEOS": str(int(cfg["save_video"] != "none")),  # eval_dash.py records every episode or none
        "LIVE_DIR": "",
        # urllib ignores CIDR entries like 127.0.0.0/8: without this the sims' requests go to an http_proxy
        "no_proxy": f"{os.environ.get('no_proxy', '')},127.0.0.1",
        "NO_PROXY": f"{os.environ.get('NO_PROXY', '')},127.0.0.1",
    }

    def run(cases: list[str]):
        seeds = sorted(map(int, cases))
        ranges = []  # (first seed, count): one eval.sh call per contiguous range
        for s in seeds:
            if ranges and ranges[-1][0] + ranges[-1][1] == s:
                ranges[-1][1] += 1
            else:
                ranges.append([s, 1])
        for s0, n in ranges:
            dest = out / job / "real2sim" / f"{s0}_{n}"
            shutil.rmtree(dest, ignore_errors=True)  # a retry: eval.sh merges every w*/results.jsonl it finds
            cmd = ["bash", str(script), str(dest), url, str(s0), str(n), str(min(cfg["sims_per_gpu"], n))]
            subprocess.run(cmd, env=env, check=False)
            path = dest / "results.jsonl"
            rows = {r["seed"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
            for s in range(s0, s0 + n):
                if (r := rows.get(s)) is None:
                    yield str(s), {"error": f"no result, see {dest}/w*.log"}
                else:
                    keep = ("outcome", "sim_s", "infer_ms")
                    rec = {"success": int(r["outcome"] == "success"), "n_chunks": r["chunks"]}
                    yield str(s), rec | {k: r[k] for k in keep}

    return run
