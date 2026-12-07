#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Quantize Pi0.5 with several configs, benchmark each on LIBERO, rank them with stat_comparison.rank.

Each ``[[run]]`` in the TOML names a method (module ``pi05_<method>_libero``, its ``quantize(policy, **params)``
gets the remaining keys; no method = FP baseline). Every run executes in its own subprocess pinned to one GPU from
``gpus`` (up to ``len(gpus)`` runs in parallel): fresh GPU memory, and QuantVLA / Omega-QVLA can share a sweep
despite both shipping a ``gr00t`` package. Results land in ``out_dir/<name>.json`` (log: ``<name>.log``) and are
reused on rerun, so a crashed sweep resumes. See pi05_quant_rank.toml::

    env/bin/python pi05_quant_rank.py pi05_quant_rank.toml             # sweep + rank
    env/bin/python pi05_quant_rank.py pi05_quant_rank.toml <run_name>  # one run in this process (what workers do)
"""

from __future__ import annotations

import importlib
import os
import queue
import subprocess
import sys
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from physicalai.benchmark.gyms.results import BenchmarkResults
from stat_comparison import rank

DEFAULTS = {
    "checkpoint": "lerobot/pi05_libero_finetuned_v044",
    "task_suite": "libero_10",
    "num_episodes": 10,
    "seed": 42,
    "alpha": 0.1,
    "device": None,  # None: cuda -> xpu -> cpu; keep it unindexed, runs are pinned via `gpus`
    "gpus": [0],  # physical GPU ids, one run per GPU at a time
    "out_dir": "pi05_quant_rank",
}


def run_one(run: dict, cfg: dict, path: Path) -> None:
    """Child process: load, quantize, benchmark, save results JSON."""
    import torch

    from physicalai.benchmark.gyms import LiberoBenchmark
    from physicalai.policies.pi05 import Pi05

    params = {k: v for k, v in run.items() if k not in {"name", "method"}}
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(f"[{run['name']}] {cfg['checkpoint']} on {device} (GPU {gpu}), method={run.get('method')} {params}", flush=True)
    policy = Pi05(pretrained_name_or_path=cfg["checkpoint"])
    policy.to(device)
    policy.eval()
    if "method" in run:
        importlib.import_module(f"pi05_{run['method']}_libero").quantize(policy, **params)
    results = LiberoBenchmark(
        task_suite=cfg["task_suite"],
        num_episodes=cfg["num_episodes"],
        seed=cfg["seed"],
        video_dir=path.with_suffix(""),
    ).evaluate(policy)
    print("\n" + results.summary(), flush=True)
    results.to_json(path)


def launch(name: str, out: Path, gpus: queue.Queue) -> int:
    """Run ``name`` in a child process on the next free GPU; returns its exit code."""
    gpu = str(gpus.get())
    try:
        print(f"[{name}] started on GPU {gpu}, log {out / name}.log", flush=True)
        # Set before the child imports torch/robosuite (EGL render device also follows CUDA_VISIBLE_DEVICES).
        env = os.environ | {"CUDA_VISIBLE_DEVICES": gpu, "ZE_AFFINITY_MASK": gpu}
        with (out / f"{name}.log").open("w") as log:
            code = subprocess.run(
                [sys.executable, __file__, sys.argv[1], name], env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode
        print(f"[{name}] {'done' if code == 0 else f'FAILED (exit {code})'}", flush=True)
        return code
    finally:
        gpus.put(gpu)


def main() -> None:
    cfg = DEFAULTS | tomllib.loads(Path(sys.argv[1]).read_text())
    # ponytail: cached JSONs are not keyed by task_suite/num_episodes/seed; use a new out_dir when changing them.
    out = Path(cfg["out_dir"])
    runs = {r["name"]: r for r in cfg["run"]}
    if len(sys.argv) > 2:
        run_one(runs[sys.argv[2]], cfg, out / f"{sys.argv[2]}.json")
        return

    out.mkdir(parents=True, exist_ok=True)
    gpus = queue.Queue()
    for g in cfg["gpus"]:
        gpus.put(g)
    todo = [n for n in runs if not (out / f"{n}.json").exists()]
    with ThreadPoolExecutor(len(cfg["gpus"])) as pool:
        list(pool.map(lambda n: launch(n, out, gpus), todo))

    outcomes, rates = {}, {}
    for name in runs:
        if not (path := out / f"{name}.json").exists():
            continue  # failed, see its log
        results = BenchmarkResults.from_json(path)
        outcomes[name] = [int(ep["success"]) for t in results.task_results for ep in t.per_episode_data]
        rates[name] = results.overall_success_rate

    claims = rank(outcomes, cfg["alpha"])
    wins = Counter(a for a, _ in claims)
    print(f"\n{'run':<30} {'success %':>9} {'wins':>5}")
    for name in sorted(outcomes, key=lambda n: (wins[n], rates[n]), reverse=True):
        print(f"{name:<30} {rates[name]:>9.1f} {wins[name]:>5}")
    print(f"\nSignificant at FWER <= {cfg['alpha']} (unlisted pairs are ties):")
    for a, b in sorted(claims):
        print(f"  {a} > {b}")


if __name__ == "__main__":
    main()
