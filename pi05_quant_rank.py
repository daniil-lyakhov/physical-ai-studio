#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Quantize Pi0.5 with several configs, benchmark each on LIBERO, rank them with stat_comparison.rank.

Each ``[[run]]`` in the TOML names a method (module ``pi05_<method>_libero``, its ``quantize(policy, **params)``
gets the remaining keys; no method = FP baseline). Every run executes in its own subprocess pinned to one GPU from
``gpus`` (up to ``len(gpus)`` runs in parallel): fresh GPU memory, and QuantVLA / Omega-QVLA can share a sweep
despite both shipping a ``gr00t`` package. Results land in ``out_dir/<name>.json`` (log: ``<name>.log``) and are
reused on rerun, so a crashed sweep resumes.

Runs are paired as tightly as possible: same LIBERO seed/init state per episode, and the flow-matching start noise
of chunk k in episode (task, ep) is read from ``out_dir/noise.pt`` (drawn once, shared by all runs) instead of the
global RNG. Kernels run in deterministic mode. ``<name>.chunks.json`` holds a hash of every predicted chunk, so
identical runs should match bitwise and two methods show the first chunk where they diverge.

``benchmark = "libero_max"`` runs LIBERO-MAX (https://liberomax.github.io) instead: every manifest case is a
Base (control) / Dynamic (intervention) rollout pair, as in LIBERO-MAX's ``scripts/run_*_persistent_shard.py``.
LIBERO-Plus and LIBERO-PRO cases need different ``libero`` sources, so each run becomes two jobs
``<name>.plus`` / ``<name>.pro``. Case traces land in ``out_dir/<name>.<source>/cases/<case_id>/`` (score them with
LIBERO-MAX's ``aggregate_cosmos_benchmark.py``), noise of the query at policy step t is seeded with
``policy_seed + t`` (same in both arms and all runs), and runs are ranked on the Dynamic outcomes of shared cases.
See pi05_quant_rank.toml::

    env/bin/python pi05_quant_rank.py pi05_quant_rank.toml             # sweep + rank
    env/bin/python pi05_quant_rank.py pi05_quant_rank.toml <run_name>  # one run in this process (what workers do)
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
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
    # which rollouts get a video: all | successes | failures | none. libero: out_dir/<name>/,
    # libero_max: out_dir/<name>.<source>/cases/<case_id>/<arm>/video.mp4 (agentview | wrist)
    "save_video": "failures",
    "benchmark": "libero",  # or "libero_max"
    # libero_max only: a LIBERO-MAX checkout with .deps/ prepared per its docs/RUNTIME_INTEGRATION.md
    "libero_max_root": "../LIBERO-MAX",
    "manifest": "benchmark/lite/libero_max_lite.json",  # relative to libero_max_root; max8000/libero_max_8000.json
    "query_interval": 5,  # actions executed per query, LIBERO-MAX's pi0.5 (openpi) setting
    # "max_cases": 2,  # per source, for smoke tests
}

# LIBERO-MAX source group -> (checkout, LIBERO config dir) under libero_max_root/.deps
SOURCES = {"plus": ("LIBERO-plus", "libero-plus-config"), "pro": ("LIBERO-PRO", "libero-pro-config")}
ARMS = ("control", "intervention")  # Base, Dynamic
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}  # LIBERO-MAX's


def feed_noise(policy, bench, seed: int, path: Path, log: dict) -> None:
    """Give chunk k of episode (task, ep) the start noise ``bank[task, ep, k]`` and log a hash of its actions."""
    import torch
    from filelock import FileLock

    from physicalai.data.constants import NOISE

    c = policy.config
    chunks = math.ceil(bench.max_steps / c.n_action_steps)
    shape = (len(bench.gyms), bench.num_episodes, chunks, 1, c.chunk_size, c.max_action_dim)
    with FileLock(f"{path}.lock"):
        if not path.exists():
            torch.save(torch.randn(shape, generator=torch.Generator().manual_seed(seed)), path)
    bank = torch.load(path)
    if bank.shape != shape:
        msg = f"{path} has shape {tuple(bank.shape)}, this sweep needs {shape}; use a new out_dir"
        raise ValueError(msg)

    cur = {}
    for i, gym in enumerate(bench.gyms):

        def reset(*args, _i=i, _reset=gym.reset, episode_index=0, **kwargs):
            cur.update(task=_i, ep=episode_index, k=0)
            log[f"{_i}/{episode_index}"] = []
            return _reset(*args, episode_index=episode_index, **kwargs)

        gym.reset = reset

    predict = policy.model.predict_action_chunk  # after quantize(): wraps e.g. NNCF's hook wrapper

    def predict_with_noise(batch):
        actions = predict({**batch, NOISE: bank[cur["task"], cur["ep"], cur["k"]].to(policy.device)})
        cur["k"] += 1
        log[f"{cur['task']}/{cur['ep']}"].append(hashlib.sha1(actions.float().cpu().numpy().tobytes()).hexdigest()[:12])
        return actions

    policy.model.predict_action_chunk = predict_with_noise


def job_env(cfg: dict, source: str) -> dict:
    """Env making ``libero`` resolve to the LIBERO-MAX source checkout (set before the child starts)."""
    root = Path(cfg["libero_max_root"]).resolve()
    checkout, config = SOURCES[source]
    paths = [root / "scripts" / "libero_source_overlay", root / "src", root / "scripts"]
    return {
        "PYTHONPATH": os.pathsep.join([*map(str, paths), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
        "LIBERO_SOURCE_PACKAGE_ROOT": str(root / ".deps" / checkout / "libero"),
        "LIBERO_CONFIG_PATH": str(root / ".deps" / config),
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    }


def run_libero_max(policy, cfg: dict, path: Path, source: str) -> None:
    """Paired Base/Dynamic rollouts of one LIBERO-MAX source group; ``path`` gets {case_id: [base, dynamic]}."""
    import collections
    import random
    import traceback
    from types import SimpleNamespace

    import imageio.v3 as iio
    import numpy as np
    import torch

    if not hasattr(np, "float_"):
        np.float_ = np.float64  # LIBERO-Plus still uses the NumPy 1.x alias

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from libero_max.cosmos_integration import CosmosInterventionEnv
    from libero_max.env_factory import create_libero_env_with_retry
    from libero_max.manifest import load_manifest
    from libero_max.pro_runtime import wrap_case_env
    from libero_max.substrate import load_case_task
    from summarize_cosmos_paired_smoke import classify_persistent_pair

    from physicalai.data.constants import NOISE
    from physicalai.gyms.libero import LiberoGym

    q, c = cfg["query_interval"], policy.config
    if not 0 < q <= c.chunk_size:
        msg = f"query_interval must be in [1, {c.chunk_size}], got {q}"
        raise ValueError(msg)
    manifest = load_manifest(Path(cfg["libero_max_root"]) / cfg["manifest"])
    is_pro = source == "pro"
    cases = [
        x for x in manifest["cases"] if (x.get("substrate_variant", {}).get("benchmark") == "LIBERO-PRO") == is_pro
    ]
    cases = cases[: cfg.get("max_cases")]

    noise = {}
    predict = policy.model.predict_action_chunk  # after quantize(), like feed_noise
    policy.model.predict_action_chunk = lambda batch: predict({**batch, NOISE: noise["x"]})
    # Same obs formatting as LiberoBenchmark (180 deg flip, 8-d state) without owning a LiberoGym env.
    fmt = SimpleNamespace(
        camera_names=list(LiberoGym.CAMERA_NAME_MAPPING),
        obs_type="pixels_agent_pos",
        CAMERA_NAME_MAPPING=LiberoGym.CAMERA_NAME_MAPPING,
    )

    def query(raw_obs: dict, instruction: str, seed: int) -> np.ndarray:
        fmt.task_description = instruction
        obs = LiberoGym.to_observation(fmt, LiberoGym._format_raw_obs(fmt, raw_obs))
        gen = torch.Generator().manual_seed(seed)
        noise["x"] = torch.randn((1, c.chunk_size, c.max_action_dim), generator=gen).to(policy.device)
        return policy.predict_action_chunk(obs)[0, :q].float().cpu().numpy()

    def reseed(value: int) -> None:
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)

    def rollout(case: dict, task, init_state, arm: str, trace: Path, control: dict | None) -> dict:
        seed, max_steps = int(case["policy_seed"]), MAX_STEPS[case["task_suite_name"]]
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env, description = create_libero_env_with_retry(
            lambda: (
                OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256),
                task.language,
            ),
            policy_seed=seed,
            reseed=reseed,
        )
        env = wrap_case_env(env, case)
        env.seed(seed)
        w = CosmosInterventionEnv(
            env=env,
            task_description=description,
            scenario=case["scenario"],
            arm=arm,
            trace_path=trace,
            original_task_index=case["task_index"],
            init_state_index=case["init_state_index"],
        )
        w.configure_episode(
            task_suite_name=case["task_suite_name"], policy_seed=seed, query_interval=q, max_policy_steps=max_steps
        )
        replay = {x["policy_step"]: x["actions"] for x in (control or {}).get("policy_queries", [])}
        success, frames, video = False, [], cfg["save_video"]
        try:
            w.reset()
            obs = w.set_init_state(init_state)
            for _ in range(w.warmup_steps):
                obs, *_ = w.step(LiberoGym._get_dummy_action())
            plan = collections.deque()
            for _ in range(max_steps):
                if not plan:
                    step, instruction = w.total_env_steps - w.warmup_steps, w.runtime.current_instruction
                    if replay and not w.runtime.applied:  # Dynamic replays Base exactly until the event
                        actions, src = np.asarray(replay[step], dtype=np.float32), "control_replay"
                    else:
                        actions, src = query(obs, instruction, seed + step), "model"
                    w.record_policy_query(actions, instruction=instruction, source=src)
                    plan.extend(actions)
                obs, _, done, _ = w.step(plan.popleft().tolist())
                if video != "none":  # rotated 180 deg like the policy input
                    frames.append(np.hstack([obs[k][::-1, ::-1] for k in LiberoGym.CAMERA_NAME_MAPPING]))
                if done:
                    success = True
                    break
            outcome = w.record_outcome(success)
            if frames and video in {"all", "successes" if success else "failures"}:
                iio.imwrite(trace.with_name("video.mp4"), frames, fps=20, codec="h264")  # LIBERO runs at 20 Hz
            return outcome
        finally:
            env.close()

    outcomes, chunk_log, suite_cache = {}, {}, {}
    for i, case in enumerate(cases, 1):
        cid = case["case_id"]
        case_dir = path.with_suffix("") / "cases" / cid
        traces = {arm: case_dir / arm / "trace.jsonl" for arm in ARMS}
        try:
            if (case_dir / "DONE").exists():
                rows = {arm: json.loads(t.read_text()) for arm, t in traces.items()}
            else:
                for stale in ("DONE", "FAILED", "paired_summary.json"):
                    (case_dir / stale).unlink(missing_ok=True)
                task, init_states = load_case_task(case, benchmark, suite_cache)
                rows = {}
                for arm in ARMS:
                    traces[arm].parent.mkdir(parents=True, exist_ok=True)
                    traces[arm].write_text("")
                    init_state = init_states[case["init_state_index"]]
                    rows[arm] = rollout(case, task, init_state, arm, traces[arm], rows.get("control"))
                summary, terminal = classify_persistent_pair(rows["control"], rows["intervention"])
                if summary is not None:
                    (case_dir / "paired_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
                (case_dir / "status.json").write_text(json.dumps({"case_id": cid, **(terminal or {})}, indent=2))
                (case_dir / "DONE").touch()
        except Exception as exc:  # keep going like LIBERO-MAX's runners; ranking uses cases all runs completed
            case_dir.mkdir(parents=True, exist_ok=True)
            status = {"case_id": cid, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            (case_dir / "status.json").write_text(json.dumps(status, indent=2))
            (case_dir / "FAILED").touch()
            print(f"[{i}/{len(cases)}] {cid} FAILED: {exc}", flush=True)
            continue
        outcomes[cid] = [bool(rows[arm]["success"]) for arm in ARMS]
        chunk_log[cid] = {arm: [x["action_chunk_sha256"][:12] for x in rows[arm]["policy_queries"]] for arm in ARMS}
        print(f"[{i}/{len(cases)}] {cid} base={outcomes[cid][0]} dynamic={outcomes[cid][1]}", flush=True)

    print(
        f"\n{source}: {len(outcomes)}/{len(cases)} cases, base {sum(o[0] for o in outcomes.values())}, "
        f"dynamic {sum(o[1] for o in outcomes.values())}",
        flush=True,
    )
    path.with_suffix(".chunks.json").write_text(json.dumps(chunk_log))
    path.write_text(json.dumps(outcomes))


def run_one(run: dict, cfg: dict, path: Path, source: str | None = None) -> None:
    """Child process: load, quantize, benchmark, save results JSON."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before the first cuBLAS call
    import torch

    from physicalai.benchmark.gyms import LiberoBenchmark
    from physicalai.policies.pi05 import Pi05

    params = {k: v for k, v in run.items() if k not in {"name", "method"}}
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(
        f"[{run['name']}] {cfg['checkpoint']} on {device} (GPU {gpu}), method={run.get('method')} {params}", flush=True
    )
    policy = Pi05(pretrained_name_or_path=cfg["checkpoint"])
    policy.to(device)
    policy.eval()
    if "method" in run:
        importlib.import_module(f"pi05_{run['method']}_libero").quantize(policy, **params)
    if source is not None:
        run_libero_max(policy, cfg, path, source)
        return
    bench = LiberoBenchmark(
        task_suite=cfg["task_suite"],
        num_episodes=cfg["num_episodes"],
        seed=cfg["seed"],
        video_dir=path.with_suffix(""),
        record_mode=cfg["save_video"],
    )
    chunk_log = {}
    feed_noise(policy, bench, cfg["seed"], path.parent / "noise.pt", chunk_log)
    results = bench.evaluate(policy)
    print("\n" + results.summary(), flush=True)
    path.with_suffix(".chunks.json").write_text(json.dumps(chunk_log))
    results.to_json(path)


def launch(name: str, out: Path, gpus: queue.Queue, extra_env: dict) -> int:
    """Run job ``name`` in a child process on the next free GPU; returns its exit code."""
    gpu = str(gpus.get())
    try:
        print(f"[{name}] started on GPU {gpu}, log {out / name}.log", flush=True)
        # Set before the child imports torch/robosuite (EGL render device also follows CUDA_VISIBLE_DEVICES).
        env = os.environ | {"CUDA_VISIBLE_DEVICES": gpu, "ZE_AFFINITY_MASK": gpu} | extra_env
        with (out / f"{name}.log").open("w") as log:
            code = subprocess.run(
                [sys.executable, __file__, sys.argv[1], name],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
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
    is_max = cfg["benchmark"] == "libero_max"
    jobs = [f"{n}.{s}" for n in runs for s in SOURCES] if is_max else list(runs)
    if len(sys.argv) > 2:
        job = sys.argv[2]
        name, _, source = job.rpartition(".") if is_max else (job, "", None)
        run_one(runs[name], cfg, out / f"{job}.json", source)
        return

    out.mkdir(parents=True, exist_ok=True)
    gpus = queue.Queue()
    for g in cfg["gpus"]:
        gpus.put(g)
    todo = [j for j in jobs if not (out / f"{j}.json").exists()]
    with ThreadPoolExecutor(len(cfg["gpus"])) as pool:
        list(pool.map(lambda j: launch(j, out, gpus, job_env(cfg, j.rpartition(".")[2]) if is_max else {}), todo))

    outcomes, rates, base = {}, {}, {}
    if is_max:
        pairs = {}  # run -> {case_id: [base, dynamic]} over both sources; runs with a failed job are left out
        for name in runs:
            if all((out / f"{name}.{s}.json").exists() for s in SOURCES):
                pairs[name] = {
                    k: v for s in SOURCES for k, v in json.loads((out / f"{name}.{s}.json").read_text()).items()
                }
        pairs = {n: p for n, p in pairs.items() if p}  # every case failed (see FAILED/status.json): drop, don't
        common = sorted(set.intersection(*map(set, pairs.values()))) if pairs else []  # empty the intersection
        for name, p in pairs.items():
            outcomes[name] = [int(p[cid][1]) for cid in common]
            rates[name] = 100 * sum(outcomes[name]) / max(len(common), 1)
            base[name] = 100 * sum(p[cid][0] for cid in common) / max(len(common), 1)
        print(f"\nLIBERO-MAX: {len(common)} cases completed by all runs; success % / ranking = Dynamic")
    else:
        for name in runs:
            if not (path := out / f"{name}.json").exists():
                continue  # failed, see its log
            results = BenchmarkResults.from_json(path)
            outcomes[name] = [int(ep["success"]) for t in results.task_results for ep in t.per_episode_data]
            rates[name] = results.overall_success_rate

    claims = rank(outcomes, cfg["alpha"])
    wins = Counter(a for a, _ in claims)
    print(f"\n{'run':<30}{'  base %' if is_max else ''} {'success %':>9} {'wins':>5}")
    for name in sorted(outcomes, key=lambda n: (wins[n], rates[n]), reverse=True):
        b = f" {base[name]:>7.1f}" if is_max else ""
        print(f"{name:<30}{b} {rates[name]:>9.1f} {wins[name]:>5}")
    print(f"\nSignificant at FWER <= {cfg['alpha']} (unlisted pairs are ties):")
    for a, b in sorted(claims):
        print(f"  {a} > {b}")


if __name__ == "__main__":
    main()
