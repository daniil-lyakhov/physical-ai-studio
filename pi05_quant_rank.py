#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Find out which Pi0.5 quantization method works best on LIBERO, using as few rollouts as possible.

Usage::

    env/bin/python pi05_quant_rank.py pi05_quant_rank.toml

What it does:

1. Every ``[[run]]`` in the TOML is one model to test: ``method = "nncf_wc"`` calls
   ``pi05_nncf_wc_libero.quantize(policy, **other_keys)``; no ``method`` means the FP baseline.
2. All runs play the same LIBERO episodes in the same random order, ``round_size`` episodes per round.
3. After each round the judge (judge.py) compares the runs. A run stops early once it is clearly
   better or worse than every other run. The sweep ends when all is decided or the episodes run out.
4. A table with success rates and the significant "a > b" results is printed.

Output, in ``out_dir``:

- ``<run>.jsonl``: one line per episode (see ``SweepLog``). ``<run>.log``: the run's console output.
- ``order.json``: the episode order. ``<run>/``: videos, and the OpenVINO IR if ``export_ir = true``.

Rerun the same command to resume after a crash. To get more evidence, raise ``num_episodes`` or add
``[[run]]`` blocks and rerun: only the missing episodes are played.

Fair comparison: every run sees the same scenes and the same random noise, so differences come from the model,
not from luck. The table warns if a run did not reproduce the same quantized model after a restart.

``benchmark = "libero_max"`` uses LIBERO-MAX (https://liberomax.github.io) instead: each case is played twice,
without (Base) and with (Dynamic) a scene change, and runs are ranked on Dynamic.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
import queue
import random
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import calibration
from judge import Judge

DEFAULTS = {
    "checkpoint": "lerobot/pi05_libero_finetuned_v044",
    "task_suite": "libero_10",
    "num_episodes": 50,  # budget: episodes per task (LIBERO has 50 init states; more reuse them with new noise)
    "round_size": 20,  # cases per round; ranking and retiring happen between rounds
    "seed": 42,
    "alpha": 0.1,
    "device": None,  # None: cuda -> xpu -> cpu; keep it unindexed, runs are pinned via `gpus`
    "gpus": [0],  # physical GPU ids, one worker per GPU
    "out_dir": "pi05_quant_rank",
    # which rollouts get a video: all | successes | failures | none. libero: out_dir/<name>/,
    # libero_max: out_dir/<name>.<source>/cases/<case_id>/<arm>/video.mp4 (agentview | wrist)
    "save_video": "all",
    "benchmark": "libero",  # or "libero_max"
    # libero_max only: a LIBERO-MAX checkout with .deps/ prepared per its docs/RUNTIME_INTEGRATION.md
    "libero_max_root": "../LIBERO-MAX",
    "manifest": "benchmark/lite/libero_max_lite.json",  # relative to libero_max_root; max8000/libero_max_8000.json
    # Calibration frames: FP Base rollouts of this manifest's cases whose (suite, task, init state) is not in `manifest`
    "calib_manifest": "benchmark/max8000/libero_max_8000.json",
    "sources": ["plus", "pro"],  # libero_max: source groups to play (and calibrate on); one worker per run and source
    "query_interval": 5,  # actions executed per query, LIBERO-MAX's pi0.5 (openpi) setting
    # "max_cases": 2,  # per source, for smoke tests
}

# LIBERO-MAX source group -> (checkout, LIBERO config dir) under libero_max_root/.deps
SOURCES = {"plus": ("LIBERO-plus", "libero-plus-config"), "pro": ("LIBERO-PRO", "libero-pro-config")}
ARMS = ("control", "intervention")  # Base, Dynamic
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}  # LIBERO-MAX's
N_TASKS = {"libero_spatial": 10, "libero_object": 10, "libero_goal": 10, "libero_10": 10, "libero_90": 90}
CALIB = "_calib"  # job name prefix of the LIBERO-MAX calibration rollouts


def case_source(case: dict) -> str:
    """LIBERO-MAX case -> SOURCES key."""
    return "pro" if case.get("substrate_variant", {}).get("benchmark") == "LIBERO-PRO" else "plus"


def feed_noise(policy, bench, seed: int, log: dict) -> None:
    """Give episode (task, ep) start noise seeded by (seed, task, ep), whatever the budget, and log action hashes."""
    import torch

    from physicalai.data.constants import NOISE

    c = policy.config
    shape = (math.ceil(bench.max_steps / c.n_action_steps), 1, c.chunk_size, c.max_action_dim)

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


def fingerprint(policy) -> str:
    """Hash of the action chunk for a fixed synthetic observation and noise: same quantized model, same hash."""
    import torch

    from physicalai.data import Observation
    from physicalai.data.constants import NOISE

    c, gen = policy.config, torch.Generator().manual_seed(0)
    obs = Observation(
        images={cam: torch.rand((1, 3, 256, 256), generator=gen) for cam in ("image", "image2")},
        state=torch.rand((1, 8), generator=gen),
        task=["put both the alphabet soup and the tomato sauce in the basket"],
    )
    noise = torch.randn((1, c.chunk_size, c.max_action_dim), generator=gen).to(policy.device)
    patched = "predict_action_chunk" in vars(policy.model)  # e.g. NNCF's hook wrapper
    predict = policy.model.predict_action_chunk
    policy.model.predict_action_chunk = lambda batch: predict({**batch, NOISE: noise})
    try:
        with torch.inference_mode():
            actions = policy.predict_action_chunk(obs.to(policy.device))
    finally:
        if patched:
            policy.model.predict_action_chunk = predict
        else:
            del policy.model.predict_action_chunk
    return hashlib.sha1(actions.float().cpu().numpy().tobytes()).hexdigest()[:12]


def libero_runner(policy, cfg: dict, out: Path, job: str):
    """``run(case)`` for LIBERO case ``"task/ep"``: the rollout ``LiberoBenchmark.evaluate`` does for that episode."""
    from physicalai.benchmark.gyms import LiberoBenchmark, VideoRecorder
    from physicalai.eval.rollout import rollout

    bench = LiberoBenchmark(task_suite=cfg["task_suite"], num_episodes=cfg["num_episodes"], seed=cfg["seed"])
    chunk_log = {}
    feed_noise(policy, bench, cfg["seed"], chunk_log)
    mode = cfg["save_video"]

    def run(case: str) -> dict:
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

    return run


def libero_max_runner(policy, cfg: dict, case_root: Path, calib_dir: Path | None = None):
    """``run(case_id)``: paired Base/Dynamic rollouts of one LIBERO-MAX case, traces under ``case_root/<case_id>/``.

    With ``calib_dir``: one Base rollout instead, saving a random query's observation to ``calib_dir/<case_id>.pt``.
    """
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
    root = Path(cfg["libero_max_root"])
    cases = {x["case_id"]: x for m in (cfg["calib_manifest"], cfg["manifest"]) for x in load_manifest(root / m)["cases"]}

    noise = {}
    predict = policy.model.predict_action_chunk  # after quantize(), like feed_noise
    policy.model.predict_action_chunk = lambda batch: predict({**batch, NOISE: noise["x"]})
    # Same obs formatting as LiberoBenchmark (180 deg flip, 8-d state) without owning a LiberoGym env.
    fmt = SimpleNamespace(
        camera_names=list(LiberoGym.CAMERA_NAME_MAPPING),
        obs_type="pixels_agent_pos",
        CAMERA_NAME_MAPPING=LiberoGym.CAMERA_NAME_MAPPING,
    )

    def to_obs(raw_obs: dict, instruction: str):
        fmt.task_description = instruction
        return LiberoGym.to_observation(fmt, LiberoGym._format_raw_obs(fmt, raw_obs))

    def query(raw_obs: dict, instruction: str, seed: int) -> np.ndarray:
        obs = to_obs(raw_obs, instruction)
        gen = torch.Generator().manual_seed(seed)
        noise["x"] = torch.randn((1, c.chunk_size, c.max_action_dim), generator=gen).to(policy.device)
        return policy.predict_action_chunk(obs)[0, :q].float().cpu().numpy()

    def reseed(value: int) -> None:
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)

    def rollout(
        case: dict, task, init_state, arm: str, trace: Path, control: dict | None, pick: random.Random | None = None
    ) -> dict:
        """Trace row of one arm; with ``pick``: the observation of a ``pick``-chosen query instead."""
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
        success, frames, video, seen = False, [], "none" if pick else cfg["save_video"], []
        try:
            w.reset()
            obs = w.set_init_state(init_state)
            for _ in range(w.warmup_steps):
                obs, *_ = w.step(LiberoGym._get_dummy_action())
            plan = collections.deque()
            for _ in range(max_steps):
                if not plan:
                    step, instruction = w.total_env_steps - w.warmup_steps, w.runtime.current_instruction
                    if pick:
                        seen.append((obs, instruction))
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
            if pick:
                return to_obs(*pick.choice(seen))
            outcome = w.record_outcome(success)
            if frames and video in {"all", "successes" if success else "failures"}:
                iio.imwrite(trace.with_name("video.mp4"), frames, fps=20, codec="h264")  # LIBERO runs at 20 Hz
            return outcome
        finally:
            env.close()

    suite_cache = {}

    def run(cid: str) -> dict:
        case = cases[cid]
        case_dir = case_root / cid
        if calib_dir is not None:  # errors stop the worker: every picked case needs its frame
            task, init_states = load_case_task(case, benchmark, suite_cache)
            case_dir.mkdir(parents=True, exist_ok=True)
            pick = random.Random(f"{calibration.SEED}-{cid}")
            obs = rollout(case, task, init_states[case["init_state_index"]], "control", case_dir / "trace.jsonl", None, pick)
            torch.save({"images": obs.images, "state": obs.state, "task": obs.task}, calib_dir / f"{cid}.pt")
            return {}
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
        except Exception as exc:  # keep going like LIBERO-MAX's runners; the case is left out of the ranking
            case_dir.mkdir(parents=True, exist_ok=True)
            status = {"case_id": cid, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            (case_dir / "status.json").write_text(json.dumps(status, indent=2))
            (case_dir / "FAILED").touch()
            return {"error": status["error"]}
        return {
            "success": int(rows["intervention"]["success"]),
            "base": int(rows["control"]["success"]),
            "chunks": {arm: [x["action_chunk_sha256"][:12] for x in rows[arm]["policy_queries"]] for arm in ARMS},
        }

    return run


def serve(run: dict, cfg: dict, out: Path, job: str, source: str | None) -> None:
    """Worker: load and quantize once, then evaluate the case batches read from stdin (a JSON list per line)."""
    reply = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # every print (also the methods') goes to the log; the original stdout is the reply channel
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before the first cuBLAS call
    import numpy as np
    import torch

    from physicalai.policies.pi05 import Pi05

    params = {k: v for k, v in run.items() if k not in {"name", "method", "export_ir"}}
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(f"[{job}] {cfg['checkpoint']} on {device} (GPU {gpu}), method={run.get('method')} {params}", flush=True)
    torch.manual_seed(cfg["seed"])
    policy = Pi05(pretrained_name_or_path=cfg["checkpoint"])
    policy.to(device)
    policy.eval()
    # Same RNG state entering quantize() in every process, whatever loading consumed.
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if "method" in run:
        importlib.import_module(f"pi05_{run['method']}_libero").quantize(policy, **params)

    path = out / f"{job}.jsonl"
    log = [{"run": run, "fingerprint": fingerprint(policy)}]
    ir = out / job / "openvino"
    if run.get("export_ir") and not (ir / "manifest.json").exists():
        try:  # before the runners patch the model
            policy.export(ir, backend="openvino")
            log.append({"export": "ok"})
        except Exception as exc:  # best effort: not every method converts yet
            log.append({"export": f"{type(exc).__name__}: {exc}"})
            print(f"[{job}] OpenVINO export failed: {exc}", flush=True)
    with path.open("a") as f:
        f.writelines(json.dumps(x) + "\n" for x in log)

    if source is None:
        run_case = libero_runner(policy, cfg, out, job)
    else:
        calib_dir = Path(os.environ["PAI_CALIB_DIR"]) if job.startswith(CALIB) else None
        run_case = libero_max_runner(policy, cfg, out / job / "cases", calib_dir)
    for line in sys.stdin:
        for case in json.loads(line):
            rec = {"case": case} | run_case(case)
            print(f"[{job}] {case}: {rec.get('success', rec.get('error'))}", flush=True)
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        reply.write("done\n")


def case_order(cfg: dict, out: Path, is_max: bool) -> list[list]:
    """``[[case, source], ...]`` in this sweep's shuffled order; cases new to ``out/order.json`` go to the end."""
    if is_max:
        manifest = json.loads((Path(cfg["libero_max_root"]) / cfg["manifest"]).read_text())
        cases = []
        for source in cfg["sources"]:
            group = [x["case_id"] for x in manifest["cases"] if case_source(x) == source]
            cases += [[c, source] for c in group[: cfg.get("max_cases")]]
    else:
        cases = [[f"{t}/{e}", None] for t in range(N_TASKS[cfg["task_suite"]]) for e in range(cfg["num_episodes"])]
    # Everything that changes what a case means; budget, runs, gpus, alpha may change between invocations.
    sweep = {k: cfg[k] for k in ("checkpoint", "task_suite", "seed", "benchmark", "manifest", "query_interval")}
    sweep["calibration"] = calibration.tag()  # quantized models change with it
    path = out / "order.json"
    old = json.loads(path.read_text()) if path.exists() else {"sweep": sweep, "cases": []}
    if old["sweep"] != sweep:
        msg = f"{path} is from another sweep ({old['sweep']}); use a new out_dir"
        raise ValueError(msg)
    want, had = {tuple(c) for c in cases}, {tuple(c) for c in old["cases"]}
    new = [c for c in cases if tuple(c) not in had]
    random.Random(cfg["seed"]).shuffle(new)
    path.write_text(json.dumps({"sweep": sweep, "cases": old["cases"] + new}))
    return [c for c in old["cases"] if tuple(c) in want] + new


def max_calibration(cfg: dict, out: Path, env_of: Callable[[Job], dict]) -> None:
    """Point ``calibration.frames()`` (``PAI_CALIB_DIR``, inherited by the workers) at frames from held-out LIBERO-MAX
    cases; roll out the missing ones with the FP model, spread over the GPUs."""
    root = Path(cfg["libero_max_root"])
    seen = {
        (x["task_suite_name"], x["task_index"], x["init_state_index"])
        for x in json.loads((root / cfg["manifest"]).read_text())["cases"]
    }
    pool = [
        x
        for x in json.loads((root / cfg["calib_manifest"]).read_text())["cases"]
        if (x["task_suite_name"], x["task_index"], x["init_state_index"]) not in seen and case_source(x) in cfg["sources"]
    ]
    picked = [[x["case_id"], case_source(x)] for x in calibration.balanced(pool, lambda x: x["task_suite_name"])]
    key = json.dumps([cfg["checkpoint"], cfg["query_interval"], picked]).encode()
    calib_dir = Path(f"calib_libero_max_{hashlib.md5(key).hexdigest()[:8]}").resolve()  # noqa: S324
    os.environ["PAI_CALIB_DIR"] = str(calib_dir)
    calib_dir.mkdir(exist_ok=True)
    (calib_dir / "cases.json").write_text(json.dumps([c for c, _ in picked]))
    missing = [[c, s] for c, s in picked if not (calib_dir / f"{c}.pt").exists()]
    if not missing:
        return
    print(f"[calib] {len(missing)} FP LIBERO-MAX rollouts into {calib_dir}", flush=True)
    shards = len(cfg["gpus"])
    task_list = {}
    for i, (c, s) in enumerate(missing):
        task_list.setdefault(Job(f"{CALIB}{i % shards}", s), []).append(c)
    with GpuPool(cfg["gpus"], out, env_of) as pool:
        if failed := pool.run(task_list, active_jobs=len(task_list)):
            msg = f"calibration rollouts failed, see {[f'{out / j.name}.log' for j in failed]}; rerun to resume"
            raise RuntimeError(msg)


@dataclass(frozen=True)
class Job:
    """What one worker evaluates: a run's cases from one source (LIBERO: one job per run, LIBERO-MAX: plus + pro)."""

    run: str
    source: str | None = None

    @property
    def name(self) -> str:
        return f"{self.run}.{self.source}" if self.source else self.run


class Worker:
    """Subprocess serving one job; holds a GPU from ``gpus`` until closed."""

    def __init__(self, job: str, out: Path, gpus: queue.Queue, extra_env: dict) -> None:
        self.gpus, self.gpu = gpus, str(gpus.get())
        print(f"[{job}] started on GPU {self.gpu}, log {out / job}.log", flush=True)
        # Set before the child imports torch/robosuite (EGL render device also follows CUDA_VISIBLE_DEVICES).
        env = os.environ | {"CUDA_VISIBLE_DEVICES": self.gpu, "ZE_AFFINITY_MASK": self.gpu} | extra_env
        with (out / f"{job}.log").open("a") as log:
            self.proc = subprocess.Popen(
                [sys.executable, __file__, sys.argv[1], job],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
            )

    def evaluate(self, cases: list[str]) -> bool:
        """Run ``cases``; False if the worker died."""
        try:
            self.proc.stdin.write(json.dumps(cases) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            return False
        return self.proc.stdout.readline() == "done\n"

    def close(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self.proc.stdin.close()
        self.proc.wait()
        self.gpus.put(self.gpu)


class GpuPool:
    """Runs jobs on the GPUs, one worker per GPU.

    ``run(task_list)`` sends every job its cases and waits until all are done. If there are more jobs than GPUs, the extra
    jobs wait until a GPU is free.

    Loading and quantizing a model is slow, so a worker is kept for the next round when every active job has its own
    GPU. Otherwise it is stopped after its cases to free the GPU, and the next round starts (and quantizes) it again.
    """

    def __init__(self, gpus: list[int], out: Path, env_of: Callable[[Job], dict]) -> None:
        self.free, self.size, self.out, self.env_of = queue.Queue(), len(gpus), out, env_of
        for g in gpus:
            self.free.put(g)
        self.workers: dict[Job, Worker] = {}

    def run(self, task_list: dict[Job, list[str]], active_jobs: int) -> list[Job]:
        """Evaluate ``task_list``; return the jobs whose worker died."""
        keep = active_jobs <= self.size

        def one(job: Job, cases: list[str]) -> bool:
            if job not in self.workers:
                self.workers[job] = Worker(job.name, self.out, self.free, self.env_of(job))  # waits for a GPU
            ok = self.workers[job].evaluate(cases)
            if not (ok and keep):
                self.close([job])
            return ok

        with ThreadPoolExecutor(max(len(task_list), 1)) as pool:
            ok = list(pool.map(one, task_list, task_list.values()))
        return [job for job, good in zip(task_list, ok, strict=True) if not good]

    def close(self, jobs: Iterable[Job]) -> None:
        for job in jobs:
            if (w := self.workers.pop(job, None)) is not None:
                w.close()

    def __enter__(self) -> GpuPool:
        return self

    def __exit__(self, *exc) -> None:
        self.close(list(self.workers))


class SweepLog:
    """The sweep's .jsonl files: which cases each job has done, and each run's results.

    One file per job, ``out/<job.name>.jsonl`` (LIBERO: ``a.jsonl``; LIBERO-MAX: ``a.plus.jsonl`` + ``a.pro.jsonl``).
    Workers only append to it. Every time a worker starts it writes header lines, then one line per case::

        {"run": {<[[run]] from the TOML>}, "fingerprint": "3f2a..."}   # header, every worker start
        {"export": "ok" | "<error>"}                                    # header, only with export_ir
        {"case": "3/17", "success": 1, "steps": 212, "chunks": ["ab12...", ...]}                  # LIBERO
        {"case": "<id>", "success": 0, "base": 1, "chunks": {"control": [...], "intervention": [...]}}  # LIBERO-MAX
        {"case": "<id>", "error": "<exception>"}                       # LIBERO-MAX case that crashed

    ``success`` is what the judge ranks on (Dynamic arm for LIBERO-MAX); ``chunks`` are hashes of the predicted
    action chunks, to compare runs bitwise. If a case shows up twice, the later line wins.
    """

    def __init__(self, out: Path, jobs: dict[str, list[Job]], source_of: dict[str, str | None]) -> None:
        self.out, self.jobs, self.source_of = out, jobs, source_of

    def _read(self, job: Job) -> tuple[dict, list]:
        """(case -> record, other lines: config, fingerprint, export status) of the job's .jsonl."""
        recs, meta = {}, []
        path = self.out / f"{job.name}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                x = json.loads(line)
                if "case" in x:
                    recs[x["case"]] = x
                else:
                    meta.append(x)
        return recs, meta

    def pending(self, job: Job, cases: list[str]) -> list[str]:
        """``cases`` from the job's source that are not in its .jsonl yet."""
        done = self._read(job)[0]
        return [c for c in cases if self.source_of[c] == job.source and c not in done]

    def records(self) -> dict[str, dict[str, dict]]:
        """run -> case -> record, all jobs of a run merged."""
        return {n: {c: r for j in js for c, r in self._read(j)[0].items()} for n, js in self.jobs.items()}

    def outcomes(self) -> dict[str, dict[str, int | None]]:
        """run -> case -> 1 | 0 | None (errored), the input of ``Judge.update``."""
        return {n: {c: r.get("success") for c, r in rs.items()} for n, rs in self.records().items()}

    def notes(self, run: str) -> list[str]:
        """Warnings for the report: fingerprint or config changed between workers, IR export status."""
        meta = [m for j in self.jobs[run] for m in self._read(j)[1]]
        notes = []
        if len({m["fingerprint"] for m in meta if "fingerprint" in m}) > 1:
            notes.append("fingerprint changed between workers")
        if len({json.dumps(m["run"], sort_keys=True) for m in meta if "run" in m}) > 1:
            notes.append("[[run]] config changed between workers")
        if export := [m["export"] for m in meta if "export" in m]:
            notes.append(f"IR: {export[-1]}")
        return notes


def main() -> None:
    cfg = DEFAULTS | tomllib.loads(Path(sys.argv[1]).read_text())
    out = Path(cfg["out_dir"])
    runs = {r["name"]: r for r in cfg["run"]}
    is_max = cfg["benchmark"] == "libero_max"
    jobs = {n: [Job(n, s) for s in cfg["sources"]] if is_max else [Job(n)] for n in runs}

    if len(sys.argv) > 2:  # worker process, started by Worker as: pi05_quant_rank.py <toml> <job name>
        name = sys.argv[2]
        job = next((j for js in jobs.values() for j in js if j.name == name), None) or Job(*name.split("."))  # CALIB
        serve(runs.get(job.run, {"name": job.run}), cfg, out, job.name, job.source)
        return

    out.mkdir(parents=True, exist_ok=True)
    env_of = lambda j: job_env(cfg, j.source) if j.source else {}  # noqa: E731
    if is_max:
        max_calibration(cfg, out, env_of)
    order = case_order(cfg, out, is_max)
    keys, source_of = [c for c, _ in order], dict(order)
    judge = Judge(runs, keys, cfg["alpha"], cfg["round_size"])
    sweep = SweepLog(out, jobs, source_of)

    with GpuPool(cfg["gpus"], out, env_of) as pool:
        while cases := judge.next_round():
            active_jobs = [j for r in judge.active for j in jobs[r]]
            task_list = {}
            for job in active_jobs:
                if pending := sweep.pending(job, cases):  # empty when resumed: nothing to start
                    task_list[job] = pending
            for failed_job in pool.run(task_list, active_jobs=len(active_jobs)):
                print(f"[{failed_job.name}] FAILED, see its log; {failed_job.run} is left out of the ranking", flush=True)
                judge.drop(failed_job.run)
                pool.close(jobs[failed_job.run])
            for retired_job in judge.update(sweep.outcomes()):
                pool.close(jobs[retired_job])
                print(f"[{retired_job}] all pairs decided after {len(judge.cases[retired_job])} cases, retired", flush=True)
            print(f"round {judge.upto}/{len(keys)}: {len(judge.claims)} claims, active {sorted(judge.active)}", flush=True)

    judge.update(sweep.outcomes())
    extra = {}
    if is_max:
        print("\nLIBERO-MAX: success % / ranking = Dynamic")
        recs = sweep.records()
        base = {n: [recs[n][c]["base"] for c in cs] for n, cs in judge.cases.items()}
        extra["base %"] = {n: 100 * sum(b) / max(len(b), 1) for n, b in base.items()}
    judge.report({n: sweep.notes(n) for n in judge.cases}, extra)


if __name__ == "__main__":
    main()
