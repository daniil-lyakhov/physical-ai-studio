#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Quantize Pi0.5 with several configs, benchmark them on LIBERO in rounds, stop once stat_comparison.rank decides.

Each ``[[run]]`` in the TOML names a method (module ``pi05_<method>_libero``, its ``quantize(policy, **params)``
gets the remaining keys; no method = FP baseline). ``export_ir = true`` also exports the quantized policy to
OpenVINO IR (``out_dir/<job>/openvino/``, best effort, once) before evaluating.

Every job is a worker subprocess pinned to one GPU from ``gpus``: fresh GPU memory, and QuantVLA / Omega-QVLA can
share a sweep despite both shipping a ``gr00t`` package. A worker loads and quantizes once, then evaluates the case
batches the coordinator sends over stdin, appending one line per case to ``out_dir/<job>.jsonl`` (log:
``<job>.log``). Cases (LIBERO scene ``task/episode``, up to ``num_episodes`` per task) run in one fixed shuffled
order (``out_dir/order.json``). After every ``round_size`` cases the coordinator ranks all runs (anytime-valid, so
looking after every round is fine) and retires runs whose pairs are all decided; it stops when every pair is
decided or the cases are used up. With more active jobs than GPUs, workers run in waves and requantize per round.
Rerunning resumes from the .jsonl files.

The first line a worker writes to its .jsonl is a fingerprint: a hash of the action chunk for a fixed synthetic
observation and noise. Quantization is seeded identically in every process, so a resumed worker should reproduce
it; the final table flags runs where it changed (GPU nondeterminism or a nondeterministic method).

Runs are paired as tightly as possible: same LIBERO seed/init state per episode, and the flow-matching start noise
of chunk k in episode (task, ep) is read from ``out_dir/noise.pt`` (drawn once, shared by all runs) instead of the
global RNG. Kernels run in deterministic mode. Every case line holds a hash per predicted chunk, so identical runs
should match bitwise and two methods show the first chunk where they diverge.

``benchmark = "libero_max"`` runs LIBERO-MAX (https://liberomax.github.io) instead: every manifest case is a
Base (control) / Dynamic (intervention) rollout pair, as in LIBERO-MAX's ``scripts/run_*_persistent_shard.py``.
LIBERO-Plus and LIBERO-PRO cases need different ``libero`` sources, so each run becomes two jobs
``<name>.plus`` / ``<name>.pro``. Case traces land in ``out_dir/<name>.<source>/cases/<case_id>/`` (score them with
LIBERO-MAX's ``aggregate_cosmos_benchmark.py``), noise of the query at policy step t is seeded with
``policy_seed + t`` (same in both arms and all runs), and runs are ranked on the Dynamic outcomes. Cases that
error in any run are left out of the ranking for all runs. See pi05_quant_rank.toml::

    env/bin/python pi05_quant_rank.py pi05_quant_rank.toml             # sweep + rank
    env/bin/python pi05_quant_rank.py pi05_quant_rank.toml <job_name>  # one worker, cases from stdin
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
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stat_comparison import rank

DEFAULTS = {
    "checkpoint": "lerobot/pi05_libero_finetuned_v044",
    "task_suite": "libero_10",
    "num_episodes": 10,  # budget: episodes per task
    "round_size": 20,  # cases per round; ranking and retiring happen between rounds
    "seed": 42,
    "alpha": 0.1,
    "device": None,  # None: cuda -> xpu -> cpu; keep it unindexed, runs are pinned via `gpus`
    "gpus": [0],  # physical GPU ids, one worker per GPU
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
N_TASKS = {"libero_spatial": 10, "libero_object": 10, "libero_goal": 10, "libero_10": 10, "libero_90": 90}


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
    feed_noise(policy, bench, cfg["seed"], out / "noise.pt", chunk_log)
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


def libero_max_runner(policy, cfg: dict, case_root: Path):
    """``run(case_id)``: paired Base/Dynamic rollouts of one LIBERO-MAX case, traces under ``case_root/<case_id>/``."""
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
    cases = {x["case_id"]: x for x in load_manifest(Path(cfg["libero_max_root"]) / cfg["manifest"])["cases"]}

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

    suite_cache = {}

    def run(cid: str) -> dict:
        case = cases[cid]
        case_dir = case_root / cid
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
    log = [{"fingerprint": fingerprint(policy)}]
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

    run_case = libero_runner(policy, cfg, out, job) if source is None else libero_max_runner(policy, cfg, out / job / "cases")
    for line in sys.stdin:
        for case in json.loads(line):
            rec = {"case": case} | run_case(case)
            print(f"[{job}] {case}: {rec.get('success', rec.get('error'))}", flush=True)
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        reply.write("done\n")


def read_jsonl(path: Path) -> tuple[dict, list]:
    """(case -> record, other lines: fingerprints and export status) of a job's .jsonl."""
    recs, meta = {}, []
    if path.exists():
        for line in path.read_text().splitlines():
            x = json.loads(line)
            if "case" in x:
                recs[x["case"]] = x
            else:
                meta.append(x)
    return recs, meta


def case_order(cfg: dict, out: Path, is_max: bool) -> list[list]:
    """``[[case, source], ...]`` in this sweep's fixed shuffled order, checked against ``out/order.json``."""
    if is_max:
        manifest = json.loads((Path(cfg["libero_max_root"]) / cfg["manifest"]).read_text())
        cases = []
        for source in SOURCES:
            group = [
                x["case_id"]
                for x in manifest["cases"]
                if (x.get("substrate_variant", {}).get("benchmark") == "LIBERO-PRO") == (source == "pro")
            ]
            cases += [[c, source] for c in group[: cfg.get("max_cases")]]
    else:
        cases = [[f"{t}/{e}", None] for t in range(N_TASKS[cfg["task_suite"]]) for e in range(cfg["num_episodes"])]
    random.Random(cfg["seed"]).shuffle(cases)
    path = out / "order.json"
    if path.exists() and json.loads(path.read_text()) != cases:
        msg = f"{path} is from a different benchmark/task_suite/num_episodes/seed; use a new out_dir"
        raise ValueError(msg)
    path.write_text(json.dumps(cases))
    return cases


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


def main() -> None:
    cfg = DEFAULTS | tomllib.loads(Path(sys.argv[1]).read_text())
    out = Path(cfg["out_dir"])
    runs = {r["name"]: r for r in cfg["run"]}
    is_max = cfg["benchmark"] == "libero_max"
    jobs = {n: [f"{n}.{s}" for s in SOURCES] if is_max else [n] for n in runs}
    if len(sys.argv) > 2:
        job = sys.argv[2]
        name, _, source = job.rpartition(".") if is_max else (job, "", None)
        serve(runs[name], cfg, out, job, source)
        return

    out.mkdir(parents=True, exist_ok=True)
    order = case_order(cfg, out, is_max)
    keys, source_of = [c for c, _ in order], dict(order)
    gpus = queue.Queue()
    for g in cfg["gpus"]:
        gpus.put(g)
    workers: dict[str, Worker] = {}
    active, failed, retired = set(runs), set(), set()

    def job_source(job: str) -> str | None:
        return job.rpartition(".")[2] if is_max else None

    def close(job: str) -> None:
        if (w := workers.pop(job, None)) is not None:
            w.close()

    def step(job: str, cases: list[str], keep: bool) -> bool:
        if job not in workers:
            workers[job] = Worker(job, out, gpus, job_env(cfg, job_source(job)) if is_max else {})
        ok = workers[job].evaluate(cases)
        if not (ok and keep):
            close(job)
        return ok

    def collect() -> tuple[dict, int]:
        """Records per run over the longest prefix of ``keys`` it has; cases that errored anywhere are skipped."""
        recs = {
            n: {c: r for j in jobs[n] for c, r in read_jsonl(out / f"{j}.jsonl")[0].items()}
            for n in runs
            if n not in failed
        }
        bad = {c for r in recs.values() for c, x in r.items() if "error" in x}
        seq = [c for c in keys if c not in bad]
        prefix = {n: next((i for i, c in enumerate(seq) if c not in r), len(seq)) for n, r in recs.items()}
        return {n: [r[c] for c in seq[: prefix[n]]] for n, r in recs.items()}, len(bad)

    upto = 0
    try:
        while active and upto < len(keys):
            upto = min(upto + cfg["round_size"], len(keys))
            todo = {}
            for name in active:
                for job in jobs[name]:
                    done = read_jsonl(out / f"{job}.jsonl")[0]
                    cases = [c for c in keys[:upto] if source_of[c] == job_source(job) and c not in done]
                    if cases:
                        todo[job] = cases
            # Workers keep their quantized model between rounds only if every active job has its own GPU.
            keep = sum(len(jobs[n]) for n in active) <= len(cfg["gpus"])
            with ThreadPoolExecutor(max(len(todo), 1)) as pool:
                ok = dict(zip(todo, pool.map(step, todo, todo.values(), [keep] * len(todo)), strict=True))
            for job in [j for j, good in ok.items() if not good]:
                name = job.rpartition(".")[0] if is_max else job
                print(f"[{job}] FAILED, see its log; {name} is left out of the ranking", flush=True)
                failed.add(name)
                active.discard(name)
                for j in jobs[name]:
                    close(j)
            outcomes = {n: [x["success"] for x in r] for n, r in collect()[0].items()}
            claims = rank(outcomes, cfg["alpha"])
            for name in sorted(active):
                if all((name, m) in claims or (m, name) in claims for m in outcomes if m != name):
                    active.discard(name)
                    retired.add(name)
                    for j in jobs[name]:
                        close(j)
                    print(f"[{name}] all pairs decided after {len(outcomes[name])} cases, retired", flush=True)
            print(f"round {upto}/{len(keys)}: {len(claims)} claims, active {sorted(active)}", flush=True)
    finally:
        for job in list(workers):
            close(job)

    recs, n_bad = collect()
    outcomes = {n: [x["success"] for x in r] for n, r in recs.items()}
    claims = rank(outcomes, cfg["alpha"])
    wins = Counter(a for a, _ in claims)

    def pct(xs: list) -> float:
        return 100 * sum(xs) / max(len(xs), 1)

    reason = "all pairs decided" if not active else f"all {len(keys)} cases used, some pairs undecided"
    print(f"\nStopped: {reason}." + (f" {n_bad} cases errored in some run and are left out." if n_bad else ""))
    if is_max:
        print("LIBERO-MAX: success % / ranking = Dynamic")
    print(f"\n{'run':<30} {'cases':>5}{'  base %' if is_max else ''} {'success %':>9} {'wins':>5}  notes")
    for name in sorted(outcomes, key=lambda n: (wins[n], pct(outcomes[n])), reverse=True):
        meta = [m for j in jobs[name] for m in read_jsonl(out / f"{j}.jsonl")[1]]
        notes = ["retired"] if name in retired else []
        if len({m["fingerprint"] for m in meta if "fingerprint" in m}) > 1:
            notes.append("fingerprint changed between workers")
        if export := [m["export"] for m in meta if "export" in m]:
            notes.append(f"IR: {export[-1]}")
        b = f" {pct([x['base'] for x in recs[name]]):>7.1f}" if is_max else ""
        print(f"{name:<30} {len(outcomes[name]):>5}{b} {pct(outcomes[name]):>9.1f} {wins[name]:>5}  {', '.join(notes)}")
    if failed:
        print(f"\nFailed (see logs): {', '.join(sorted(failed))}")
    print(f"\nSignificant at FWER <= {cfg['alpha']} (unlisted pairs are ties):")
    for a, b in sorted(claims):
        print(f"  {a} > {b}")


if __name__ == "__main__":
    main()
