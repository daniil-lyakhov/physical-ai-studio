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

``benchmark`` picks the module ``rank_<benchmark>.py`` that defines what a case is and how it is played:
``libero`` (default), ``libero_max`` (LIBERO-MAX, ranked on the Dynamic arm), ``real2sim`` (the real2sim kit's
MuJoCo bucket-sort eval), ``so101`` (SO-101 Bench, Isaac Lab), ``robocasa`` (RoboCasa365, own venv). Each module defines:

- ``DEFAULTS``: its config keys. ``PROBE``: (cameras, state dim, task) of the fingerprint probe.
  ``CALIBRATION``: the calibration.SETS frame set the methods calibrate on. ``SHUFFLE``: shuffle new cases.
- ``sources(cfg)``: job sources per run ([None]: one job). ``cases(cfg)``: ``[[case, source], ...]``.
  ``identity(cfg)``: extra order.json keys that change what a case means. ``job_env(cfg, source)``: worker env.
- ``prepare()``: worker setup before the methods are imported. ``runner(policy, cfg, out, job, source)``:
  ``run(cases)`` yielding ``(case, record)``. ``report_extra(records, cases)``: extra report columns.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import calibration
from judge import Judge

DEFAULTS = {
    "benchmark": "libero",  # rank_<benchmark>.py: libero | libero_max | real2sim | so101 | robocasa; its DEFAULTS add its own keys
    "round_size": 20,  # cases per round; ranking and retiring happen between rounds
    "seed": 42,
    "alpha": 0.1,
    "correction": "holm",  # holm | ebh | none, see stat_comparison.py; holm gets stricter with every added run
    "vs": None,  # run name, e.g. "fp": only decide pairs with that run (fewer comparisons, looser bar)
    "device": None,  # None: cuda -> xpu -> cpu; keep it unindexed, runs are pinned via `gpus`
    "gpus": [0],  # physical GPU ids, one worker per GPU
    "out_dir": "pi05_quant_rank",
    # which rollouts get a video: all | successes | failures | none (where: see the benchmark module)
    "save_video": "all",
    # at most N workers load and quantize the model at once (host RAM peaks there); true: 1, false: no limit
    "sequential_load": False,
}


def benchmark_module(name: str):
    """The ``rank_<name>`` module (see the module docstring)."""
    return importlib.import_module(f"rank_{name}")


def load_config(path: str | Path) -> dict:
    """The TOML over its benchmark's DEFAULTS over DEFAULTS."""
    user = tomllib.loads(Path(path).read_text())
    return DEFAULTS | benchmark_module(user.get("benchmark", DEFAULTS["benchmark"])).DEFAULTS | user


def fingerprint(policy, benchmark: str = "libero") -> str:
    """Hash of the action chunk for a fixed synthetic observation and noise: same quantized model, same hash."""
    return hashlib.sha1(probe_actions(policy, benchmark).float().cpu().numpy().tobytes()).hexdigest()[:12]


def probe_actions(policy, benchmark: str = "libero"):
    """Action chunk for a fixed synthetic observation and noise."""
    import torch

    from physicalai.data import Observation
    from physicalai.data.constants import NOISE

    cams, state_dim, task = benchmark_module(benchmark).PROBE
    c, gen = policy.config, torch.Generator().manual_seed(0)
    obs = Observation(
        images={cam: torch.rand((1, 3, 256, 256), generator=gen) for cam in cams},
        state=torch.rand((1, state_dim), generator=gen),
        task=[task],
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
    return actions


def load_policy(cfg: dict):
    """FP Pi0.5 on the sweep's device, with the sweep's determinism settings."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before the first cuBLAS call
    import torch

    from physicalai.policies.pi05 import Pi05

    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(cfg["seed"])
    ckpt = cfg["checkpoint"]
    if ckpt.endswith(".ckpt"):  # Lightning checkpoint: a local path or "<org>/<repo>/<file in the HF repo>"
        if not Path(ckpt).exists():
            from huggingface_hub import hf_hub_download

            org, repo, file = ckpt.split("/", 2)
            ckpt = hf_hub_download(f"{org}/{repo}", file)
        policy = Pi05.load_from_checkpoint(ckpt, map_location="cpu")
    else:
        policy = Pi05(pretrained_name_or_path=ckpt, n_action_steps=cfg.get("n_action_steps", 50))  # 50: Pi05's default
    policy.to(device)
    policy.eval()
    return policy


def apply_method(policy, run: dict, cfg: dict) -> None:
    """``pi05_<method>_libero.quantize(policy, **other run keys)``, from the same RNG state in every process."""
    import numpy as np
    import torch

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if "method" in run:
        calibration.use(benchmark_module(cfg["benchmark"]).CALIBRATION)  # the frames, and the caches keyed by their tag
        params = {k: v for k, v in run.items() if k not in {"name", "method", "export_ir"}}
        importlib.import_module(f"pi05_{run['method']}_libero").quantize(policy, **params)


@contextlib.contextmanager
def stage(job: str, what: str):
    """Log the start and the duration of a worker stage."""
    t = time.monotonic()
    print(f"{time.strftime('%H:%M:%S')} [{job}] {what} ...", flush=True)
    yield
    print(f"{time.strftime('%H:%M:%S')} [{job}] {what}: done in {time.monotonic() - t:.0f} s", flush=True)


@contextlib.contextmanager
def load_slot(out: Path, slots: int, job: str):
    """Hold one of ``slots`` file locks ``out/.load<i>.lock`` (0: no limit); freed on close, also if the worker dies."""
    if not slots:
        yield
        return

    def take():
        for i in range(slots):
            f = (out / f".load{i}.lock").open("w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return f
            except BlockingIOError:
                f.close()
        return None

    with stage(job, f"waiting for a load slot ({slots} at once)"):
        while (lock := take()) is None:
            time.sleep(2)
    with lock:
        yield


def serve(run: dict, cfg: dict, out: Path, job: str, source: str | None) -> None:
    """Worker: load and quantize once, then evaluate the case batches read from stdin (a JSON list per line)."""
    # Die with the sweep: an orphan would keep its GPU and load slot while it loads/quantizes.
    # Not PR_SET_PDEATHSIG: that fires when the parent *thread* exits, i.e. at the end of every GpuPool.run round.
    parent = os.getppid()

    def watch_parent() -> None:
        while os.getppid() == parent:
            time.sleep(5)
        os._exit(1)

    threading.Thread(target=watch_parent, daemon=True).start()
    reply = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # every print (also the methods') goes to the log; the original stdout is the reply channel
    bench = benchmark_module(cfg["benchmark"])
    bench.prepare()

    with load_slot(out, int(cfg["sequential_load"]), job):
        with stage(job, f"loading {cfg['checkpoint']}"):
            policy = load_policy(cfg)
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        print(f"[{job}] {cfg['checkpoint']} on {policy.device} (GPU {gpu}), {run}", flush=True)
        with stage(job, f"quantizing ({run.get('method', 'none')})"):
            apply_method(policy, run, cfg)
        if policy.device.type == "cuda":
            import torch

            torch.cuda.empty_cache()  # calibration leaves GBs cached; real2sim's sims render on the same GPU
            gb = torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30
            print(f"[{job}] GPU memory: {gb[0]:.1f} GB allocated, {gb[1]:.1f} GB reserved", flush=True)

    path = out / f"{job}.jsonl"
    with stage(job, "fingerprint"):
        log = [{"run": run, "fingerprint": fingerprint(policy, cfg["benchmark"])}]
    ir = out / job / "openvino"
    if run.get("export_ir") and not (ir / "manifest.json").exists():
        try:  # before the runners patch the model
            with stage(job, "OpenVINO export"):
                policy.export(ir, backend="openvino")
            log.append({"export": "ok"})
        except Exception as exc:  # best effort: not every method converts yet
            log.append({"export": f"{type(exc).__name__}: {exc}"})
            print(f"[{job}] OpenVINO export failed: {exc}", flush=True)
    with path.open("a") as f:
        f.writelines(json.dumps(x) + "\n" for x in log)

    run_cases = bench.runner(policy, cfg, out, job, source)
    print(f"{time.strftime('%H:%M:%S')} [{job}] ready for cases", flush=True)
    for line in sys.stdin:
        for case, result in run_cases(json.loads(line)):
            rec = {"case": case} | result
            print(f"[{job}] {case}: {rec.get('success', rec.get('error'))}", flush=True)
            with path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        reply.write("done\n")


def case_order(cfg: dict, out: Path, bench) -> list[list]:
    """``[[case, source], ...]`` in this sweep's order (new cases shuffled if ``bench.SHUFFLE``), new ones at the end."""
    cases = bench.cases(cfg)
    # Everything that changes what a case means; budget, runs, gpus, alpha may change between invocations.
    sweep = {k: cfg[k] for k in ("checkpoint", "seed", "benchmark")} | bench.identity(cfg)
    sweep["calibration"] = calibration.tag(name=bench.CALIBRATION)  # quantized models change with it
    path = out / "order.json"
    old = json.loads(path.read_text()) if path.exists() else {"sweep": sweep, "cases": []}
    if old["sweep"] != sweep:
        msg = f"{path} is from another sweep ({old['sweep']}); use a new out_dir"
        raise ValueError(msg)
    want, had = {tuple(c) for c in cases}, {tuple(c) for c in old["cases"]}
    new = [c for c in cases if tuple(c) not in had]
    if bench.SHUFFLE:
        random.Random(cfg["seed"]).shuffle(new)
    path.write_text(json.dumps({"sweep": sweep, "cases": old["cases"] + new}))
    return [c for c in old["cases"] if tuple(c) in want] + new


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
        self.job, self.gpus, self.gpu = job, gpus, str(gpus.get())
        print(f"[{job}] started on GPU {self.gpu}, log {out / job}.log", flush=True)
        # Set before the child imports torch/robosuite (EGL render device also follows CUDA_VISIBLE_DEVICES).
        env = os.environ | {"CUDA_VISIBLE_DEVICES": self.gpu, "ZE_AFFINITY_MASK": self.gpu} | extra_env
        with (out / f"{job}.log").open("a") as log:
            self.proc = subprocess.Popen(
                [sys.executable, "-X", "faulthandler", __file__, sys.argv[1], job],  # segfaults dump a traceback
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
            pass
        else:
            if self.proc.stdout.readline() == "done\n":
                return True
        # A signal leaves no traceback in the log: -9 is SIGKILL (usually the OOM killer), -11 a segfault.
        print(f"[{self.job}] worker exited with code {self.proc.wait()}", flush=True)
        return False

    def close(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self.proc.stdin.close()
        self.proc.wait()
        self.gpus.put(self.gpu)


class GpuPool:
    """Runs jobs on the GPUs, one worker per GPU.

    ``run(task_list)`` sends every job its cases and waits until all are done. If there are more jobs than GPUs, the extra
    jobs wait until a GPU is free.

    Loading and quantizing a model is slow, so workers are kept between rounds. A worker is stopped only when its GPU is
    needed: at the start of a round for a job without a worker (idle workers first, oldest first), or after its cases
    when another job of the round still waits for a GPU.
    """

    def __init__(self, gpus: list[int], out: Path, env_of: Callable[[Job], dict]) -> None:
        self.free, self.size, self.out, self.env_of = queue.Queue(), len(gpus), out, env_of
        for g in gpus:
            self.free.put(g)
        self.workers: dict[Job, Worker] = {}

    def run(self, task_list: dict[Job, list[str]]) -> list[Job]:
        """Evaluate ``task_list``; return the jobs whose worker died."""
        starts = sum(job not in self.workers for job in task_list)
        idle = [job for job in self.workers if job not in task_list]
        self.close(idle[: max(0, starts - self.free.qsize())])
        need, lock = [max(0, starts - self.free.qsize())], threading.Lock()  # GPUs still missing for new workers

        def one(job: Job, cases: list[str]) -> bool:
            if job not in self.workers:
                self.workers[job] = Worker(job.name, self.out, self.free, self.env_of(job))  # waits for a GPU
            ok = self.workers[job].evaluate(cases)
            with lock:
                give = need[0] > 0
                need[0] -= give
            if not ok or give:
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
        {"case": "900001", "success": 1, "n_chunks": 9, "outcome": "success", "sim_s": 21.3, "infer_ms": 95.0}  # real2sim
        {"case": "<id>", "error": "<exception>"}                       # LIBERO-MAX case that crashed

    ``success`` is what the judge ranks on (Dynamic arm for LIBERO-MAX); ``chunks`` are hashes of the predicted
    action chunks, to compare runs bitwise. If a case shows up twice, the later line wins.
    """

    def __init__(self, out: Path, jobs: dict[str, list[Job]], source_of: dict[str, str | None]) -> None:
        self.out, self.jobs, self.source_of = out, jobs, source_of
        # Cases that errored before this invocation (e.g. a missing asset, since fixed): played once more on resume.
        self.retry = {(j, c) for js in jobs.values() for j in js for c, r in self._read(j)[0].items() if "error" in r}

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
        """``cases`` from the job's source that are not in its .jsonl yet, or errored before this invocation."""
        done = self._read(job)[0]
        todo = [c for c in cases if self.source_of[c] == job.source and (c not in done or (job, c) in self.retry)]
        self.retry -= {(job, c) for c in todo}
        return todo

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
    cfg = load_config(sys.argv[1])
    bench = benchmark_module(cfg["benchmark"])
    out = Path(cfg["out_dir"])
    runs = {r["name"]: r for r in cfg["run"]}
    jobs = {n: [Job(n, s) for s in bench.sources(cfg)] for n in runs}

    if len(sys.argv) > 2:  # worker process, started by Worker as: pi05_quant_rank.py <toml> <job name>
        job = next(j for js in jobs.values() for j in js if j.name == sys.argv[2])
        serve(runs[job.run], cfg, out, job.name, job.source)
        return

    out.mkdir(parents=True, exist_ok=True)
    order = case_order(cfg, out, bench)
    keys, source_of = [c for c, _ in order], dict(order)
    judge = Judge(runs, keys, cfg["alpha"], cfg["round_size"], cfg["correction"], cfg["vs"])
    sweep = SweepLog(out, jobs, source_of)

    with GpuPool(cfg["gpus"], out, lambda job: bench.job_env(cfg, job.source)) as pool:
        while cases := judge.next_round():
            active_jobs = [j for r in judge.active for j in jobs[r]]
            task_list = {}
            for job in active_jobs:
                if pending := sweep.pending(job, cases):  # empty when resumed: nothing to start
                    task_list[job] = pending
            for failed_job in pool.run(task_list):
                print(f"[{failed_job.name}] FAILED, see its log; {failed_job.run} is left out of the ranking", flush=True)
                judge.drop(failed_job.run)
                pool.close(jobs[failed_job.run])
            for retired_job in judge.update(sweep.outcomes()):
                pool.close(jobs[retired_job])
                print(f"[{retired_job}] all pairs decided after {len(judge.cases[retired_job])} cases, retired", flush=True)
            tiers = " > ".join("[" + ", ".join(t) + "]" for t in judge.tiers())
            print(f"round {judge.upto}/{len(keys)}: {len(judge.claims)} claims, tiers {tiers}, active {sorted(judge.active)}", flush=True)

    judge.update(sweep.outcomes())
    extra = bench.report_extra(sweep.records(), judge.cases)
    judge.report({n: sweep.notes(n) for n in judge.cases}, extra)


if __name__ == "__main__":
    main()
