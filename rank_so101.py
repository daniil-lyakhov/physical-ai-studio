# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""``benchmark = "so101"`` for pi05_quant_rank.py: SO-101 Bench (github.com/5hadytru/so101_bench, Isaac Lab).

A case is a ``trial_id`` of the val set (135 rows, fixed layouts). Each worker serves its model over HTTP
(real2sim_server.py, the bench's MolmoAct2 ``/act`` protocol) to ``sims_per_gpu`` ``scripts/molmoact2_eval.py``
processes, one shard of the round each. Logs (and with ``save_video != "none"`` a LeRobot dataset of every episode):
out_dir/<name>/so101/<trial0>_<n>/. Setup: so101_bench_plan.md step 0.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

DEFAULTS = {
    "checkpoint": "5hadytru/so101_bench_pi05",
    "num_episodes": 135,  # the first rows of `tasks`
    "so101_root": "so101_bench",  # the bench's git checkout
    "isaaclab_sh": "~/IsaacLab/isaaclab.sh",
    "isaac_venv": "~/IsaacLab/env_isaaclab",  # Python 3.11 + isaacsim 5.1; isaaclab.sh runs $VIRTUAL_ENV/bin/python
    "sims_per_gpu": 2,  # Isaac Sim processes per worker, all served by its one model
    "tasks": "tasks/val_set.jsonl",  # relative to so101_root
    "layouts": "tasks/layouts/val_set_layouts.jsonl",  # matched to rows by trial_id
    "action_horizon": 15,  # actions executed per chunk (the leaderboard's pi05 setting)
    "n_action_steps": 30,  # = the checkpoint's chunk_size; the server sends the whole chunk
    "save_video": "none",  # all: --record_dataset (every episode, cameras at the control rate)
    "sim_ssh": "",  # ssh host running the sims (e.g. the isaac580 VM, vm_so101_plan.md); policy port via ssh -R
    "sim_root": "",  # so101_root on the sim host ("": the same path); isaaclab_sh/isaac_venv: absolute paths there
    "sim_gpus": [],  # GPU ids where the sims run (--device cuda:N): one per worker, repeats allowed
}
_HELD = []  # sim_gpus slot locks, held for the worker's lifetime
CAMERAS = ("overhead", "wrist", "overhead_init", "wrist_init")
PROBE = (CAMERAS, 6, "Place each object in the plastic bin")
CALIBRATION = "so101"  # frames of the checkpoint's training set (calibration.SO101)
SHUFFLE = True  # val rows are grouped by OOD split; shuffled, every round mixes them
# one line per finished episode, printed by molmoact2_eval.py (and parsed the same way by its score_eval.py)
EPISODE = re.compile(
    r"Episode (\d+)/(\d+): success=(True|False), reason=([^,]+), length=([\d.]+)s(?:.*?objects_in_bin=(\d+)/(\d+))?"
)


def rows(cfg: dict) -> dict[str, dict]:
    """trial_id -> val-set row, in file order."""
    path = Path(cfg["so101_root"]) / cfg["tasks"]
    return {str(r["trial_id"]): r for r in map(json.loads, path.read_text().splitlines()) if r}


def sources(cfg: dict) -> list[str | None]:
    return [None]


def cases(cfg: dict) -> list[list]:
    return [[t, None] for t in list(rows(cfg))[: cfg["num_episodes"]]]


def identity(cfg: dict) -> dict:
    root = Path(cfg["so101_root"])
    files = {k: hashlib.sha1((root / cfg[k]).read_bytes()).hexdigest()[:8] for k in ("tasks", "layouts")}  # noqa: S324
    return files | {"action_horizon": cfg["action_horizon"]}


def job_env(cfg: dict, source: str | None) -> dict:
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}  # GPU ids as nvidia-smi counts them


def prepare() -> None:
    pass


def report_extra(records: dict, cases: dict) -> dict:
    """The bench's headline: success % averaged over (OOD split, task family) cells."""

    def cell_mean(name: str) -> float:
        cells = defaultdict(list)
        for c in cases[name]:
            cells[records[name][c]["cell"]].append(records[name][c]["success"])
        return 100 * sum(sum(v) / len(v) for v in cells.values()) / max(len(cells), 1)

    return {"cells %": {n: cell_mean(n) for n in cases}}


def parse(req: dict):
    """The bench's ``POST /act`` body -> Observation (images by camera name, 6-D state, instruction)."""
    import torch

    import real2sim_server
    from physicalai.data import Observation

    names, images = req["camera_names"], req["images_png_base64"]
    if sorted(names) != sorted(CAMERAS) or len(names) != len(images):
        msg = f"expected one image per camera {CAMERAS}, got {names} with {len(images)} images"
        raise ValueError(msg)
    return Observation(
        images={n: real2sim_server.image(b) for n, b in zip(names, images, strict=True)},
        state=torch.tensor(req["state"], dtype=torch.float32)[None],
        task=[req["instruction"]],
    )


def runner(policy, cfg: dict, out: Path, job: str, source: str | None):
    """``run(cases)`` -> (trial_id, record): molmoact2_eval.py on shards of the cases, against this worker's model."""
    import real2sim_server

    root = Path(cfg["so101_root"]).resolve()
    isaaclab = Path(cfg["isaaclab_sh"]).expanduser()
    for p in ([] if cfg["sim_ssh"] else [isaaclab]) + [root / "scripts" / "molmoact2_eval.py"]:
        if not p.exists():  # else every case ends as "no result"
            msg = f"{p} not found: see so101_bench_plan.md step 0"
            raise FileNotFoundError(msg)
    table = rows(cfg)
    sys.path.insert(0, str(root / "scripts"))
    import task_generation  # the bench's own cell definition; Isaac-free

    bench, _ = task_generation.load_modules()
    info = {"status": "ok", "num_images": len(CAMERAS), "history_ticks": 1, "camera_keys": list(CAMERAS)}
    _, url = real2sim_server.serve(policy, info=info | {"cameras": CAMERAS, "ckpt": cfg["checkpoint"], "run": job}, parse=parse)
    port = url.rsplit(":", 1)[1]
    sim_root = Path(cfg["sim_root"]) if cfg["sim_ssh"] and cfg["sim_root"] else root
    sim_env = {
        "VIRTUAL_ENV": str(Path(cfg["isaac_venv"]).expanduser()),  # not the worker's own venv
        "OMNI_KIT_ACCEPT_EULA": "YES",  # else Kit prompts on stdin (DEVNULL here)
        "PYTHONUNBUFFERED": "1",  # Kit hard-exits; buffered result lines would be lost
        # urllib ignores CIDR entries like 127.0.0.0/8: without this the sims' requests go to an http_proxy
        "no_proxy": f"{os.environ.get('no_proxy', '')},127.0.0.1",
        "NO_PROXY": f"{os.environ.get('NO_PROXY', '')},127.0.0.1",
    }
    env = {k: v for k, v in os.environ.items() if k != "CONDA_PREFIX"} | sim_env
    flags = {
        "--episode_layouts_jsonl": sim_root / cfg["layouts"],
        "--policy_host": "127.0.0.1",
        "--policy_port": port,
        "--action_horizon": cfg["action_horizon"],
        "--num_steps": policy.config.num_inference_steps,
        "--history_ticks": 1,
        "--policy_cameras": "overhead,wrist",
        "--use_overhead_init": "true",
        "--use_wrist_init": "true",
        "--joint_frame": "lerobot",
        "--seed": cfg["seed"],
        "--camera_snapshot_key": "",  # no keyboard or terminal controls: headless, stdin is the case pipe
        "--episode_skip_key": "",
        "--camera_snapshot_stdin": "false",
        "--terminal_control_stdin": "false",
    }
    if cfg["sim_gpus"]:
        import fcntl

        out.mkdir(parents=True, exist_ok=True)
        for i, g in enumerate(cfg["sim_gpus"]):
            lock = (out / f".sim_slot{i}.lock").open("w")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            _HELD.append(lock)
            flags["--device"] = f"cuda:{g}"  # AppLauncher: physics and renderer (activeGpu) on GPU g
            break
        else:
            msg = f"all sim_gpus {cfg['sim_gpus']} taken: more workers (gpus) than sim_gpus slots"
            raise RuntimeError(msg)

    def results(shard: list[str], dest: Path):
        log = dest / "eval.log"
        found = {}
        for m in EPISODE.finditer(log.read_text(errors="replace") if log.exists() else ""):
            if int(m[2]) != len(shard):  # it dropped rows (not executable / excluded): numbering no longer matches
                found = {}
                break
            rec = {"success": int(m[3] == "True"), "reason": m[4].strip(), "length_s": float(m[5])}
            found[shard[int(m[1]) - 1]] = rec | ({"objects_in_bin": [int(m[6]), int(m[7])]} if m[6] else {})
        for t in shard:
            rec = found.get(t, {"error": f"no result, see {log}"})
            yield t, rec | {"cell": "/".join(map(str, task_generation.cell_key(bench, table[t])))}

    def run(cases: list[str]):
        k = min(cfg["sims_per_gpu"], len(cases))
        procs = []
        for shard in (cases[i::k] for i in range(k)):
            dest = (out / job / "so101" / f"{shard[0]}_{len(shard)}").absolute()  # the sim's cwd is root
            shutil.rmtree(dest, ignore_errors=True)  # a retry
            dest.mkdir(parents=True)
            (dest / "tasks.jsonl").write_text("".join(json.dumps(table[t]) + "\n" for t in shard))
            work = f"/tmp/so101_rank/{job}/{dest.name}" if cfg["sim_ssh"] else str(dest)  # the sim's files
            cmd = [str(isaaclab), "-p", "scripts/molmoact2_eval.py", "--headless", "--episodes_jsonl", f"{work}/tasks.jsonl"]
            cmd += [str(x) for kv in flags.items() for x in kv]
            if cfg["save_video"] != "none":  # ponytail: records every episode, successes|failures not filtered
                cmd += ["--record_dataset", "--dataset_vcodec", "auto", "--repo_root", f"{work}/dataset"]
                cmd += ["--repo_id", f"local/so101_{job}"]
            if cfg["sim_ssh"]:  # ponytail: killing ssh leaves the remote sim running (vm_so101_plan.md C.6)
                remote = " ".join(f"{k}={shlex.quote(v)}" for k, v in sim_env.items())
                q = shlex.quote
                script = f"rm -rf {q(work)} && mkdir -p {q(work)} && cat > {q(work)}/tasks.jsonl && cd {q(str(sim_root))} && "
                script += f"{remote} {shlex.join(cmd)} < /dev/null"
                fwd = ["-o", "ExitOnForwardFailure=yes", "-R", f"127.0.0.1:{port}:127.0.0.1:{port}"]
                cmd = ["ssh", "-o", "BatchMode=yes", *fwd, cfg["sim_ssh"], script]
            with (dest / "eval.log").open("w") as log, (dest / "tasks.jsonl").open() as stdin:
                stdin = stdin if cfg["sim_ssh"] else subprocess.DEVNULL  # the remote tasks.jsonl
                p = subprocess.Popen(cmd, cwd=root, env=env, stdin=stdin, stdout=log, stderr=subprocess.STDOUT)
            procs.append((shard, dest, work, p))
        for shard, dest, work, p in procs:
            p.wait()
            if cfg["sim_ssh"] and cfg["save_video"] != "none":
                fetch(work, dest)
            yield from results(shard, dest)

    def fetch(work: str, dest: Path) -> None:
        """Copy the sim's dataset back from the sim host (tar over ssh), then delete it there."""
        ssh = ["ssh", "-n", "-o", "BatchMode=yes", cfg["sim_ssh"]]  # -n: stdin is the worker's case pipe
        src = subprocess.Popen([*ssh, f"tar -C {shlex.quote(work)} -cf - dataset"], stdout=subprocess.PIPE)
        untar = subprocess.run(["tar", "-xf", "-", "-C", str(dest)], stdin=src.stdout, check=False)
        if src.wait() == 0 and untar.returncode == 0:
            subprocess.run([*ssh, f"rm -rf {shlex.quote(work)}"], check=False)
        else:
            print(f"[so101] dataset copy from {cfg['sim_ssh']}:{work} failed; left there", file=sys.stderr, flush=True)

    return run
