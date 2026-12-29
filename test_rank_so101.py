# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of the SO-101 Bench benchmark (rank_so101.py): fake bench checkout, fake isaaclab.sh, CPU only.

    env/bin/python -m pytest test_rank_so101.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import urllib.request
from types import SimpleNamespace

import pytest

import rank_so101
import real2sim_server
from pi05_quant_rank import load_config, load_slot

ROWS = [{"trial_id": t, "ood_key": "id" if t < 3 else "ood", "instruction": f"task {t}"} for t in (1, 2, 3, 4)]


@pytest.fixture
def root(tmp_path):
    (tmp_path / "tasks" / "layouts").mkdir(parents=True)
    (tmp_path / "tasks" / "val_set.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    (tmp_path / "tasks" / "layouts" / "val_set_layouts.jsonl").write_text("{}\n")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "molmoact2_eval.py").touch()
    (tmp_path / "scripts" / "task_generation.py").write_text(
        "def load_modules():\n    return 'bench', None\n\n"
        "def cell_key(bench, row):\n    assert bench == 'bench'\n    return row['ood_key'], 'fam'\n"
    )
    return tmp_path


def test_config_cases_identity(root):
    toml = root / "s.toml"
    toml.write_text(f'benchmark = "so101"\nnum_episodes = 3\nso101_root = "{root}"\n')
    cfg = load_config(toml)
    assert cfg["sims_per_gpu"] == 2 and cfg["n_action_steps"] == 30 and cfg["save_video"] == "none"
    assert rank_so101.cases(cfg) == [["1", None], ["2", None], ["3", None]]
    assert set(rank_so101.identity(cfg)) == {"tasks", "layouts", "action_horizon"}


def test_load_slot(tmp_path):
    """sequential_load = 2: never more than 2 workers in the load section (flock per open file, so threads work)."""
    inside, peak, lock = [0], [0], threading.Lock()

    def worker(i):
        with load_slot(tmp_path, 2, f"w{i}"):
            with lock:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
            time.sleep(0.3)
            with lock:
                inside[0] -= 1

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 2
    with load_slot(tmp_path, 0, "free"):  # false: no lock at all
        pass


class FakePolicy:
    """Returns the first 6 dims of the injected noise, so actions show which noise the server fed."""

    def __init__(self):
        from physicalai.data.constants import NOISE

        self.config = SimpleNamespace(chunk_size=4, max_action_dim=8, num_inference_steps=10)
        self.device = "cpu"
        self.model = SimpleNamespace(predict_action_chunk=lambda batch: batch[NOISE][..., :6])

    def predict_action_chunk(self, obs):
        assert set(obs.images) == set(rank_so101.CAMERAS) and obs.state.shape == (1, 6) and obs.task == ["put"]
        return self.model.predict_action_chunk({})


def call(url: str, body: dict | None = None) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # bypass http_proxy
    data = None if body is None else json.dumps(body).encode()
    with opener.open(urllib.request.Request(url, data=data), timeout=10) as r:
        return json.loads(r.read())


def request(episode: int = 1, state: float = 0.0) -> dict:
    import cv2
    import numpy as np

    png = base64.b64encode(cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()).decode()
    names = ["overhead", "wrist", "overhead_init", "wrist_init"]
    return {"images_png_base64": [png] * 4, "camera_names": names, "instruction": "put", "state": [state] * 6,
            "num_steps": 10, "episode": episode}  # fmt: skip


def test_server():
    info = {"status": "ok", "num_images": 4, "history_ticks": 1}
    server, url = real2sim_server.serve(FakePolicy(), info=info, parse=rank_so101.parse)
    try:
        assert call(url)["status"] == "ok" and call(url)["num_images"] == 4
        a, b, c = (call(f"{url}/act", request(e, s))["actions"] for e, s in ((1, 0.0), (7, 0.0), (1, 1.0)))
        assert len(a) == 4 and len(a[0]) == 6
        assert a == b and a != c  # noise seeded by the observation, not the eval's episode counter
        bad = request()
        bad["camera_names"] = ["overhead", "wrist", "overview", "wrist_init"]
        assert "ValueError" in call(f"{url}/act", bad)["error"]  # an "error" key fails just that episode
    finally:
        server.shutdown()


def test_runner(root, monkeypatch):
    """Cases split into sims_per_gpu shards; a trial missing from a shard's log becomes an error record."""
    sh = root / "isaaclab.sh"
    sh.write_text(
        '#!/bin/bash\necho "$@" >> "$CALLS"; read -r -t 1 x && echo "STDIN $x" >> "$CALLS"\n'
        'while [[ $# -gt 0 ]]; do [[ $1 == --episodes_jsonl ]] && f=$2; shift; done\n'
        'n=$(wc -l < "$f"); i=0\n'
        'while read -r line; do i=$((i+1)); t=$(sed -E \'s/.*"trial_id": ([0-9]+).*/\\1/\' <<< "$line")\n'
        '  [[ $t == 3 ]] && continue; s=$([[ $t == 2 ]] && echo False || echo True)\n'
        '  echo "[INFO]: Episode $i/$n: success=$s, reason=timeout, length=12.5s, objects_in_bin=1/2"\n'
        'done < "$f"\n'
    )
    sh.chmod(0o755)
    monkeypatch.setenv("CALLS", str(root / "calls"))
    monkeypatch.delitem(sys.modules, "task_generation", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(real2sim_server, "serve", lambda policy, info, parse: (None, "http://127.0.0.1:1234"))
    cfg = rank_so101.DEFAULTS | {"so101_root": str(root), "isaaclab_sh": str(sh), "seed": 42}
    policy = SimpleNamespace(config=SimpleNamespace(num_inference_steps=10))

    recs = dict(rank_so101.runner(policy, cfg, root / "out", "fp", None)(["1", "2", "3", "4"]))

    calls = (root / "calls").read_text().splitlines()
    assert len(calls) == 2 and not any(c.startswith("STDIN") for c in calls)  # stdin: not the worker's case pipe
    assert "--policy_port 1234" in calls[0] and "--num_steps 10" in calls[0] and "--record_dataset" not in calls[0]
    assert recs["1"] == {"success": 1, "reason": "timeout", "length_s": 12.5, "objects_in_bin": [1, 2], "cell": "id/fam"}
    assert recs["2"]["success"] == 0 and recs["4"]["cell"] == "ood/fam"
    assert "no result" in recs["3"]["error"] and recs["3"]["cell"] == "ood/fam"


def test_runner_ssh(root, monkeypatch):
    """sim_ssh: policy port via ssh -R, tasks over stdin, sim-side paths, dataset copied back; one sim_gpus slot per worker."""
    (root / "vm" / "dataset").mkdir(parents=True)
    (root / "vm" / "dataset" / "ep0.mp4").write_text("video")
    (root / "bin").mkdir()
    (root / "bin" / "ssh").write_text(
        '#!/bin/bash\necho "$*" >> "$CALLS"\n'
        'case "${@: -1}" in *"cat >"*) cat >> "$CALLS.stdin";; tar*) tar -C "$VM" -cf - dataset;; esac\n'
    )
    (root / "bin" / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{root / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(root / "calls"))
    monkeypatch.setenv("VM", str(root / "vm"))
    monkeypatch.delitem(sys.modules, "task_generation", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(rank_so101, "_HELD", [])
    monkeypatch.setattr(real2sim_server, "serve", lambda policy, info, parse: (None, "http://127.0.0.1:1234"))
    cfg = rank_so101.DEFAULTS | {"so101_root": str(root), "seed": 42, "sims_per_gpu": 1, "sim_ssh": "vm",
                                 "sim_root": "/vm/so101", "sim_gpus": [0, 0], "save_video": "all"}  # fmt: skip
    policy = SimpleNamespace(config=SimpleNamespace(num_inference_steps=10))

    run_a = rank_so101.runner(policy, cfg, root / "out", "a", None)
    run_b = rank_so101.runner(policy, cfg, root / "out", "b", None)
    with pytest.raises(RuntimeError, match="taken"):
        rank_so101.runner(policy, cfg, root / "out", "c", None)
    list(run_a(["1"])), list(run_b(["2"]))

    sim, tar, rm = (root / "calls").read_text().splitlines()[:3]
    work = "/tmp/so101_rank/a/1_1"
    assert sim.startswith("-o BatchMode=yes -o ExitOnForwardFailure=yes -R 127.0.0.1:1234:127.0.0.1:1234 vm ")
    assert f"rm -rf {work} && mkdir -p {work} && cat > {work}/tasks.jsonl && cd /vm/so101 && " in sim
    assert f"--episodes_jsonl {work}/tasks.jsonl" in sim and f"--repo_root {work}/dataset" in sim
    assert "--policy_host 127.0.0.1" in sim and "--episode_layouts_jsonl /vm/so101/tasks/layouts" in sim
    assert "--device cuda:0" in sim and sim.endswith(" < /dev/null")
    assert tar == f"-n -o BatchMode=yes vm tar -C {work} -cf - dataset" and rm == f"-n -o BatchMode=yes vm rm -rf {work}"
    assert (root / "out" / "a" / "so101" / "1_1" / "dataset" / "ep0.mp4").read_text() == "video"
    assert [json.loads(r)["trial_id"] for r in (root / "calls.stdin").read_text().splitlines()] == [1, 2]


def test_report_extra():
    records = {"fp": {"1": {"success": 1, "cell": "a"}, "2": {"success": 0, "cell": "a"}, "3": {"success": 1, "cell": "b"}}}
    assert rank_so101.report_extra(records, {"fp": ["1", "2", "3"]}) == {"cells %": {"fp": 75.0}}
