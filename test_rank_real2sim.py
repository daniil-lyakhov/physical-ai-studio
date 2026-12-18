# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of the real2sim benchmark (rank_real2sim.py, real2sim_server.py): fake policy, fake eval.sh, CPU only.

    env/bin/python -m pytest test_rank_real2sim.py
"""

from __future__ import annotations

import base64
import json
import urllib.request
from types import SimpleNamespace

import pytest

import rank_real2sim
import real2sim_server
from pi05_quant_rank import load_config


def test_config_cases_identity(tmp_path):
    toml = tmp_path / "s.toml"
    toml.write_text('benchmark = "real2sim"\nnum_episodes = 3\nlight = "heldout_dim"\n')
    cfg = load_config(toml)
    assert cfg["sims_per_gpu"] == rank_real2sim.DEFAULTS["sims_per_gpu"] and cfg["round_size"] == 20
    assert rank_real2sim.cases(cfg) == [["900001", None], ["900002", None], ["900003", None]]
    assert rank_real2sim.identity(cfg) == {"light": "heldout_dim"}
    assert rank_real2sim.sources(cfg) == [None] and not rank_real2sim.SHUFFLE


class FakePolicy:
    """Returns the first 2 dims of the injected noise, so actions show which noise the server fed."""

    def __init__(self):
        from physicalai.data.constants import NOISE

        self.config = SimpleNamespace(chunk_size=4, max_action_dim=3)
        self.device = "cpu"
        self.model = SimpleNamespace(predict_action_chunk=lambda batch: batch[NOISE][..., :2])

    def predict_action_chunk(self, obs):
        assert set(obs.images) == {"overview", "gripper"} and obs.state.shape == (1, 7)
        return self.model.predict_action_chunk({})


@pytest.fixture(scope="module")
def url():
    server, url = real2sim_server.serve(FakePolicy(), info={"run": "fake"})
    yield url
    server.shutdown()


def call(url: str, body: dict | None = None) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # bypass http_proxy
    data = None if body is None else json.dumps(body).encode()
    with opener.open(urllib.request.Request(url, data=data), timeout=10) as r:
        return json.loads(r.read())


def request(task: str = "put the red cube in the blue bucket") -> dict:
    import cv2
    import numpy as np

    jpg = base64.b64encode(cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()).decode()
    return {"overview": jpg, "gripper": jpg, "state": [0.0] * 7, "task": task}


def test_server(url):
    assert call(url)["run"] == "fake" and call(url)["cameras"] == ["overview", "gripper"]
    a, b, c = (call(f"{url}/chunk", request(t))["actions"] for t in ("x", "x", "y"))
    assert len(a) == 4 and len(a[0]) == 2
    assert a == b and a != c  # noise seeded by the request
    bad = request()
    del bad["gripper"]
    assert "KeyError" in call(f"{url}/chunk", bad)["error"]  # 200 + error: eval_dash.py must not retry


def test_runner(tmp_path, monkeypatch):
    """Contiguous seeds share one eval.sh call; a seed missing from results.jsonl becomes an error record."""
    (tmp_path / "eval.sh").write_text(
        'mkdir -p "$1"; echo "$3 $4 $5 $GPU $LIGHT $VIDEOS" >> "$CALLS"\n'
        'for ((s=$3; s<$3+$4; s++)); do [[ $s == 900002 ]] && continue\n'
        '  o=$([[ $s == 900004 ]] && echo timeout || echo success)\n'
        '  echo "{\\"seed\\": $s, \\"outcome\\": \\"$o\\", \\"sim_s\\": 1.5, \\"chunks\\": 3, \\"infer_ms\\": 9.0}"'
        ' >> "$1/results.jsonl"\ndone\n'
    )
    (tmp_path / ".venv-sim" / "bin").mkdir(parents=True)
    (tmp_path / ".venv-sim" / "bin" / "python").touch()
    monkeypatch.setenv("CALLS", str(tmp_path / "calls"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(real2sim_server, "serve", lambda policy, info: (None, "http://fake"))
    cfg = rank_real2sim.DEFAULTS | {"real2sim_root": tmp_path, "sims_per_gpu": 5, "save_video": "none"}

    run = rank_real2sim.runner(None, cfg, tmp_path / "out", "fp", None)
    recs = dict(run(["900004", "900001", "900002"]))

    assert (tmp_path / "calls").read_text().splitlines() == ["900001 2 2 2 r24 0", "900004 1 1 2 r24 0"]
    assert recs["900001"] == {"success": 1, "n_chunks": 3, "outcome": "success", "sim_s": 1.5, "infer_ms": 9.0}
    assert recs["900004"]["success"] == 0 and recs["900004"]["outcome"] == "timeout"
    assert "no result" in recs["900002"]["error"]
