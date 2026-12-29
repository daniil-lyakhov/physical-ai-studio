# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of rank_robocasa.py with fake gyms (robocasa not needed: runs in env/).

    env/bin/python -m pytest test_rank_robocasa.py
"""

from __future__ import annotations

from types import SimpleNamespace

import rank_libero
import rank_robocasa
from pi05_quant_rank import load_config


class FakeGym:
    def __init__(self, task):
        self.task, self.task_description, self.closed = task, "", 0

    def reset(self, *, seed=None, episode_index=0):
        self.task_description = f"lang of {self.task}"
        return SimpleNamespace(task=[self.task_description]), {}

    def close(self):
        self.closed += 1


def test_cases_identity_runner(tmp_path, monkeypatch):
    toml = tmp_path / "s.toml"
    toml.write_text('benchmark = "robocasa"\nnum_episodes = 2\nprompt = "task"\n')
    cfg = load_config(toml)
    fakes = [FakeGym("CloseFridge"), FakeGym("OpenDrawer")]
    monkeypatch.setattr(rank_robocasa, "gyms", lambda cfg: fakes)
    assert cfg["checkpoint"] == "lerobot/pi05_robocasa"
    assert rank_robocasa.cases(cfg) == [["0/0", None], ["0/1", None], ["1/0", None], ["1/1", None]]
    assert rank_robocasa.identity(cfg) == {
        "tasks": ["CloseFridge", "OpenDrawer"],
        "split": None,
        "obj_registries": ["lightwheel"],
        "prompt": "task",
    }

    def play(policy, bench, cfg, out, job):
        assert bench.max_steps is None and bench.frame_key == list(rank_robocasa.CAMS)
        return lambda cases: ((c, {"task": bench.gyms[int(c[0])].reset()[0].task}) for c in cases)

    monkeypatch.setattr(rank_libero, "play", play)
    run = rank_robocasa.runner(None, cfg, tmp_path, "fp", None)
    assert list(run(["1/0", "0/1", "1/1"])) == [
        ("1/0", {"task": ["OpenDrawer"]}),  # prompt = "task": class name, not ep_meta["lang"]
        ("0/1", {"task": ["CloseFridge"]}),
        ("1/1", {"task": ["OpenDrawer"]}),
    ]
    assert [g.closed for g in fakes] == [1, 2] and fakes[1].task_description == "OpenDrawer"
