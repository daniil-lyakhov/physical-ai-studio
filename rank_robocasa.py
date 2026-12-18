# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""``benchmark = "robocasa"`` for pi05_quant_rank.py: a case is ``"task/ep"`` of a RoboCasa task group (RoboCasa365).

Runs in its own venv (robosuite master, not LIBERO's 1.4): robocasa_eval_plan.md, Phase 0. Episodes are played by
rank_libero.play; the state/action/camera layout is ``lerobot/pi05_robocasa``'s, not the library defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import rank_libero

DEFAULTS = {
    "checkpoint": "lerobot/pi05_robocasa",
    "task": "atomic_seen",  # RoboCasaTaskGroup value, or comma-separated task names
    "split": None,  # None: the group's own ("target" for atomic_seen); pretrain | target | all
    "num_episodes": 50,  # per task; episode ep resets with seed + ep
    "obj_registries": ["objaverse", "lightwheel"],  # robocasa's default; lightwheel alone crashes PickPlace* tasks
    "prompt": "lang",  # lang: ep_meta["lang"] (the gym's); task: the class name (the training set's tasks)
}
# the checkpoint's layout, read from its normalizer stats (policy_preprocessor_step_3_*.safetensors), NOT the
# calibration dataset's (base first; calibration.RoboCasa permutes its states); camera order is the preprocessor's
CAMS = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
STATE_ORDER = (
    ("end_effector_position_relative", 3),
    ("end_effector_rotation_relative", 4),
    ("base_position", 3),
    ("base_rotation", 4),
    ("gripper_qpos", 2),
)
ACTION_ORDER = (
    ("end_effector_position", 3),
    ("end_effector_rotation", 3),
    ("gripper_close", 1),
    ("base_motion", 4),
    ("control_mode", 1),
)
PROBE = (CAMS, 16, "CloseFridge")
CALIBRATION = "robocasa"  # calibration.RoboCasa: the checkpoint's training set
SHUFFLE = True


def gyms(cfg: dict) -> list:
    from physicalai.gyms import RoboCasaSplit, RoboCasaTaskGroup, create_robocasa_gyms

    try:
        tasks = RoboCasaTaskGroup(cfg["task"])
    except ValueError:
        tasks = [t.strip() for t in cfg["task"].split(",") if t.strip()]
    return create_robocasa_gyms(
        tasks,
        camera_names=CAMS,
        state_order=STATE_ORDER,
        action_order=ACTION_ORDER,
        obj_registries=tuple(cfg["obj_registries"]),
        split=RoboCasaSplit(cfg["split"]) if cfg["split"] else None,
    )


def sources(cfg: dict) -> list[str | None]:
    return [None]


def cases(cfg: dict) -> list[list]:
    return [[f"{t}/{e}", None] for t in range(len(gyms(cfg))) for e in range(cfg["num_episodes"])]


def identity(cfg: dict) -> dict:
    keys = ("split", "obj_registries", "prompt")
    return {"tasks": [g.task for g in gyms(cfg)]} | {k: cfg[k] for k in keys}


def job_env(cfg: dict, source: str | None) -> dict:
    return {"MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}  # robosuite's EGL device follows CUDA_VISIBLE_DEVICES


def prepare() -> None:
    pass


def report_extra(records: dict, cases: dict) -> dict:
    return {}


def runner(policy, cfg: dict, out: Path, job: str, source: str | None):
    """``run(cases)`` -> (case, record): rank_libero.play on the RoboCasa gyms, each closed after its case."""
    envs = gyms(cfg)
    if cfg["prompt"] == "task":
        for g in envs:

            def reset(*args, _g=g, _reset=g.reset, **kwargs):
                obs, info = _reset(*args, **kwargs)
                _g.task_description = _g.task  # the later step observations
                obs.task = [_g.task]
                return obs, info

            g.reset = reset
    play = rank_libero.play(policy, SimpleNamespace(gyms=envs, max_steps=None, frame_key=list(CAMS)), cfg, out, job)

    def run(cases: list[str]):
        for case in cases:
            try:  # a crashing case (scene sampling, unstable sim) is recorded, not fatal for the whole run
                [(_, record)] = play([case])
            except Exception as exc:  # noqa: BLE001
                record = {"error": f"{type(exc).__name__}: {exc}"}
            envs[int(case.split("/")[0])].close()  # one MuJoCo kitchen (~1 GB) at a time; reset rebuilds it
            yield case, record

    return run
