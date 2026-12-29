# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""``benchmark = "libero_max"`` for pi05_quant_rank.py: LIBERO-MAX (https://liberomax.github.io).

Each case is played twice, without (Base) and with (Dynamic) a scene change; runs are ranked on Dynamic. Cases come
from two source groups (LIBERO-plus, LIBERO-PRO), each needing its own LIBERO checkout: one worker per run and source.
Videos: out_dir/<name>.<source>/cases/<case_id>/<arm>/video.mp4 (agentview | wrist).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import rank_libero

DEFAULTS = {
    "checkpoint": rank_libero.DEFAULTS["checkpoint"],
    # a LIBERO-MAX checkout with .deps/ prepared per its docs/RUNTIME_INTEGRATION.md
    "libero_max_root": "../LIBERO-MAX",
    "manifest": "benchmark/lite/libero_max_lite.json",  # relative to libero_max_root; max8000/libero_max_8000.json
    "sources": ["plus", "pro"],  # source groups to play; one worker per run and source
    "query_interval": 5,  # actions executed per query, LIBERO-MAX's pi0.5 (openpi) setting
    # "max_cases": 2,  # per source, for smoke tests
}
PROBE = rank_libero.PROBE
CALIBRATION = "libero"
SHUFFLE = True

# source group -> (checkout, LIBERO config dir) under libero_max_root/.deps
SOURCES = {"plus": ("LIBERO-plus", "libero-plus-config"), "pro": ("LIBERO-PRO", "libero-pro-config")}
ARMS = ("control", "intervention")  # Base, Dynamic
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}  # LIBERO-MAX's


def case_source(case: dict) -> str:
    """LIBERO-MAX case -> SOURCES key."""
    return "pro" if case.get("substrate_variant", {}).get("benchmark") == "LIBERO-PRO" else "plus"


def sources(cfg: dict) -> list[str | None]:
    return cfg["sources"]


def cases(cfg: dict) -> list[list]:
    manifest = json.loads((Path(cfg["libero_max_root"]) / cfg["manifest"]).read_text())
    out = []
    for source in cfg["sources"]:
        group = [x["case_id"] for x in manifest["cases"] if case_source(x) == source]
        out += [[c, source] for c in group[: cfg.get("max_cases")]]
    return out


def identity(cfg: dict) -> dict:
    return rank_libero.identity({"task_suite": rank_libero.DEFAULTS["task_suite"]} | cfg)


def job_env(cfg: dict, source: str | None) -> dict:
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


def prepare() -> None:
    """Before the method modules: physicalai.gyms.libero imports LIBERO under ``except ImportError``, which hides a
    failure and leaves libero.libero half-imported ("cannot import name 'envs'" later)."""
    import numpy as np

    if not hasattr(np, "float_"):
        np.float_ = np.float64  # LIBERO-Plus still uses the NumPy 1.x alias
    import libero.libero.envs  # noqa: F401


def report_extra(records: dict, cases: dict) -> dict:
    print("\nLIBERO-MAX: success % / ranking = Dynamic")
    base = {n: [records[n][c]["base"] for c in cs] for n, cs in cases.items()}
    return {"base %": {n: 100 * sum(b) / max(len(b), 1) for n, b in base.items()}}


def runner(policy, cfg: dict, out: Path, job: str, source: str | None):
    """``run(cases)`` -> (case_id, record): paired Base/Dynamic rollouts, traces under ``out/<job>/cases/<case_id>/``."""
    import collections
    import random
    import traceback
    from types import SimpleNamespace

    import imageio.v3 as iio
    import numpy as np
    import torch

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

    case_root = out / job / "cases"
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

    def one(cid: str) -> dict:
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

    def run(cids: list[str]):
        for cid in cids:
            yield cid, one(cid)

    return run
