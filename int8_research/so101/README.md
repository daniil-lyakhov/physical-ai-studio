# Pi0.5 quantization groups on SO-101 Bench

These configs run the G2 and G4 groups from [../README.md](../README.md) (same runs, same scope) on [SO-101 Bench](https://github.com/5hadytru/so101_bench). The bench is an Isaac Lab sim of the SO-101 arm with pick-and-place tasks, using the upstream pi0.5 checkpoint [`5hadytru/so101_bench_pi05`](https://huggingface.co/5hadytru/so101_bench_pi05). The runner is [rank_so101.py](../../rank_so101.py), and the design is in [so101_bench_plan.md](../../so101_bench_plan.md).

| File | Task set | Cases | Runs | `out_dir` |
|---|---|---|---|---|
| `g2_val.toml` | `tasks/val_set.jsonl`: the public validation set, 15 task-family × object-split cells | 135 | `fp` + 5 G2 (INT4 weight-only) | `runs_val` |
| `g4_val.toml` | same | 135 | `fp` + 4 G4 (INT8 weights + INT8 activations) | `runs_val` |
| `g2_mmrv.toml` | `tasks/mmrv_eval.jsonl`: the sim2real (MMRV) set | 45 | `fp` + 5 G2 | `runs_mmrv` |
| `g4_mmrv.toml` | same | 45 | `fp` + 4 G4 | `runs_mmrv` |

Together the four files cover every case upstream ships with fixed layouts. The third task file, `so101_bench_sim.jsonl` (3629 rows, no layouts), is the training task list, so it is not used here.

Each G2/G4 pair shares an `out_dir`, so `fp` is played once and reused by the second config.

Common settings:
- `alpha = 0.05` with no `vs`, so every pair of runs is decided.
- `seed = 42`.
- Cases are shuffled, because the val rows are grouped by OOD split.
- Diffusion noise is shared per case: it is seeded from the request body, with the episode index nulled out.

## Run

From the repo root, in the Studio env:

```
env/bin/python pi05_quant_rank.py int8_research/so101/g4_val.toml
env/bin/python pi05_quant_rank.py int8_research/so101/g2_val.toml   # reuses fp from runs_val
env/bin/python pi05_quant_rank.py int8_research/so101/g4_mmrv.toml
env/bin/python pi05_quant_rank.py int8_research/so101/g2_mmrv.toml  # reuses fp from runs_mmrv
```

Re-running a config resumes it: cases already in a run's `.jsonl` are skipped.

## How a case runs

- There is one resident worker per GPU in `gpus`. If there are more runs than GPUs, the extra runs wait for a free GPU.
- Each worker loads the checkpoint once, quantizes it, and serves it over HTTP with [real2sim_server.py](../../real2sim_server.py). It speaks the bench's MolmoAct2 `/act` protocol: 4 cameras (`overhead`, `wrist`, `overhead_init`, `wrist_init`), a 6-dim state in LeRobot units, and 10 denoising steps.
- The worker starts `sims_per_gpu` Isaac Sim processes (`scripts/molmoact2_eval.py --headless`), one shard of the round each, all pinned to the worker's GPU.
- Each sim runs 15 actions per chunk. The checkpoint's chunk is 30 steps, which is why `n_action_steps = 30`.
- Episode results are parsed from `out_dir/<run>/so101/<trial0>_<n>/eval.log`, one `Episode i/n: success=…` line per episode.
- The report adds a per-cell success rate (`cells %`).
- `save_video = "all"` records a LeRobot dataset of every episode per shard (`--record_dataset`).
- Calibration uses 512 frames of the checkpoint's training set, [`5hadytru/so101_bench_sim_WM`](https://huggingface.co/datasets/5hadytru/so101_bench_sim_WM) (`calibration.SO101`, pinned revision, all 4 cameras). The frames are streamed once and cached in `~/.cache/pi05_calibration/`.

## Setup (done on this machine)

1. Isaac Lab v2.3.2 is in `~/IsaacLab`, with its own venv `~/IsaacLab/env_isaaclab` (Python 3.11, `isaacsim[all,extscache]==5.1.0` from `pypi.nvidia.com`, torch 2.7 cu128). If `./isaaclab.sh --install none` silently leaves `isaaclab` uninstalled, the cause is the `flatdict` build, which fails on setuptools ≥ 81. Fix:
   ```
   uv pip install "setuptools<81" && uv pip install --no-build-isolation flatdict==4.0.1
   ```
   Then rerun the installer.
2. The bench is in `so101_bench/` at the repo root (upstream HEAD `470e09e`). It was set up with:
   ```
   ~/IsaacLab/isaaclab.sh -p -m pip install -e source/so101_bench
   ~/IsaacLab/isaaclab.sh -p scripts/download_assets.py   # ~2 GB of USD assets, sha256-checked
   ```
3. Check: `~/IsaacLab/isaaclab.sh -p scripts/list_envs.py` lists the `So101Bench-*` tasks. Running `import so101_bench` outside a Kit app fails (`No module named 'pxr'`); that is expected.

When `rank_so101.py` starts the sims, it adjusts their environment:
- Sets `VIRTUAL_ENV` to the Isaac venv and drops `CONDA_PREFIX`. Without this, `isaaclab.sh` would pick up the Studio Python.
- Sets `OMNI_KIT_ACCEPT_EULA=YES`. Sim stdin is `/dev/null`, so Kit's EULA prompt would otherwise hang. This accepts the NVIDIA Omniverse EULA.
- Sets `PYTHONUNBUFFERED=1`. Kit hard-exits, which would drop buffered result lines.

## Notes

- The checkpoint stores everything in bf16. Studio's `Pi05` now casts the parameters outside `paligemma_with_expert` (for example `action_in_proj`) to fp32 at load, as lerobot does. Without that cast, the fp32 noise hits bf16 weights and inference fails.
- Each worker GPU holds the bf16 model (~8 GB) plus `sims_per_gpu` Isaac Sim instances. On the 24 GB RTX 3090s, check `nvidia-smi` before raising `sims_per_gpu` above 2.
- The first Isaac Sim start builds the shader cache and is slow. Later starts are faster.
- Isaac Sim needs NVIDIA RTX GPUs. These configs cannot run on Intel XPU.
