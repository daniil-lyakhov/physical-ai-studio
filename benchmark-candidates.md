# Benchmark candidates for `pi05_quant_rank.py`

Checked 2026-12-16 (HF model API, model cards, file lists). Download counts are rough popularity signals only.

## What a benchmark needs

1. A public **pi05 checkpoint** in LeRobot format (or a Lightning `.ckpt`).
2. A sim with **seeded episodes and a binary outcome** (a case = seed or task/episode).
3. An **HF training dataset** for calibration (`calibration.py`).
4. A Linux GPU renderer. The sim may live in its own venv: the policy is served over HTTP
   ([real2sim_server.py](real2sim_server.py)), so dependency conflicts don't matter.

Each benchmark = one `rank_<name>.py` (`DEFAULTS`, `PROBE`, `CALIBRATION`, `cases`, `runner`, ...),
like [rank_real2sim.py](rank_real2sim.py). Existing: `libero`, `libero_max`, `real2sim`.

## Public sim benchmarks

| # | Benchmark | pi05 checkpoint | Calibration data | Effort / notes |
|---|---|---|---|---|
| 1 | **RoboCasa** (atomic_seen 18 tasks, composite seen/unseen) | `lerobot/pi05_robocasa` (~2.5k dl, empty card) | `pepijn223/robocasa_pretrain_human300_*` | **Lowest.** Library already has `RoboCasaBenchmark` + [library/configs/benchmark/robocasa.yaml](library/configs/benchmark/robocasa.yaml) and a `.venv-robocasa` recipe. In-process like LIBERO. ../Xiaomi-Robotics-1 has `eval_robocasa` / `eval_robocasa365` for cross-checks. |
| 2 | **MetaWorld MT50** | `tiantianx/pi05_metaworld` (50k steps, no card) | `lerobot/metaworld_mt50` | Cheap MuJoCo, fast rounds. Unknown author: measure FP first. Many tasks saturate, so weak separation. |
| 3 | **RoboTwin 2.0** (50 tasks, Easy `demo_clean` / Hard `demo_randomized`) | `SidneyXie/pi05_robotwin` (50k steps, 3 cams, 14-DoF), `z-lab/flashvla-pi05-robotwin`, `RLinf/*` single-task | `lerobot/robotwin_unified` | Easy/Hard = built-in robustness split (like LIBERO-plus). SAPIEN sim in own env; HTTP pattern fits. Medium; first bimanual case. |
| 4 | **DROID sim** (IsaacLab) | `lerobot/pi05_droid`, `RLinf/RLinf-Pi05-RoboLab-droid-jointpos` | DROID (huge, subsample) | ../IsaacLab is checked out. Generalist model, few scenes: low FP success, noisy signal. |
| 5 | **BEHAVIOR-1K** | `RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32` | 2025 challenge demos | Highest: OpenPI format (convert), OmniGibson/Isaac Sim, very long episodes. |
| 6 | **SimplerEnv** (Google Robot / WidowX) | none. pi0 only: `HaomingSong/lerobot-pi0-fractal` / `-bridge`, `juexzz/INTACT-pi0-finetune-bridge` | Bridge / Fractal | Needs a pi0 path or pi05 trained on Bridge. ../Xiaomi-Robotics-0/eval_simplerenv has a harness + XR0 checkpoints. |
| 7 | CALVIN, VLABench | XR0 / XR1 only (+ single-task `tc-huang/pi05_vlabench_mahjong`) | - | Only if ranking extends beyond pi05. |

Skipped: PushT and Aloha sim (pi05 checkpoints are toy runs or absent; add if you train one).

## iMaxxgx scenarios (same author as the bucket-sort kit)

All HF repos by `iMaxxgx`: models `bucket-sort-real2sim`, `pi05-bucket-sort-runs`, `act-so101-conveyor-sort`,
`openarm-vials-real-models`, `openvino-cpu-f16-drift-act`; datasets `bucket-sort-*`, `mj_so101_conveyor[_belt]`,
`openarm-vials-sim`, `openarm-vial-handling-v3/v4[-hil*]`, `SiMpLE`. No Spaces.

| Scenario | Sim | Policy | Data | Fit |
|---|---|---|---|---|
| **bucket-sort** (current) | real2sim kit: MuJoCo + Gaussian-splat desk, reBot B601 | pi05 `s26c/step16000.ckpt`, `sim_r25/step16000.ckpt` | `bucket-sort-mix-s26b` | In use. Extra variants for free: `light = heldout_backleft / heldout_dim / heldout_backleft_dim`. |
| **conveyor_sort** | Already in the installed plugin: `scene_registry.py` `"conveyor_sort"`, [conveyor.py](real2sim/plugin/src/physicalai_mujoco_plugin/conveyor.py) (scoring in `_score_items`), `conveyor_demo.py` (built-in demonstrator). Plain MuJoCo render, no splat, so sim-only, not real2sim. | **ACT only** (`act-so101-conveyor-sort`, OpenVINO IR, state 6, `overview` + `gripper` 640x480, chunk 100x6) | `mj_so101_conveyor_belt` (100 ep, 149k frames, 30 fps, SO-101) | Needs a pi05 trained on that dataset first (Studio, ~100 ep; demonstrator can record more). Outcome is items sorted per episode: define binary success (e.g. all items correct) for the judge. Moving belt = timing-sensitive, likely good at exposing quantization latency/precision drift. |
| **openarm-vials** | No sim scene in this kit (no OpenArm profile in `profiles/`). Harness not public. | pi05 Lightning ckpts (`ckpts/v4mix_10k.ckpt`, `v4mix_8k`, `v4_scratch_14k`) + many OpenVINO exports (`*_ov_noisefix`, `*_ov_rtc_noisefix`) | real `openarm-vial-handling-v4` (202 ep, 16-DoF bimanual, 480x640); sim `openarm-vials-sim/v10` (555 ep, 240x320 / 200x320, different camera names) | Checkpoints are for the **real** robot. A sim benchmark needs the OpenArm vial sim from the author. Good for [real_robot_rank_plan.md](real_robot_rank_plan.md). |

## Real2sim scenes from the internet (arXiv + GitHub + HF, checked 2026-12-16)

Real scenes rebuilt in sim (splats / digital twins) whose sim scores were validated against the real robot.

| # | Benchmark | Sim / scenes | pi05 checkpoint | Calibration data | Fit |
|---|---|---|---|---|---|
| 1 | **SO-101 Bench** ([arXiv 2610.36420](https://arxiv.org/abs/2610.36420), [5hadytru/so101_bench](https://github.com/5hadytru/so101_bench)) | Isaac Lab twin of a real SO-101 setup (Isaac Sim 5.1, one RTX GPU). 4 tasks / 15 task-object cells, 138 objects (seen / unseen-instance / unseen-class), 916 eval episodes, public `tasks/val_set.jsonl` (135). Sim ranks = real ranks (Spearman 1.0). | `5hadytru/so101_bench_pi05`: **LeRobot format** (state 6, `wrist` + other cams 480x640), public | `5hadytru/so101_bench_sim` (3,629 sim demos) | **Best fit.** Evaluator already talks to a policy server over HTTP (`POST /act`), the same pattern as `real2sim_server.py`. Episodes come from a jsonl, so they map directly to cases. ../IsaacLab is checked out. |
| 2 | **PolaRiS** ([arXiv 2512.16881](https://arxiv.org/abs/2512.16881), [arhanjain/polaris](https://github.com/arhanjain/polaris)) | IsaacLab + neural reconstruction of real scenes (DROID Franka). 7 envs on `owhan/PolaRiS-Hub` (<2 GB): `block_stack_kitchen`, `food_bussing`, `move_latte_cup`, `nvidia_droid`, `organize_tools`, `pan_clean`, `tape_into_container`. Outcome = success + normalized progress. Tested on an RTX 3090 (policy + sim on one GPU). | `gs://openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris` (**OpenPI JAX**; DROID + 10% sim co-training). Maybe a PyTorch copy: `RLinf/RLinf-Pi05-RoboLab-droid-jointpos` (unverified). | DROID (subsample) | Strong: real2sim validated, served over the OpenPI websocket. Needs an OpenPI-to-Studio weight conversion and DROID joint-position I/O. |
| 3 | **YUBI-Real2Sim** ([arXiv 2610.17521](https://arxiv.org/abs/2610.17521), [airoa-org/yubi-real2sim](https://github.com/airoa-org/yubi-real2sim)) | **MuJoCo + 3DGS room**, the same recipe as the bucket-sort kit. Franka FR3 with bimanual YUBI grippers, dual 200° fisheye wrist cams. 3 scenes x 3 tasks; reproduces the real policy order in 8/9 comparisons. One 16 GB GPU. | `airoa-org/yubi-real2sim-policies` (**gated**, OpenPI JAX orbax: `pi05_box_bs`, `pi05_cup`, ...) | Not checked | Closest kit design. Needs gated access + JAX conversion. Fisheye views are a hard case for quantized vision. |
| 4 | **Genie Sim Benchmark** ([arXiv 2611.15020](https://arxiv.org/abs/2611.15020)) | Isaac Sim, AgiBot G1/G2. 22 real-sim robot-task pairs; task-specific **pi0.5** sim-real score correlation 0.97. | Not found on HF (`agibot-world` has no pi05) | AgiBot World | Ideal on paper, but the checkpoints look unreleased. Docker setup (Genie Sim v2.0/3.0). |
| 5 | **Real-to-Sim soft-body eval** ([arXiv 2511.04665](https://arxiv.org/abs/2511.04665), [kywind/real2sim-eval](https://github.com/kywind/real2sim-eval)) | 3DGS + PhysTwin, xArm7: rope routing, plush toy packing, T-block push. | pi0 only (`shashuo0104/pi0-insert-rope`, `pi0-pack-sloth`, `pi0-pusht`); same author has many real ALOHA pi05 runs | `shashuo0104/xarm7_insert_rope`, `xarm7_pack_sloth`, `xarm7_pusht` | Deformables: good stress test. Needs a pi05 trained on the small xArm7 sets. |
| 6 | **RoboShadow** ([arXiv 2612.09980](https://arxiv.org/abs/2612.09980), [CSCG-FIT/roboshadow](https://github.com/CSCG-FIT/roboshadow)) | SimPhysica (GPU rigid + SPH water + XPBD soft bodies), calibrated twin of a dual AgileX Piper bench. 51 RS-Exam tasks (L1-L3) + 9 RS-Shadow tasks rebuilt from real; many seeds. | None found | `CSCG-FIT/roboshadow-assets` (teleop recordings) | Hard tasks (mm precision, moving targets): high separation, but needs training. |
| 7 | **GSWorld** ([arXiv 2510.20813](https://arxiv.org/abs/2510.20813), [luccachiang/GSWorld](https://github.com/luccachiang/GSWorld)) | ManiSkill3 + Gaussian-on-mesh (GSDF): xArm6 (align, banana rotation, spoon on board), FR3 (align, pnp box, pour, stack). | None | `GqJiang/gsworld` assets | Fast ManiSkill sim; needs training and data generation. |
| 8 | **OpenArm V10 x pi0.5** ([la7miao7miao/openarm-pi05-isaacsim-rtc](https://github.com/la7miao7miao/openarm-pi05-isaacsim-rtc)) | Isaac Sim 6.0 real2sim bottle-to-bin + 3 held-out OOD scenes, TCP RPC policy server, async-delay eval. | pi05 (see the repo's `MODEL_ZOO.md`) | Its 301-episode real/sim corpus | Same robot as iMaxxgx's OpenArm vials; small hobby repo (0 stars), verify before investing. |

Also seen: RoboSnap ([robosnap/robosnap](https://github.com/robosnap/robosnap), DROID-Sim: 564 DROID scenes, a generator rather than a benchmark),
ReVeal (arXiv 2609.23910, humanoid, pi0.5 vs GR00T / SmolVLA, code not checked),
RobotArena ∞ (arXiv 2510.23571, video-to-sim + human feedback).

## Suggested order

1. **RoboCasa**: most of it already exists in the repo.
2. **SO-101 Bench**: real2sim-validated, LeRobot pi05 checkpoint, HTTP-served evaluator. Only IsaacLab setup.
3. **conveyor_sort**: same plugin/kit as bucket-sort, but train pi05 first.
4. **PolaRiS**: best real2sim credibility for a generalist pi05, after an OpenPI-to-Studio conversion.
5. **RoboTwin 2.0**: best robustness split.
6. **MetaWorld**: cheapest fast signal.
