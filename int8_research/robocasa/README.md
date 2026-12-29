# Pi0.5 G2 / G4 on RoboCasa

These configs run the G2 (INT4 weight-only) and G4 (INT8 weights and activations) comparisons from
[../README.md](../README.md) on RoboCasa365 kitchen tasks. The checkpoint is `lerobot/pi05_robocasa`. There is one
sweep per target task group.

The method settings are the same as in [../g2_w4a16.toml](../g2_w4a16.toml) and [../g4_w8a8.toml](../g4_w8a8.toml).
The aligned scope and the per-method details are in the G2 and G4 tables of the parent README.

## Configs

| Config | Task group | Tasks | Cases (50 episodes per task) | `round_size` | `out_dir` |
|---|---|---|---|---|---|
| `g2_atomic_seen.toml`, `g4_atomic_seen.toml` | `atomic_seen` | 18 | 900 | 18 | `runs_atomic_seen` |
| `g2_composite_seen.toml`, `g4_composite_seen.toml` | `composite_seen` | 16 | 800 | 16 | `runs_composite_seen` |
| `g2_composite_unseen.toml`, `g4_composite_unseen.toml` | `composite_unseen` | 16 | 800 | 16 | `runs_composite_unseen` |

- **Case limit.** Every config plays all of its group's cases. Case `"t/e"` is episode `e` of task `t`, reset with
  seed `42 + e`. A sweep stops early only when the judge has decided every pair. To extend a sweep, raise
  `num_episodes` and rerun it. Cases that are already played are reused.
- **Shared `out_dir`.** G2 and G4 for the same group write to the same `out_dir`, so `fp` is played only once. The
  sweep that runs second reuses those episodes. `order.json` records the checkpoint, seed, task list, split,
  `obj_registries`, `prompt` and calibration tag. If any of these changes, the sweep refuses to resume, so use a new
  `out_dir`.
- **GPUs.** G2 has 6 runs on 6 GPUs and G4 has 5 runs on 5 GPUs. Each worker stays resident and quantizes once. With
  fewer GPUs, the workers restart and requantize every round. `sequential_load = true` makes workers load the model
  one at a time.

## Runs

| Config | Runs |
|---|---|
| G2 (INT4 weights, bf16 activations) | `fp`, `g2_nncf_int4_sym` (RTN per-channel), `g2_nncf_int4_sym_g128_awq_se` (AWQ+SE, group 128, not strictly comparable), `g2_qvla_w4`, `g2_quantvla_w4`, `g2_omega_w4` |
| G4 (INT8 weights and activations) | `fp`, `g4_quantvla_w8a8`, `g4_omega_w8a8`, `g4_nncf_w8a8_sq` (aligned scope), `g4_nncf_w8a8_sq_vlm` (PaliGemma only) |

The LIBERO G4 config has no `fp` run, because it shares an `out_dir` with G2. Here `fp` is listed in G4 as well, so
G4 is also ranked against full precision.

## Task groups

The lists come from robocasa's `dataset_registry.TARGET_TASKS`. Each sweep's `order.json` records the list it
actually resolved. The checkpoint was trained on `lerobot/robocasa_target_human_unified`, which has 50 tasks: all three
groups. So "unseen" means held out of RoboCasa's pretraining, not unseen by this model.

| Group | Max steps per episode | Tasks |
|---|---|---|
| `atomic_seen` | 450–1050 | CloseBlenderLid, CloseFridge, CloseToasterOvenDoor, CoffeeSetupMug, NavigateKitchen, OpenCabinet, OpenDrawer, OpenStandMixerHead, PickPlaceCounterToCabinet, PickPlaceCounterToStove, PickPlaceDrawerToCounter, PickPlaceSinkToCounter, PickPlaceToasterToCounter, SlideDishwasherRack, TurnOffStove, TurnOnElectricKettle, TurnOnMicrowave, TurnOnSinkFaucet |
| `composite_seen` | ~1350–4350 | DeliverStraw, GetToastedBread, KettleBoiling, LoadDishwasher, PackIdenticalLunches, PreSoakPan, PrepareCoffee, RinseSinkBasin, ScrubCuttingBoard, SearingMeat, SetUpCuttingStation, StackBowlsCabinet, SteamInMicrowave, StirVegetables, StoreLeftoversInBowl, WashLettuce |
| `composite_unseen` | ~1200–4350 | ArrangeBreadBasket, ArrangeTea, BreadSelection, CategorizeCondiments, CuttingToolSelection, GarnishPancake, GatherTableware, HeatKebabSandwich, MakeIceLemonade, PanTransfer, PortionHotDogs, RecycleBottlesByType, SeparateFreezerRack, WaffleReheat, WashFruitColander, WeighIngredients |

Episodes end early on success. The composite episodes are 2–5 times longer than atomic ones, so run `atomic_seen`
first.

## Benchmark settings

These are set in [rank_robocasa.py](../../rank_robocasa.py). They come from the checkpoint's config and the dataset's
`info.json`; the library defaults are different.

- **Cameras, in the preprocessor's image order:** `robot0_agentview_left`, `robot0_eye_in_hand`,
  `robot0_agentview_right`.
- **State, 16 values:** base position (3), base rotation (4), relative end-effector position (3), relative
  end-effector rotation (4), gripper qpos (2).
- **Action, 12 values:** base motion (4), control mode (1), end-effector position (3), end-effector rotation (3),
  gripper close (1).
- **Objects:** `obj_registries = ["lightwheel"]`. Objaverse needs the extra asset download, and sampling from a
  registry whose assets are missing crashes.
- **Prompt:** `prompt = "lang"` (the default) sends the gym's `ep_meta["lang"]`. `prompt = "task"` sends the class name
  (for example `CloseFridge`), which is what the training set's `tasks` column holds. Phase 0 decides which to use. Set
  it before the first run of a group, because it is part of `order.json`.
- **Calibration:** `calibration.RoboCasa` uses 512 frames of the training set, balanced across its 50 tasks (about 10
  per task). It is shared by all groups. The frames are streamed once and cached in
  `~/.cache/pi05_calibration/robocasa_<tag>.npz`.
- **Memory:** each task's MuJoCo kitchen is closed after its episode. Only one is alive per worker.

## Setup and run

RoboCasa needs robosuite master, but `env/` has LIBERO's robosuite 1.4. It therefore runs in its own venv,
`env-robocasa/`. The full steps are Phase 0 of [robocasa_eval_plan.md](../../robocasa_eval_plan.md). In short:

```bash
uv venv env-robocasa --python 3.12
(cd library && VIRTUAL_ENV=../env-robocasa uv sync --active --extra xpu)
source env-robocasa/bin/activate
bash library/scripts/benchmark/install_robocasa.sh            # robocasa + robosuite master
uv pip install nncf openvino av filelock                      # what the pi05_*_libero methods import
# then download the RoboCasa assets: tex, tex_generative, fixtures_lw, objs_lw
```

Run from the repo root. Workers use the interpreter that started the sweep.

```bash
MUJOCO_GL=egl env-robocasa/bin/python pi05_quant_rank.py int8_research/robocasa/g2_atomic_seen.toml
MUJOCO_GL=egl env-robocasa/bin/python pi05_quant_rank.py int8_research/robocasa/g4_atomic_seen.toml   # reuses fp
```

## Before the full sweeps (Phase 0)

- **FP parity:** run a few full-precision episodes per task and compare the success rate with the published
  `lerobot/pi05_robocasa` numbers. A wrong state, action or camera order silently lowers FP, and no error is raised.
- **Determinism:** the same seed must give the same kitchen layout in every process, because cases are paired across
  runs.
- **Prompt:** compare `lang` with `task` on FP, as described in the plan.
- **Composite FP success:** if FP rarely succeeds on a composite group, every method fails the same way and that
  sweep cannot rank anything.
- **Imports:** the method modules import LIBERO's benchmark at module top. Check that they import in `env-robocasa`,
  which has no LIBERO.

Unit test, which needs no robocasa:
`env/bin/python -m pytest test_rank_robocasa.py test_calibration.py`.
