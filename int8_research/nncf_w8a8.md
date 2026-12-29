# NNCF W8A8 for G4 (implemented: [pi05_nncf_ptq_libero.py](../pi05_nncf_ptq_libero.py))

Goal: add a G4 baseline that real INT8 kernels can execute: `nncf.quantize` with INT8 weights (one scale per output channel), INT8 activations (one scale per tensor) and NNCF's transformer mode. QuantVLA and Omega cannot run on INT8 kernels as configured, because they use one activation scale per input channel. See the G4 section of the [README](README.md).

Evaluation is torch fake-quant on CUDA in the sweep harness, like every other run. The plan includes no OpenVINO export.

## Why per-tensor activations matter

An INT8 GEMM computes $y_n = s^w_n \cdot s^x \sum_k x^q_k W^q_{nk}$ with an INT32 accumulator. That requires the activation scale $s^x$ to be the same for every $k$, so per tensor or per token works. A per-input-channel scale $s^x_k$ sits inside the sum, so the integer accumulation can't be done.

Checked on OpenVINO 2026.5 with NNCF 3.4, on a toy Linear→GELU→Linear model, by reading each FullyConnected node's input types in the compiled runtime model:

| Activation scale | CPU | GPU |
|---|---|---|
| per tensor (`nncf.quantize` default), weights per channel | i8 activations × i8 weights: INT8 GEMM | i8 activations × i8 weights: INT8 GEMM |
| per channel, through NNCF's own option | NNCF refuses: "incompatible with HW capabilities" on MatMul | same |
| per channel, FakeQuantize edited by hand | f32 activations × i8 weights: only the weights are compressed | f32 × f32 |

On that toy model, with a few channels given large outliers, per-tensor INT8 had a relative error of 0.09. SmoothQuant is NNCF's fix for this outlier problem, and it keeps the activations per tensor.

## What `ModelType.TRANSFORMER` changes (NNCF 3.4 source)

- **SmoothQuant runs first** (`post_training/pipeline.py`), with α = 0.95 for MatMul and convolutions turned off by default (`AdvancedSmoothQuantParameters`).
- **The default preset is "mixed":** symmetric INT8 weights, asymmetric INT8 activations (`min_max/algorithm.py`).
- **Activation × activation MatMuls are forced to symmetric.**
- **These ops are never quantized** (torch backend `get_ignored_metatypes`): Add, Power, Sub, Div, Mean, Sum, Max, ReduceL2, Squeeze, LayerNorm, GroupNorm, BatchNorm, AvgPool and the comparisons. Mul is also skipped unless the target device is SPR.
- **These patterns are never quantized:** the multi-head-attention output (softmax→matmul) and RoPE.
- **SmoothQuant skips weights used by more than one node** (`smooth_quant/algorithm.py`, "Skipping shared weights"). This matters for Pi0.5's action expert; see below.

## Runs

```toml
[[run]]
name = "g4_nncf_w8a8_sq"         # aligned scope: 252 layers (LLM + expert)
method = "nncf_ptq"
scope = "aligned"

[[run]]
name = "g4_nncf_w8a8_sq_vlm"     # PaliGemma LLM only (126 layers); action expert stays bf16
method = "nncf_ptq"
scope = "vlm"
```

The vlm run quantizes half as many layers as the others in G4. It is a reference row, like the g128 AWQ run in G2, not a comparison at the same budget.

## Implementation steps

1. **[pi05_quant_scope.py](../pi05_quant_scope.py):** add `VLM_RE`, the PaliGemma language-model half of `ALIGNED_RE` (q/k/v/o and gate/up/down, 126 layers). It matches Omega's `PALI_RE`.
2. **[pi05_nncf_wc_libero.py](../pi05_nncf_wc_libero.py):** turn two pieces that are inline today into functions. Weight compression keeps working unchanged.
   - `scope_ignored(model, example, regex)`, which ignores every node whose traced weight doesn't match the regex. It is the current aligned builder, now taking the regex as a parameter. It is needed because NNCF op names drop the ModuleList index.
   - `hook_predict(model)`, the `FunctionHookMode` wrapper around `predict_action_chunk`. NNCF's hooks only fire inside the wrapped `forward()`.
3. **New `pi05_nncf_ptq_libero.py`:**
   ```python
   def quantize(policy, scope="aligned", preset=None, sq_alpha=0.95, target_device="CPU"):
       regex = {"aligned": ALIGNED_RE, "vlm": VLM_RE}[scope]
       model = nncf.quantize(policy.model, nncf.Dataset(calib, lambda x: (x,)),
           model_type=ModelType.TRANSFORMER, preset=preset, target_device=TargetDevice(target_device),
           subset_size=len(calib), ignored_scope=scope_ignored(...),   # + validate=False
           advanced_parameters=AdvancedQuantizationParameters(
               smooth_quant_alphas=AdvancedSmoothQuantParameters(matmul=sq_alpha)))
       hook_predict(model)
   ```
   - **Calibration:** the 512 shared calibration frames, through the eval forward (prefix pass plus denoising steps), the same one weight compression already traces.
   - **Scope:** the ignored list is inverted (every node except the in-scope linears), so attention matmuls such as Q·Kᵀ and attention·V stay FP, as they do in QuantVLA and Omega.
4. **Audit:** add `check_nncf_ptq` to [test_pi05_quant_rank.py](../test_pi05_quant_rank.py). Per scope it checks:
   - weight quantizers with `(out, 1)` scales: 252 for aligned, 126 for vlm;
   - a single-value activation scale on every in-scope linear call;
   - no quantizers outside the scope, and none on the expert in the vlm run;
   - SmoothQuant scaling present on the PaliGemma layers.

   The usual audit checks also apply: every quantized module ran, a second probe is identical, and the output differs from FP but stays reasonable.
5. **README:** add both rows to the G4 table.

## Why the VLM-only run is the cleaner of the two

- **SmoothQuant covers its whole scope.** The LLM runs once per chunk (the prefix pass), so no weight is used by more than one node and SmoothQuant smooths all 126 layers.
- **One activation scale per layer.** There are no denoising steps in this scope.
- **It shows where the error comes from.** Comparing it with `g4_nncf_w8a8_sq` separates the VLM's share of the INT8 error from the expert's.

## Open decisions (aligned run only)

Taken: NNCF defaults for all three (no SmoothQuant on the expert, 10 activation scales per expert layer, preset "mixed"). Each is a `quantize()` argument or a small patch away if a later run needs the other option.

## Found while implementing (NNCF 3.4 torch)

- **`nncf.quantize` deep-copies the model**; two Pi0.5 copies don't fit a 24 GB GPU. The script quantizes in place.
- **SmoothQuant ignores `ignored_scope`** and also smoothed the 27 SigLIP layers (181 smoothing ops instead of 72). Patched to skip ignored nodes. Checked by diffing parameters: only the 126 PaliGemma projection weights change. The audit checks for 72 smoothing ops.
- **SmoothQuant fails on bf16** (its quantile goes through numpy). Patched to compute the scales in f32.
- **Noise must be a model input.** When the model samples it, NNCF treats the first step's expert layer-0 q/k/v input as a constant and leaves those 3 calls unquantized. Calibration passes noise in the batch, as the rollouts do.

The expert runs once per denoising step, so the traced graph has one node per step, all sharing each expert weight.

1. **SmoothQuant on the expert.** NNCF skips weights used by more than one node, so none of the 126 expert layers would be smoothed. Options:
   - accept that and document it; or
   - patch it the same way as the existing AWQ workaround in `pi05_nncf_wc_libero.py`: one smoothing scale per weight, from statistics combined across all steps.
2. **Expert activation scales.** Each step's node gets its own per-tensor quantizer, so there are 10 scales per layer. Options:
   - keep them: still a plain INT8 GEMM, but only if the deployed graph unrolls the denoising loop; or
   - merge them into one per layer (max over steps): the stricter choice, and deployable as a single graph.
3. **Preset.**
   - "mixed" (NNCF's transformer default, asymmetric activations, which OpenVINO supports); or
   - "performance" (symmetric activations, like QuantVLA and Omega).
