# Pi0.5 quantization groups

Each TOML compares methods only against others with the same precision budget. Comparing int8 with int4, or group-128 with per-channel, mostly measures the budget rather than the method.

Common to all groups:
- **Scope** (`aligned = true`, [pi05_quant_scope.py](../pi05_quant_scope.py)): q/k/v/o and gate/up/down of the PaliGemma LLM and the action expert (252 layers). Omega uses this scope natively.
- **Benchmark:** libero_10, 50 episodes per task (500 cases; raise `num_episodes` and rerun to continue an undecided group), seed 42, alpha 0.1, with shared per-episode diffusion noise. All runs are paired.
- **Output:** a shared `out_dir`, so the case order is computed once, and cases already in a run's `.jsonl` are reused (`fp` runs only the cases it is missing).

Run from the repo root: `env/bin/python pi05_quant_rank.py int8_research/<file>.toml`

| File | Budget | Methods | Why |
|---|---|---|---|
| `g1_w8a16.toml` | INT8 weights, FP activations | NNCF RTN, QVLA avg 8, QuantVLA w8a0, Omega w8a16 | Easiest budget; checks whether any method beats plain RTN at 8 bits. |
| `g2_w4a16.toml` | INT4 weights, FP activations | NNCF RTN per-channel, NNCF AWQ+SE g128, QVLA avg 4, QuantVLA w4a0, Omega w4a16 | Main weight-only comparison. The g128 AWQ run is a reference for NNCF's best torch recipe; it has finer granularity, so it is not strictly comparable. |
| `g3_mixed_w6a16.toml` | ~6 average bits, mixed int4/int8 | NNCF ratio 0.5 (Hessian), QVLA avg 6 | Per-layer mixing (NNCF) vs per-channel mixing (QVLA) at equal average bits (avg bits = 8 − 4·ratio). |
| `g4_w8a8.toml` | INT8 weights + INT8 activations | QuantVLA, Omega, NNCF PTQ (aligned, PaliGemma only) | QVLA is weight-only. |
| `g5_w4a8.toml` | INT4 weights + INT8 activations | QuantVLA, Omega (rotation block 64) | QuantVLA paper setting. |
| `g6_w4a4.toml` | INT4 weights + INT4 activations | QuantVLA, Omega (rotation block 64) | Omega paper setting; the hardest budget. |

## G2 configuration (`g2_w4a16.toml`)

| Run | Method | Weights | Granularity | Activations | Calibration | Layers compressed (of 252) |
|---|---|---|---|---|---|---|
| `fp` | none | bf16 | – | bf16 | – | 0 |
| `g2_nncf_int4_sym` | NNCF RTN | INT4 sym | per output channel | bf16 | none | 252 (`all_layers`, so no INT8 fallback) |
| `g2_nncf_int4_sym_g128_awq_se` | NNCF AWQ + scale estimation | INT4 sym | group 128 | bf16 | 512 frames | 252 |
| `g2_qvla_w4` | QVLA greedy bit allocation | per row {0, 4, 8, 16}, 4.0 average, ≤1% pruned | per row | bf16 | 512 frames (action gradient) | 247 (5 dead layers stay FP) |
| `g2_quantvla_w4` | DuQuant rotation + ATM | INT4 sym in a rotated basis (block 64) | per row | bf16 (`act_bits = 0`); ATM is on by default | 512 frames (ATM stats: one FP pass and one quantized pass) | 252 |
| `g2_omega_w4` | expert: SVD-Hadamard + RTN with MSE-searched scales; PaliGemma: DuQuant | INT4 sym | expert: per row × 128 columns; PaliGemma: per row | INT16 fake-quant, p99.9 clipping | 10 frames | 252 (126 expert + 126 PaliGemma) |

Layers outside the aligned scope (vision tower, embeddings, norms, heads) stay bf16 in every run.

## G4 configuration (`g4_w8a8.toml`)

| Run | Method | Weights | Weight granularity | Activations | Calibration | Layers compressed (of 252) | Runs on an INT8 GEMM as configured? |
|---|---|---|---|---|---|---|---|
| `fp` | none | bf16 | – | bf16 | – | 0 | – |
| `g4_quantvla_w8a8` | DuQuant rotation (block 64 in/out, no permutation) + ATM (on by default) | INT8 sym, in a rotated basis | per row | INT8, static p99.9 scale per input channel, taken from the first 32 forward calls of each layer | 512 frames for ATM stats; activation scales come from the start of the quantized pass | 252 | **No.** The activation scale is per input channel. The weight side and ATM would work: per-row weight scales, online block-64 rotations, and output scales that fold in. |
| `g4_omega_w8a8` | expert: SVD-Hadamard rotation with permutation (block 64) + RTN with MSE-searched scales; PaliGemma: DuQuant SVD-Hadamard with permutation (block 64) | INT8 sym | expert: per row × 128 columns; PaliGemma: per row | INT8, p99.9 scale per input channel; expert has one scale per denoising step, PaliGemma has one static scale | 10 frames | 252 (126 expert + 126 PaliGemma) | **No.** The activation scale is per input channel. The expert weights would also need a group-wise kernel, because their 128-column groups split the dot product. |
| `g4_nncf_w8a8_sq` | `nncf.quantize`, `ModelType.TRANSFORMER`, default preset (mixed): SmoothQuant (α 0.95) on PaliGemma, then min/max | INT8 sym | per row | INT8 asym, static scale per tensor; expert has one quantizer per denoising step | 512 frames | 252 (SmoothQuant only on the 126 PaliGemma; NNCF skips it for the expert, whose weights are shared across steps) | **Yes.** Per-row weight scales and per-tensor activation scales. |
| `g4_nncf_w8a8_sq_vlm` | same, PaliGemma LLM only | INT8 sym | per row | INT8 asym, static scale per tensor | 512 frames | 126 (PaliGemma; expert stays bf16) | **Yes**, for the PaliGemma layers. |

QVLA is weight-only, so it is not in this group. The NNCF runs use [pi05_nncf_ptq_libero.py](../pi05_nncf_ptq_libero.py) (plan: [nncf_w8a8.md](nncf_w8a8.md)); they are the INT8-kernel baseline.

**Why the INT8 kernel doesn't apply:** an INT8 GEMM computes $y_n = s^w_n \cdot s^x \sum_k x^q_k W^q_{nk}$ with an INT32 accumulator. That only works if the activation scale $s^x$ is the same for every $k$ (per tensor or per token).

Both runs instead use a scale per input channel, $s^x_k$. That scale sits inside the sum, so the integer accumulation cannot be done. Folding $s^x_k$ into $W$ gives a different weight grid from the one that was evaluated (see the strict xfail in the method tests).

So these runs measure fake-quant accuracy that is an upper bound on what an INT8 kernel would get. A per-token or per-tensor activation scale would make them runnable on INT8 kernels.

Checked on OpenVINO 2026.5 with NNCF 3.4, on a toy Linear→GELU→Linear model, by reading each FullyConnected node's input types in the compiled runtime model:

| Activation scale | CPU | GPU |
|---|---|---|
| per tensor (`nncf.quantize` default) | i8 activations × i8 weights: INT8 GEMM | i8 activations × i8 weights: INT8 GEMM |
| per channel, via NNCF option | NNCF refuses: "incompatible with HW capabilities" on MatMul | same |
| per channel, FakeQuantize edited by hand | f32 activations × i8 weights: weight-only decompression, no INT8 GEMM | f32 × f32 |

## G6 configuration (`g6_w4a4.toml`)

This is the G4 configuration with 4 bits in place of 8. Neither method's code branches on bit width beyond `bits <= 0` (off) and `bits >= 16` (off), so only `qmax` changes. Rotation block, calibration, and scale granularity are unchanged.

| Run | Method | Weights | Weight granularity | Activations | Calibration | Layers compressed (of 252) | Runs on an integer GEMM as configured? |
|---|---|---|---|---|---|---|---|
| `fp` | none | bf16 | – | bf16 | – | 0 | – |
| `g6_quantvla_w4a4` | DuQuant rotation (block 64 in/out, no permutation) + ATM (on by default) | INT4 sym, in a rotated basis | per row | INT4, static p99.9 scale per input channel, taken from the first 32 forward calls of each layer | 512 frames for ATM stats; activation scales come from the start of the quantized pass | 252 | **No.** The activation scale is per input channel, as in G4. There is also no INT4×INT4 kernel in OpenVINO (see below). |
| `g6_omega_w4a4` | expert: SVD-Hadamard rotation with permutation (block 64) + RTN with MSE-searched scales; PaliGemma: DuQuant SVD-Hadamard with permutation (block 64) | INT4 sym | expert: per row × 128 columns; PaliGemma: per row | INT4, p99.9 scale per input channel; expert has one scale per denoising step, PaliGemma has one static scale | 10 frames | 252 (126 expert + 126 PaliGemma) | **No.** Same reasons as G4: per-input-channel activation scales, and 128-column weight groups. There is also no INT4×INT4 kernel in OpenVINO. |

Even with a per-tensor activation scale, W4A4 would not run as INT4 in OpenVINO. Checked with the same toy model:

| Setting | NNCF | OpenVINO CPU and GPU |
|---|---|---|
| `nncf.quantize` with 4-bit weights and/or activations | refuses ("incompatible with HW capabilities"), for w4a4, w8a4 and w4a8 | – |
| W8A8 FakeQuantize edited by hand to 16 levels (per tensor) | – | i8 activations × i8 weights: the INT8 GEMM runs on a 4-bit grid (rel. error 0.37 vs 0.023 for W8A8). This has INT8 speed and memory, not INT4. |

So in OpenVINO, G6 can at best match the speed of an INT8 W8A8 model, at 4-bit accuracy. Real INT4×INT4 GEMMs exist on other hardware (e.g. NVIDIA tensor cores), but the per-input-channel activation scales would block them too.

Notes:
- **No GPTQ anywhere:** NNCF 3.4's torch backend rejects `gptq` (it is available on OpenVINO only). Omega calls `gptq_quantize_weight` with `err_comp_gamma=0.0`, which turns off error compensation. Its expert weights are therefore RTN with MSE-searched scales per row per 128-column block (the Omega builder's `--use-rtn` path).
- **QVLA leaves 5 dead layers in FP:** these are the last LLM layer's q, o and MLP, which never reach the actions.
- **`a_bits = 16` in Omega means "activations off".**
