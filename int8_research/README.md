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
| `g4_w8a8.toml` | INT8 weights + INT8 activations | QuantVLA, Omega | Only these two quantize activations. |
| `g5_w4a8.toml` | INT4 weights + INT8 activations | QuantVLA, Omega (rotation block 64) | QuantVLA paper setting. |
| `g6_w4a4.toml` | INT4 weights + INT4 activations | QuantVLA, Omega (rotation block 64) | Omega paper setting; the hardest budget. |

Notes:
- **No NNCF GPTQ:** NNCF 3.4's torch backend rejects `gptq` (it is available on OpenVINO only). Omega covers GPTQ for the expert weights.
- **QVLA leaves 5 dead layers in FP:** these are the last LLM layer's q, o and MLP, which never reach the actions.
- **`a_bits = 16` in Omega means "activations off".**
