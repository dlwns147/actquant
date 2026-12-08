# Hybrid stack + baseline proposal (PI, 12-09; from litread.md of 261208-2229-hybrid-baselines and 261208-2245-hybrid-components)
Dev Qwen3.5-2B (6 full-attention layers), verdicts Qwen3.5-4B (8). Reference: BF16 weights, BF16 KV, FP32 running state (native-state row kept).
- W: AWQ W4A16 asym g32 on attention / MLP / GDN in_proj_qkv,z / out_proj; in_proj_a, in_proj_b, conv1d, A_log, dt_bias, norms, embeddings, LM head kept high precision (Qwen AWQ cards). Bits {2,3,4,8} per linear = allocation axis. Stronger recovery (AWQ+QAD 2607.04244) noted, not baseline (training).
- Attention KV: KIVI-style asym, K per channel / V per token, G=64, 64-token FP residual; K2V2 / K4V4 (+ group size axis). Stronger codec: centered Ruiz (2612.01267) as a codec option.
- Recurrent state: STEPQuant dual-axis g32 / grouped value-axis RTN; bits {4,6,8} per head.
- Short-conv state: BF16 (no low-bit standard; open).
Baselines at matched resident bytes (actual stored bytes incl. scales, residual buffers):
1. HybridQuant 2611.38968 (joint KV + state widths, uniform grouped, error feedback; Qwen3.5 0.8-9B; MIT, transformers 5) — the only published joint KV+state method.
2. GGA@4/@6 (+PW-S8 booked at its bytes) 2610.39931 — strongest state allocator (StateQuant code, Apache-2.0).
3. PACE-4/8 2610.29545 — matched-resident-cost state comparator (same repo).
4. Uniform AWQ-W4 + KIVI-K4V4/K2V2 + uniform state — the plain stack.
Gap: no published method allocates W + attention KV + state jointly at one byte budget; that is the project's contribution.
