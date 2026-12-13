# Setting (user D-092, 12-13)
A fixed per-sequence (or per-pool) runtime memory budget M. As generation proceeds and output length t grows, KV (8 full-attention layers) and the GDN recurrent state (24 linear-attention layers, fp32 50.33 MB/seq) must be re-optimized so KV + state <= M at every t. Model: Qwen3.5-4B, weights fixed W4 (AWQ awqclipstd). Long-output bench: MATH (cap 16K), ZebraLogic; long-input: RULER / HELMET to 64K.

# Codecs available
- KV: KIVI g128 (K per-channel, V per-token, Hadamard, bf16 residual until group completes) at 4/3/2 bits; PK = progressive KV (PM-KVQ-style halving 16->8->4->2 on older tokens, per-layer block allocation, calibrated).
- State: GGA@4+PW (per-head mixed precision {2,4,6,8}+32 fp16 pivots, DP on writeback-adjoint sensitivity; PW = last 8 writes in FP8) = 5.78 b, 9.09 MB/seq. GGA@5/6+PW 10.0/11.4 MB. fp16 state was also poor. State compression is one-way in practice (cannot restore fp32 once encoded).

# Measured (vLLM 0.35 fake quant; packed engine for bytes)
- E-0100/E-0108 static grid: best static cell changes with output length / budget: K2S5 at <=50-80 MB, K3S5 at 60-150 MB, fp32 state above ~150-200 MB. Long input (RULER/HELMET up to 64K): all cells within 0.016 (64K 0.644-0.649) -> long input insensitive.
- State compression costs far more accuracy on long outputs than KV3 (E-0100: 24-43 points vs 1.8); GGA@5/6 does not close the gap (E-0109 ZebraLogic -0.11/-0.12 vs KV3 fp32).
- E-0110 (271 items): late switch LS (KV3, state fp32 until the reservation binds, then one-time encode to GGA@4+PW) beats K3S5 by +0.044..+0.077 at 100-150 MB.
- E-0111 (locked, 556 MATH 8-16K items x 3 seeds, budget 144.83 MB): LS .607 ~ PK .603 (+0.004 [-0.020,+0.028]) > LSP_pm (PK + late state switch) .553 > K3S5 .527 > K2 .430. Losses are cap hits (unfinished reasoning), not wrong answers. Verdict: switch policies retired, PK kept.
- E-0112 CPU byte replay: early state compression admits extra requests only under pool pressure, not at the full 74.8 GiB pool.
- Noise: KV4 vs KV3 paired MATH diff +0.013 [-0.022,+0.048]; deficit items do not overlap across state settings.
- Engine: packed state arms 4.3-4.6K tok/s vs KV arms 5.7-6.3K.
