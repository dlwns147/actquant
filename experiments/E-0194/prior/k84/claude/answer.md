```
VERDICT: GO
What is still open: whether per-head (rows kept × width), with width 0 allowed, beats GGA+PW's per-head width at equal packed bytes on W4 Qwen3.5. Size unknown: nobody has measured row-drop combined with low-bit width, so that equal-byte comparison against arm G is the first measurement.

Closest works:
- STEPQuant 2609.38169 (2026-09, html §method): row score "ω_i = E_cal[g_{t,i}²]", g_t = A_tᵀq_t. That is decay-propagated query energy times row reconstruction distortion. "each unit u is an entire head in Qwen and a key row in KDA". Same as our score and per-row widths (KDA only). Differs: no width 0; proxy cost, not measured damage; whole heads on Qwen.
- Corrected Fisher 2612.12939 (2026-12, Eq. 9, Tables 1/5): drops "rows of H_t" (key dim) per head under budget B, greedy. Its "state energy ×τ" baseline lost to Fisher at 30% keep: PPL 24.11 vs 18.88, 0-shot 53.35 vs 58.35. Same unit and budget. Differs: no bit widths; pruning and GGA quantization tested apart; GDN-1.3B and Qwen3.5-2B, short outputs.
- GGA+PW 2610.39931 (2026-10, Eq. 8, Eq. 22): cost per coordinate weighted by squared gradient, global DP over heads, widths {2,4,6,8}, 32 FP16 pivots. "Width 0" is not considered. 4B @44: 69.83 vs STEP+PW 63.67. Same measured-cost DP. Differs: the head is the unit; no rows dropped.
- SPARE 2611.07552 (2026-11, Eq. 7–8, Table 1): rotated basis, per-head rank by spectral energy. OLMo 61.55 vs uniform 60.02 vs DRRQR 45.71; outputs ≤48 tokens; FP32 state, no quantization.

Ids:
2612.12939 part (drops rows, no widths) | 2609.38169 part (score + row widths, no drop) | 2610.39931 part (DP, head unit) | 2611.38968 different (uniform widths) | 2611.07552 part (rotated basis, rank only) | 2612.28739 different (online SVD basis) | 2602.04852 part (key channels by L1/Wanda/Grad/DRRQR, no quantization; read to 100K chars) | 2610.36617 different (Mamba-2 basis) | 2612.02307 different (value basis) | 2602.02195 different (whole heads) | 2508.15212, 2025.emnlp-main.1584 / 2508.02215 different (KV channels; query×key score is the KV analogue) | 2610.29545, 2609.38166, 2610.15709 different (codec, not allocation) | 2612.01267 different (row/column scales) | DASC 2608.30386 part (drops state units by retention horizon, no widths; abstract only, web only).

Is the need real: yes. Serving under a cap with a 2-bit state floor (GGA+PW at .50 puts all heads at 2 bit). Today people pick per-head widths (GGA+PW, STEPQuant + pivots) or prune rows (Corrected Fisher), never both. Corrected Fisher at 50% keep stays close to dense on retrieval (Avg 38.25 vs 37.54; RULER2K 45.30 vs 47.10). So "half the rows at 4 bit" vs "all rows at 2 bit" is a real trade nobody has measured.

What to compare against: GGA+PW (arm G) with its pivots. Also add Corrected Fisher row-drop + GGA widths, and STEPQuant's ω as the row score. Corrected Fisher's result warns that an energy score can lose to Fisher/gradient on language quality.

Settings:
- Calibration window: GGA 4-bit on GDN, Avg 35.22 with a 2K window vs 37.64 with 32K. The c(τ,W)² correction recovers 36.63 (2612.12939 Table 5). Matters for any measured-damage table.
- FP16 pivots: STEPQuant protecting 1.39% of heads gives +6.70 points at 4 bit; GGA uses 32 pivot heads. Our menu lists no pivot arm.
- Weights: every source uses BF16; ours W4 (user).
- Error feedback: 2611.38968, 6-bit state .105 → .560 GSM8K with it (left out here, reason given).
- Others (items, cap, KIVI window, sampling = inherited OPEN, metric) are not set by these papers.

Not seen in full: DASC (abstract only), the 2612.12939 PDF (read via html), STEPQuant App. C.2 (beyond 100K chars).
```
