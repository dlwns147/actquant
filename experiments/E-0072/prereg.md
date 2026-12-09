# E-0072 — feasibility check for C-0155 (6-bit GDN state: rounding bias x scale-state feedback, zero-byte fix)
kind: feasibility (PARK from the value gate; no win / kill predictions; not a result on C-0155)
source: scouts/261209-1530-dense-wkv-mQfg K1 (Codex PARK strong; Claude PARK moderate). Where: gs15 GPU 2; <= 6 GPU-h.

## What this check measures (GSM8K TRAIN dev items only: E-0067's 100 dev ids; Qwen3.5-4B; thinking, E-0064 sampler and
## token-level scorer, cap 8,192 read also at 4,096; weights / KV BF16; only the GDN state quantized, conv state BF16)
1. Claude's condition: fixed-width 6-bit and 7-bit state, rounding RTN vs Weyl (E-0064 index-recomputed phase, float64
   phase arithmetic), with E-0064's per-store dynamic scale. Does Weyl fail below 8 b here too (looping / cap rate up,
   accuracy not above RTN)? Report accuracy, cap, loop rate, paired discordances.
2. Scale-state feedback (arXiv:2610.15139): the same 6-bit arms with an anchored persistent scale (scale fixed per head
   from a calibration pass on 32 WikiText windows, clipped writes counted), RTN and Weyl: 4 cells {dynamic, anchored}
   x {RTN, Weyl}. Report the clip rate and the per-head scale drift under the dynamic scale.
3. Comparators at near-equal bytes: PACE48 (6.44 b, E-0064 arm) and GGA@44+PW-S8 (5.78 b, E-0067 arm) on the same items
   (reuse E-0067's dev outputs where the arm and items are identical).
4. Bytes per arm (scales included), throughput, projected GPU-h for 300 test items x the arms at 16K (Q-014).

## Decision after it
A prereg for C-0155 is written only if (a) anchored-scale + Weyl at 6 b reaches within 0.05 of fp on dev with fewer
bytes than PACE48, and (b) the 2x2 shows both terms (dynamic->anchored and RTN->Weyl each change accuracy or cap rate
by >= 0.05 in some cell), and (c) 300 x arms fits <= 64 GPU-h. Otherwise C-0155 parks with the numbers.
