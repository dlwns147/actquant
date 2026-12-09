# E-0063 — feasibility check for C-0151 (zero-byte unbiased rounding vs error feedback for GDN integer states)
kind: feasibility (PARK from the value gate; no win / kill predictions; not a result on C-0151)
source: scouts/261209-0900-hybrid-alloc-FwXU K3 (Codex PARK strong; Claude PASS moderate)

## Question it prepares
C-0151: on Qwen3.5 (GatedDeltaNet hybrid), is the 8-bit RTN recurrent-state collapse on GSM8K a sub-step update-erasure
bias that a zero-byte unbiased (Weyl low-discrepancy dither) rounding removes, recovering >= 80% of error feedback's
(EF) gain, or does EF's stored residual carry it (delta-rule non-diagonal transitions undo the dither's cancellation)?

## What this check measures (development data only; no verdict items touched)
1. Units: eligible fresh GSM8K test items (not used in E-0054); the verdict pool of 300 is drawn by a fixed seed and
   NOT run here. Dev items: 40 items from the GSM8K train split.
2. Gap sizing: recompute E-0054's RTN-8 vs EF-8 vs fp gap from E-0054's stored rows with capped (unfinished) outputs
   scored wrong; report cap-hit rates per arm. The verdict n depends on this gap.
3. Comparators at matched bytes: on the 40 dev items, Qwen3.5-4B, state-only quantization (W, KV BF16), thinking mode,
   4096-token cap: RTN-8, Weyl-8, EF-8 (8 + 16-bit residual), EF-6+2 (6-bit + 2-bit residual = 8 b), PACE-4/8 (E-0054
   implementation) and Weyl-6.44 (mixed 6/7-bit at PACE's bytes). Report accuracy, cap hits and the MEASURED resident
   state bytes per arm (scales included). This states whether a faithful equal-byte comparator exists and how far apart
   the arms are on dev data (attainable precision), not who wins.
4. Throughput per arm on gs15 (tokens/s, GPU-h for 300 items x arms), so the prereg budget uses measured pace.
5. Re-derivation inputs: per-head (s/delta)^2 on 32 WikiText segments (step s vs typical per-step state update delta),
   and the gating decay statistics needed for the RTN dead-zone term (gate review point 1).

## Decision after it
A prereg for C-0151 is written only if (a) the RTN-8 gap with capped outputs scored wrong is >= 0.10 (else the
question is moot on 4B; try 2B or 9B), (b) every arm runs within measured bytes as specified, (c) 300 items x arms fit
<= 64 GPU-h at measured pace.
