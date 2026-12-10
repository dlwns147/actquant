# E-0082 — can a KV-exposure term change a state-bit allocation? (C-0154 method follow-up, feasibility)
kind: feasibility (no win / kill predictions). Where: CPU, then gs15 GPU 3; <= 5 GPU-h.

## Why
E-0070's registered action on HOLD with PRICE on both sources: compare a KV-exposure term with GGA, PACE and fixed
early-layer protection at matched bytes. Before that costs GPU-days: GGA's future-loss gradient already includes the KV
path to first order (both gates), and at >= 5.78 b/value every codec already ties FP on 4B (E-0067, E-0068).

## What it measures (Qwen3.5-4B, development data only: E-0069's 64 documents, E-0067's GGA plan)
1. CPU: bits GGA@44 gives each layer's heads (mean, min, share at 8 b / FP16), layer 0 against the rest; PACE48's
   eight-bit masks per layer.
2. GPU: for each GDN layer l, its state at GGA@44's own widths for steps [0, 1024), released to FP; excess NLL in
   [256, 1024) after release, split into KV-removable R_l (E-0070's KV-row repair) and the rest. Paired over documents.
3. Re-allocation at GGA@44's exact byte count: score = GGA's cost + lambda x R_l per byte, lambda in {1, 10} fixed
   now, scaled so that lambda = 1 equates total R with total GGA cost. Which heads change width? Also: fixed layer-0
   protection at equal bytes.
4. Held-out check on 32 of the 64 documents: teacher-forced decode NLL of GGA@44, the two re-allocations and layer-0
   protection, all heads quantized together.

## Decision after it (fixed)
Continue to a method prereg only if a re-allocation lowers held-out NLL against GGA@44 AND against layer-0 protection
(paired 95% interval below 0 for both). If GGA already gives layer 0 its highest widths and no re-allocation wins, the
method route closes and C-0154 stays a mechanism result.
