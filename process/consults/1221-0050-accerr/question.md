# User questions (2026-12-21 00:4x-00:5x, Korean, translated)
1. "To find this accumulated (state-quantization) error, is there nothing applicable other than the gradient?"
2. "Is dither being considered now, or is it left out?"
Context: the user asked the PI to "go through the process" (blind Codex exchange first, D-155) before any direction is set.

# Facts the PI states (check them against the files)
- The replay (rep178/rep179) already measures accumulated error forward: readout error d = W_h(gn(o_w,h) - gn(o32_h)) every 32 writes.
  The gradient only weights d by output sensitivity. Gate (finding_gate1-3.md): 16 equal-byte plans, truth = E-0172 missing-exit
  share (nearest rounding, 512 non-benchmark prompts x 2 seeds), 63 resolved pairs: C2 49/63, label-grad (template+W4) 46/63,
  Fisher/JSD 39/63, flat |d| 38/63, published Eq. 8 25/63. Exploratory: variants chosen on the same 16 plans (check_c2/c3).
- Magnitude-only costs were weak: flat 38/63; B1 (endpoint growth) as a DP plan collapsed MATH to 23.5 % (E-0178 PoC);
  B2 (flat x per-layer boundary sensitivity) +6.2 MATH but Zebra -61.7 (prompt-format loss).
- Dither: quad (subtractive dither on the 2-bit width) is the deployed codec bar (E-0173, E-0177: large MATH gains, Zebra finished
  accuracy unchanged at HX1017); E-0178 PoC/confirmation ran with quad. But the gate truth (E-0172) was measured under nearest, so
  costs were priced with nearest; pricing with quad lowered every cost's score. No equal-byte truth under quad exists.
