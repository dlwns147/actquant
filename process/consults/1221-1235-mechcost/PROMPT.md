# Consult: from the E-0184 mechanism to a benchmark-free per-head state width cost
Goal (charter G-80): Qwen3.5-4B hybrid (24 GatedDeltaNet layers x 32 heads, AWQ W4, KIVI K3 g128), per-head state width from {2,3,4,6,8}
(PW-S8 codec + our quad subtractive dither on 2-bit heads), long output (MATH, ZebraLogic, cap 16,384). Need OUR cost model (benchmark-free;
accuracy is the verdict only) whose DP plan beats HX1017+quad (6,997,856 B) and published GGA Eq. 8 / STEP / PACE at equal measured bytes.
Files: E-0184 findings (exp1_*, exp2_*, d1_*, exp3_*). Summary of what they establish:
- No-stop and format loss are both driven by CURRENT per-write codec error, not by accumulated history, thinking text or KV
  (sustained stop/start flips both ways; donor damage is future-only; stopping quantisation at the first answer token restores ZebraLogic format 27%->100%).
- Location: no-stop sits in GDN layers 10-14 (11,12,14 carry 85 % of rescue on DB7, reproduced on 200 non-benchmark prompts); format loss also needs layers 20-23.
  Same bytes in 17-23 do nothing for no-stop; taking them from layers 4-6 high-width heads loses the gain (future writes), 0-3 cheaper but only half kept.
- Open anomaly: stopping quantisation on ALL layers rescues less than only 11,12,14 on batch-a (+6.0 vs +11.5 pp, diff +5.5 [1.0,10.5]); exact-state path verified bitwise.
- Ruled out as our cost: gradient-of-</think> and label-gradient costs (circular/benchmark), Eq. 8-type swaps all lost to HX1017 under quad (E-0182), B2 (format loss).
The PI answers separately, blind. Answer in Korean, plain terms; web search allowed; real links for every prior.
Give: (1) what mechanism best explains why mid layers 10-14 control termination and late layers 20-23 control format, and the all-layer < subset anomaly,
with the nearest published evidence (layer-wise roles in LLMs, termination/EOS circuits, recurrent-state sensitivity, noise injection studies);
(2) 2-3 candidate benchmark-free per-head cost formulas that would capture "per-write error x downstream sensitivity x location", each with its theory,
what it needs to measure (calibration text only, no task labels), cost to compute, and how it differs from GGA Eq. 8 and HX1017's rule;
(3) for each, a cheap falsification test using existing E-0184 data (does it rank layers 11,12,14 / 4-6 / 20-23 correctly) BEFORE any DP plan;
(4) your recommendation of which to try first and what would make you abandon the per-head cost route.
