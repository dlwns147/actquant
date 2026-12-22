# Agreed 2026-12-23 (literature round; two Codex rounds, first blind)
1. Finish E-0190 stage 3, frozen 3-point rule kept. DB7+RSR adopted, or build head costs from accumulated read error under actual RSR writes.
2. First joint measurement: {KV2, KV3} x {exact state, S7+RSR}; KV3 cells exist or are running, KV2 cells = 1,268 new generations. Read as a budget comparison first. Budget length 16,384 (6,000 reported beside).
   Reason (own arithmetic): exact fp16 state 25 MB + KV2 = 100.5 MB < S7 + KV3 = 116 MB at 16,384; crossover about 8,800 tokens. Neither side had named this control before round 2.
   Rule: exact/KV2 >= S7/KV3 -> it takes the 116 MB ceiling; S7 ahead by >= 3 points -> compressed state priority; else keep both. |difference-in-differences| >= 4 -> calibrate costs conditional on KV. No equivalence claim (half CI about 2.9).
3. One challenger, 634 generations: new S7 plan (if width cost was triggered) or S11/KV2 (needs >= 2 points over S7/KV2).
4. Reproduce Plane (2612.02307) under W4 / KV / 16,384 before a large joint optimizer; then per-layer KV + per-head state DP.
Novelty, narrowed: calibrating width costs with the deployed quantizer is NOT new (Optimal Brain Compression 2208.11580, RateQuant 2605.06675). Open as far as searched: per-head recurrent cost under deployed rounding with feedback, joint heterogeneous KV + state, judged on long generated answers.
Coordinator corrections: Shin (2611.38968) Table 1 does report GSM8K 0.555 for joint KV4+S6+EF; a reader summary of its section 8 conflicts, unresolved. Codex's "never evaluated on GSM8K" not taken.
Open: whether longer length favours a larger state (Coordinator predicted yes; Codex: not without measured returns).

## Correction after partner p5 (E-0190), verified in br184b.py stopq and out/ex/ex_00.jsonl
The "exact" arm (92.4 %) is an FP32 decode state (50.3 MB; KV2 + FP32 = 125.8 MB at 16,384, above the 116 MB ceiling) started from HX-quantized prefill. It is not the 25 MB FP16 control. Step 2 therefore needs:
(0) a real FP16 state path (stored in FP16 after every write, unquantized prefill), smoke on a short trace: dtype, prefill, bytes; (a) FP16/KV2 and S7/KV2, 1,268 generations, budget reading against S7/KV3;
(b) FP16/KV3, 634 more, needed for the interaction. The FP32 arm stays a diagnostic upper reference only.
