# E-0187 stage 2 — does Q9 (deferred commit inside the PW queue bytes) win accuracy at equal bytes?

Stage 1 (results/stage1.json, frozen scorer): Q9 halves forced-window KL vs the deployed HX1017+quad at exactly 6,997,856 B (T 0.0213 -> 0.0089, gain +0.0124 [0.0103, 0.0146]; S 0.0189 -> 0.0100, +0.0089 [0.0074, 0.0106]). D4F (buffer funded by width) and Q1 fail. Head stats: Q9 error ratio by width 2b 0.94 ... 8b 0.13.

Question: does Q9 raise free-generation accuracy (MATH, ZebraLogic, cap 16,384) over HX1017+quad at equal measured bytes, and does it beat the published controls (GGA+PW, STEP, PACE) at the same bytes?

Design:
- Engine: packed generation engine with the Q9 kernel (r3 screen: bitwise equal at p=1; commits every 9 writes from the repurposed 8-slot fp8 queue; boundary checkpoint encoded with its error). Gate before scoring: 64-token parity of the engine Q9 path vs the stage-1 hook Q9 on 2 prompts (state error and logits within the r2 G2 tolerance), and measured peak state bytes = 6,997,856 B.
- Items: fresh, never used for selection: MATH and ZebraLogic sets disjoint from the E-0185 dev verdict 350 items and from all earlier tuning sets; size from the dev verdict: HX 79.7 vs exact 88.0 pooled (+8.3); Q9 removes ~58 % of forced KL, so a plausible accuracy gain is 2-5 pp; n = 730 MATH + 546 Zebra (the E-0181 frozen sets if unused for selection, else fresh), 1 seed, paired.
- Arms (equal bytes 6,997,856 B): HX1017+quad (incumbent), Q9+quad (ours), GGA+PW, STEP+PW, PACE (published, native implementations from E-0177). EX (exact state) as headroom reference on a 200-item subset.
- Primary: paired accuracy difference Q9 - HX pooled with bootstrap 95 % CI; secondary per task, caps, finished-wrong, length bins. Pass: CI lower bound > 0 pooled and no task below -2 pp.
- Latency: commit steps 1.2-1.6x a deployed step (r3 screen). Report packed peak bytes, ops, and comparative tok/s; stagger commits across heads (phase offset per head, bytes unchanged) only if tok/s falls below 6k/s per RTXPro6000.
- Mechanism follow-up (not a gate): Q9 gains are concentrated on wide heads (8b 0.13 vs 2b 0.94). A width re-allocation under Q9 (allocator re-run with Q9's per-width error law) is the natural next step after accuracy, as a separate prereg.

Cost: 5 arms x 1,276 items x ~16k tokens; on RTXPro6000 Slurm + gs14 (the E-0177 rate); estimate ~10 GPU-h of the remaining ~11 in budget; if it exceeds, run Q9 vs HX first (decisive), controls second (already measured vs HX in E-0177 at same bytes; reuse if same items and engine).
