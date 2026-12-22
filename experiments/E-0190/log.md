# E-0190 (lab investigation)
- Question: At the same 7 MB, does placing state bits along the key-side directions that future reads use (fixed calibrated rotation per key head, different widths for rotated row groups, every row kept) cut the state damage more than whole-head widths, and does that survive in long-generation accuracy?
- Goal line: novel, theory-grounded methods that allocate the runtime memory (joint KV + recurrent-state optimization on hybrid models), better long-generation results than the strongest published state methods at equal measured memory
- Budget: 24 GPU-h
- Opened: 2026-12-22 23:00

## Notebook
- 2026-12-22 23:00 ideas i1 started, blind, input only: decision=Claude Opus, design=Claude Fable, outside=Codex astra -> experiments/E-0190/ideas/i1/<angle>/answer.md; note what you take, set aside and why
- 2026-12-22 23:04 ideas i1 read (3 answers). Taken: read-shaped rounding (design) + coordinate rows' errors at fixed widths (outside) + Gramian weight with lifetime (decision). Set aside: my rotation + widths per row group: donor bits pay for it, the trade E-0188 lost. plan.md written; stage 0 code goes to an Opus agent.
- 2026-12-22 23:06 prior-work check: nearest = BDR 2610.15709 (rounding direction from the write, not from reads); error feedback 2611.38968 needs a 16-bit residual per element. Read-weighted rounding of a rewritten state not found. BDR added as a control after a stage-0 pass.
- 2026-12-22 23:17 partner p1 (plan): both points taken. (1) RAND -> FLIP (DWD), because RAND's weights differed from W's; (2) independent vs accumulated write error for HX and RSR-W. First GPU run waits for this code.
- 2026-12-22 23:27 run E-0190-r1 started (1 GPU x 0.3 h, code 3c53a79b682931fd): stage 0: GPU tests, bases + raw-row statistic, 1-history smoke
- 2026-12-22 23:29 partner p2 (code): taken. Two separate CIs cannot show cancellation; cross190.py gives the paired d_ind / d_cross split; FLIP added to --track for the full run.
- 2026-12-22 23:31 run E-0190-r2 started (1 GPU x 0.25 h, code c983df275663c6fe): stage 0 full, shard 0 of 4 (6 histories), FLIP tracked
- 2026-12-22 23:31 run E-0190-r3 started (1 GPU x 0.25 h, code c983df275663c6fe): stage 0 full, shard 1 of 4 (6 histories), FLIP tracked
- 2026-12-22 23:31 run E-0190-r4 started (1 GPU x 0.25 h, code c983df275663c6fe): stage 0 full, shard 2 of 4 (6 histories), FLIP tracked
- 2026-12-22 23:31 run E-0190-r5 started (1 GPU x 0.25 h, code c983df275663c6fe): stage 0 full, shard 3 of 4 (6 histories), FLIP tracked
- 2026-12-22 23:42 result r2: Stage 0 (frozen; 24 histories, two folds, 768 heads at HX1017 widths, no added bytes): PASS. Read error / HX: RSR-W 0.647 [0.612, 0.684], FLIP (same W, row signs broken) 1.091 [1.050, 1.127], RSR-W / FLIP 0.593 [0.568, 0.620], RSR-Q (E[qq^T], no erase / decay) 1.121 [1.006, 1.252], RSR-16 0.615 [0.585, 0.644]. All width classes 0.56-0.72. Paired split over HX's accumulated error: single writes -0.148 [-0.177, -0.116], cross-write -0.234 [-0.281, -0.183]; without the top-10 heads accumulated -0.350 [-0.376, -0.323]. lam picked = 32, the edge of the grid. Codes changed 6.5 %, error energy x 1.56. Read error only: not evidence for length or accuracy.
