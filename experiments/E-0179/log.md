# E-0179 (lab investigation)
- Question: Does a benchmark-free termination-hazard width cost (grad of log(1-p_close) x actual quad/PW state error, plus loop-copy mass) order the measured cap rates of existing equal-byte plans better than Eq. 8?
- Goal line: find novel, theory-grounded methods that allocate the runtime memory that grows with batch x length
- Budget: 8 GPU-h
- Opened: 2026-12-20 17:33

## Notebook
- 2026-12-20 17:41 Design (PI+Codex blind, process/consults/1220-1720-termcost/compare.md): c_{j,h}(b) = mean_t (g_{j,t} . d_{j,h,b,t})^2, g = d log(1-p_close)/d h_j at read tokens (second readout d log p_close), d = rep178 projected readout error under actual quad/PW; traces 0-11 of split178 (non-benchmark). Gate (frozen before looking): plan sums must order measured cap rates of existing equal-byte plans better than Eq. 8, incl. >= 1 pair where they disagree. Build delegated to a Sonnet agent (bulk code, gs15 GPUs 1-7, self-tests: finite-diff grad, teacher argmax match, read-position match).
- 2026-12-20 18:50 result: gate 1: C2 (grad log p_close x quad readout error) orders 16 equal-byte plans' measured missing-exit share: 47/63 resolved pairs vs Eq. 8 25/63 (Spearman +0.40 vs -0.22; w/o G7 34/50 vs 13/50); C1 anti-ordered 11/63
- 2026-12-20 18:50 Agent build done (3.8 GPU-h): self-tests finite-diff pass (<1%), read-position pass, teacher-argmax vs sampled stream 83-93% (streams are sampled: target of 99% was wrong). Gate 1 run by PI: results/gate/finding_gate1.md. Next: Codex check; then DP over C2 at 6,998,368 B and PoC vs HX1017 (+quad).
- 2026-12-20 18:50 check c1 started on finding_gate1.md (Codex astra)
- 2026-12-20 18:50 DP over frozen C2 at 6,998,368 B: plans/C2DP.pt sha 2c155c78..., hist {2:443,3:175,4:66,6:40,8:44}, 304 heads from HX1017; C2 1.12 vs HX1017 7.74. Added as arm c2dp to the E-0178 PoC queue (same 200 MATH, seed 162001, quad, cap 16384, HX1017 control run fresh).
- 2026-12-20 19:31 Literature round (Codex web + Gemini once, user allowed 'this time only'; PI list first): process/consults/1220-1900-termlit/compare.md. Next S1: nearest-codec tables + per-read features in one pass; S2 variants on 16 plans; S3 fresh-plan confirmation.
