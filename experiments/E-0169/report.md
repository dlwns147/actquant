# E-0169: do a conditional reasoning-exit selector or a rank-1 lost-update carry beat the 7 MB Eq. 8 DP and its scored challengers?

status: running
Trial text: process/ideas/1219-1822-G_80-S1-2/trial.md. Calls: p1 carry codec and the chunked scoring path; p2 exit-survival selectors; p3 fresh manifests and analysis code; a later call locks and scores.

## p1
status: probed. 128-token chunk path **ready** (`results/probes/path.md`: codec bitwise = ref163 at 140 piece-end encodes, engine oracle rates equal E-0168's, 3,707 vs 3,517 tok/s, +0.065 s per short prompt, +0.4-1.9 s per 6-16K prefix, not batched). **Carry gate failed**: lost evicted-write energy reduction 44.6 % (E-0159 ZebraLogic traces) and 45.4 % (four DeepScaleR traces, not decisive) < 50 %: the carry pair (B1 and its control) is dropped; no kernel built. G-97 hardware numbers (codec = 46 % of a decode step; two power iterations +22.7 ms = +52 % of the step unfused) in `results/probes/p1.md`.

## p2
Exit-survival selectors: 512 bf16-teacher traces built (311 capped), manifest and rule frozen (see results/probes/p2.md); control selector running for the 436 prompts of at most 128 tokens (GPUs 3, 4, 6); `sel_a1` and the 76 longer prompts wait for the 128-token chunk path (p1 path.md not built). No plan selected yet. status: launched

## p3
Fresh manifests built and audited (`results/lock/freshness169.json`: all_fresh true): MATH 930 (54 unused set-A items + 876 from the unscreened MATH-train pool, A0-stopped bins 118 / 581 / 184 / 47 as in E-0168; 2.43 GPU-h of A0 length screening on GPUs 0-2, which p1 also needed: disclosed in p3.md), ZebraLogic 546 (the public 1,000 hold no fresh puzzle; generated with a z3 uniqueness proof, public clue grammar and the E-0168 grid mix; brute-force re-check on 150 grids of 4x4 or smaller), RULER-hard 600 (E-0106 generator, seed 169106; the same generator at seed 106106 reproduces 200 of 200 E-0168 docs). Analysis code with the 11 prespecified contrasts per task, ordering errors for 28 pairs, simultaneous interval 2.84, decision flags, 12 paired outputs by a fixed rule: self-tests pass, not run on real rows. Forecast frame written; Eq. 8 for A1 and A1c and the carry arms' plan names are open. The eight-arm scoring queue is generated but not launched (waits for the p1 / p2 plan and engine lines; the fixed text needs the chunk path, which p1 has not built). Re-run the freshness audit after p1 and p2 finish. Details and commands: `results/probes/p3.md`. status: probed

## p2 (continuation)
Chunk-path runner built and smoked (DB7, G7); 32-line queue running on GPUs 0-4, 6, 7 (control long part, then sel_a1 as 16 runs of 512 prompts); a1 run costs about 0.6 GPU-h (prefill 2.5 s per prompt); selector work projected about 19 of 27 GPU-h. No plan selected yet. status: launched

## p4

status: launched. A1's selector (conditional exit survival) ties DB7, RS and HX1017 at 869/1024 missing exits; the Eq. 8 tie-break gives **A1 = DB7**; the control selector picks **HX1017**. Locked with no verdict row (`results/lock/LOCK169.sha256.json`); 5 distinct plans (G7, DB7, SHAM, RS, HX1017), 6 roles, B1/B1c not scored. Projection about 16 GPU-h, total about 46 of 64. Verdict queue (35 lines) running on gs15 GPUs 3, 5, 6; the other GPUs join after E-0170's release. No accuracy read. Details: `results/probes/p4.md`.

## Close
status: done (2026-12-20); outcome line in knowledge/outcomes.jsonl; audit not run (development trial, Codex reading).
