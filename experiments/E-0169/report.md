# E-0169: do a conditional reasoning-exit selector or a rank-1 lost-update carry beat the 7 MB Eq. 8 DP and its scored challengers?

status: running
Trial text: process/ideas/1219-1822-G_80-S1-2/trial.md. Calls: p1 carry codec and the chunked scoring path; p2 exit-survival selectors; p3 fresh manifests and analysis code; a later call locks and scores.

## p1
status: prepared (blocked on GPUs). Carry codec written in the reference (`code/p1/carry169.py`), non-verdict gate frozen (`results/probes/p1_gate_frozen.md`), but no free GPU on p1's lanes 0-2 (p3 held them), so the gate, the chunked path (`results/probes/path.md`: not built) and the engine kernel are not done. One 7 s smoke ran co-resident on GPU 0 (code check only, disclosed in p1.md). Details and commands: `results/probes/p1.md`.

## p2
Exit-survival selectors: 512 bf16-teacher traces built (311 capped), manifest and rule frozen (see results/probes/p2.md); control selector running for the 436 prompts of at most 128 tokens (GPUs 3, 4, 6); `sel_a1` and the 76 longer prompts wait for the 128-token chunk path (p1 path.md not built). No plan selected yet. status: launched

## p3
Fresh manifests built and audited (`results/lock/freshness169.json`: all_fresh true): MATH 930 (54 unused set-A items + 876 from the unscreened MATH-train pool, A0-stopped bins 118 / 581 / 184 / 47 as in E-0168; 2.43 GPU-h of A0 length screening on GPUs 0-2, which p1 also needed: disclosed in p3.md), ZebraLogic 546 (the public 1,000 hold no fresh puzzle; generated with a z3 uniqueness proof, public clue grammar and the E-0168 grid mix; brute-force re-check on 150 grids of 4x4 or smaller), RULER-hard 600 (E-0106 generator, seed 169106; the same generator at seed 106106 reproduces 200 of 200 E-0168 docs). Analysis code with the 11 prespecified contrasts per task, ordering errors for 28 pairs, simultaneous interval 2.84, decision flags, 12 paired outputs by a fixed rule: self-tests pass, not run on real rows. Forecast frame written; Eq. 8 for A1 and A1c and the carry arms' plan names are open. The eight-arm scoring queue is generated but not launched (waits for the p1 / p2 plan and engine lines; the fixed text needs the chunk path, which p1 has not built). Re-run the freshness audit after p1 and p2 finish. Details and commands: `results/probes/p3.md`. status: probed
