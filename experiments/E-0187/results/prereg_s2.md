# E-0187 stage-2 preregistration addendum (frozen before any stage-2 output; review v3 taken all)

Question: does Q9 (deferred commit inside the PW queue bytes, commit period 9) raise free-generation accuracy over the deployed HX1017+quad at
the same measured state bytes? Stage 1 (forced-window KL) is not used to forecast an accuracy gain (review v3 (2)).

## Arms (one arm per job, identical row lists, same engine build)
- HX = HX1017+quad, the deployed path: engine98y -> gdn126s.step, auto_max per-class switches, quad dither (E170_DM=1), PW-S8 queue.
- Q9 = HX1017 widths + quad on the same arrays: gdn187k.step7(noq=1, dyn=1); the 8 pending write tuples (k bf16 per key head, fp8 v with an
  fp16 scale rounded before the division, g fp32, beta bf16 = 264 B per slot and value head) are stored IN the queue arrays (gdn187k.carve);
  no queue exists. Kernel after the 12-22 fix (commit includes the commit write's beta k v^T; RC recompute path disabled for deferred calls).
- Fixed in both: Qwen3.5-4B AWQ W4, KIVI K3 KV, chunk 128 prefill, E126_LS=0 (plain packed engine; E-0184 D1: LS-on == LS=0 bitwise), graph
  mode, sampler ET.Sampler('prod') with a per-row generator seeded 162001 + item idx (paired: the same seed in both arms), cap 16,384 tokens.
- Frozen decode-start checkpoint and phase convention (Q9): checkpoint = the stored prompt-end state written by the join (phase TT0 - 1);
  pending storage empty (the join zeroes the queue arrays; asserted); decode write i (1-based) commits iff i % 9 == 0; the commit encodes at
  the row's encode count TT (TT0, TT0 + 1, ... consecutive); non-commit writes neither encode nor advance TT and decode the checkpoint with phase
  TT - 1. Checked on the device counters at steps 1, 2, 8, 9, 10, 18, 19, 27 of every job (gen187 asserts). No staggering.
- No published controls in this run (review v3 (3)): native STEP 9.1 MB and PACE 10.9 MB are not at this budget and use another sampler;
  GGA+PW enters only after an exact byte match, in a later run.

## Gate before any stage-2 job (code/gate187.sh -> out/gate187.json; all must hold)
1. Kernel tests (qtest187, all 24 HX1017 layers + a synthetic all-width layer, on each GPU type used): (a) zero state, 9 writes, only the 9th
   value nonzero: pre-encode matrix == beta9 k9 v9^T (rel <= 1e-4), stored commit decodes to it within the codec (rel < 0.75); (b) random
   checkpoint, 2 cycles, rows at different phases, all widths 2/3/4/6/8, vs the hook reference in float64: pre-encode matrix rel <= 1e-4 every
   step, read rel <= 1e-2, stored tuple bytes == reference bitwise, CHK 0 == CHK 1 and dynamic == static arguments bitwise; (c) p = 1 bitwise ==
   gdn126s; and the pre-fix kernel FAILS (a) (the detector works).
2. Parity (par187, 2 dev prompts x 64 decode steps, forced on the Q9 tokens): engine-Q9 vs hook-Q9 per prompt: steps 1-8 max-layer state rel
   <= 1.5e-3; over 64 steps median <= 1e-3 and max <= 0.08; mean KL(p_hook || p_engine) <= 2e-3 nats/step (r2/r4 G2 tolerance, Z1 bound).
3. Packed allocation (gen187 on the real generation path): Q9 state + pending tensors == HX state + queue tensors == 6,997,760 B/row measured
   (= the 6,997,856 B ledger minus its 96 B fixed constant, which no engine tensor holds); anything else allocated listed (Q9: ph counter 4 B/row
   of scheduler bookkeeping, like TT; scratch and KV arena identical in both arms).
A gate failure stops stage 2 (kernel repair first).

## Items (results/items_stage2.json, sha256 d529a3e5f0cb88ff...; specs/s2_manifest.json sha256 7773ecb555452686...)
1,276 pairs = 730 MATH + 546 ZebraLogic, the composition of the E-0178/E-0181 sets (MATH by length bin 93/456/144/37). The audit
(code/items187.py) found only 88 fresh MATH items (2-4K 51, 12-16K 37) and 0 fresh Zebra in the project's sources; the rest is reused and
LABELLED DEVELOPMENT EVIDENCE: 642 MATH (295 MATH_MANIFEST172 items, scored only in the E-0177 verdict; 347 from the E-0178 730 set, 4-8K bin)
and 546 Zebra (ZEBRA_MANIFEST172, E-0177 only). The E-0185 dev-verdict 350 are not used. Every row carries meta.label = fresh | devfill.
Reading of the reuse: none of these items selected Q9 (stage 1 used forced E-0185 histories); items that informed earlier incumbent choices
can only favour HX, so reuse is conservative for Q9, but the result is reported as development evidence for the 1,188 reused pairs.

## Primary analysis (code/score187s2.py, frozen; scoring = E-0169 score169 as the E-0185 dev verdict, capped = wrong)
- Primary: pooled paired accuracy difference Q9 - HX over all complete pairs, item bootstrap 95 % CI (10,000 resamples, default_rng(0)).
- PASS iff the pooled CI lower bound > 0 AND each task's (MATH, Zebra) point difference >= -2 pp.
  LOSS iff the pooled CI upper bound < 0. Otherwise INCONCLUSIVE; a small positive point estimate whose CI reaches 0 is INCONCLUSIVE and
  supports no superiority claim.
- Resolution stated before the run: with discordance like the E-0185 dev verdict (59/350 = 16.9 %), the paired-difference SD is ~0.41 and the
  1,276-pair 95 % half-width is ~2.3 pp (0.41 / sqrt(1276) x 1.96).
- Secondary (descriptive, no pass rule): per task; per label (fresh 88 MATH alone has a half-width of ~8-9 pp); cap rate and finished-wrong
  rate (d_acc = -d_cap - d_finished_wrong); discordant counts; sustained tok/s per arm on the same GPU type (jobs of a pair run on the same
  GPU type, gs14 pairs on the same GPU back to back) against the plan-v2 +10 % latency limit for a deployment claim; the allocation records.
- Pairs: an item counts only if both arms finished it; a failed job is rerun with its identical spec before scoring; scoring runs once, after
  all jobs of both arms have landed.

## Readings (frozen)
- PASS: equal-byte deferred commit raises accuracy -> Q9 advances to matched controls (GGA+PW at an exact byte match) and width modelling.
- LOSS: fixed-width Q9 is retired.
- INCONCLUSIVE: no superiority claim; the stage-1 KL gain did not resolve into accuracy at this n.

## Cost
30 jobs (15 x 88-row specs per arm, the last 44 rows), ~0.3-0.4 h each on L40S at the dev-verdict rate (88 rows to the 16,384 cap in ~19 min):
~10 GPU-h expected (review v3 estimated ~4 GPU-h). Used before stage 2: 9.9 of 24 GPU-h.

## Addendum A (2026-12-22, before any stage-2 output): fresh generated Zebra
- Added set s2f: 546 fresh ZebraLogic puzzles generated with the project generator (seed 187003, grid mix matched to the reused 546; zero overlap with all 2,972 recorded puzzles; results/items_stage2_fresh.json).
- PRIMARY verdict = all-fresh set: 546 s2f Zebra + the 88 fresh MATH rows of s2, pooled paired accuracy Q9 - HX with item bootstrap 95 % CI (seed 0, 10,000 resamples); pass = lower bound > 0 and neither task below -2 pp (MATH fresh n=88 reported with its CI, the -2 pp guard read on its point estimate only, flagged underpowered).
- SECONDARY (development evidence): the 1,188 reused rows of s2, reported separately and pooled with the primary, never as the verdict.
- Same engine, arms, cap 16,384, paired seeds, both arms of a job back to back on the same GPU.

## Addendum B (2026-12-22 04:0x, before any stage-2 output; review 1222-0345 B1 + D2 correction)
- One combined fresh-pair scorer joins s2 (the 88 fresh MATH rows) and s2f (546 fresh Zebra) by arm and item, asserts exactly 634 pairs, and computes the pooled item bootstrap (seed 0, 10,000) for the PRIMARY verdict. score187s2.py / score187s2f.py outputs are secondary only.
- Task guard replaced (the 88-item MATH point estimate has half-width ~8.6 pp and would fail by chance ~1 in 3): a task fails the guard only if its 95 % CI upper bound is < 0. PASS = pooled lower bound > 0 and no task fails the guard. The pooled verdict is ~86 % Zebra; reported as such.

## Addendum C (2026-12-22 04:4x, gate amendment; before any stage-2 accuracy output)
- r10 gate parity compared two independently run rows (engine vs hook, each with its own forward pass); the r2/r4 tolerance was measured on matched inputs, so it does not apply. r11 diagnostic (out/diag_par_{Q9,HX}.json): engine copy P bitwise equal; one-step parity row R (hook state reset to engine state each step, engine inputs) passes the frozen numbers for Q9 and HX; free-input row U fails for BOTH arms and more for the incumbent HX (median state rel err 0.37-0.39 HX vs 0.15 Q9); graph vs eager bitwise equal at equal batch for both arms.
- Amended gate (applies to any rerun): kernel qtest + allocation + phase as before; parity = frozen numbers on row R, plus KL(U) <= 2e-3 (Q9: 7.1e-4 / 4.2e-4 PASS). Gate status: PASS by r10 (qtest, allocation 6,997,760 B both arms, phase) + r11 (R parity, U KL, graph = eager). No kernel change.
