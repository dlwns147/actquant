# E-0184 Exp 1 pre-registration: WHEN and ceiling of same-history state swaps (frozen before any Exp 1 job runs)

## Design (code/mkjobs184.py, code/br184.py; specs/exp1_*.json, manifest specs/exp1_manifest.json with per-job sha256)
Panel results/panel184.json (sha256 5a757fca...f252; code/select184.py, numpy seed 184): 48 E-0176 histories, MATH and Zebra,
per task QL 6 (a1 DB7/K3 cap with a repeated 64-gram; a2 correct on the same item+seed), QO 6 (a1 open cap, no loop; a2 correct),
QF 4 (a1 correct), FH 8 (a2 correct on a1-capped pairs). Points p0 = 1 (after prefill), p1 = 1024, p2 = onset-512 (QL; QO uses the
rank-matched QL onset) / te-512 (QF, FH; te = </think> position), p3 = onset+256 / te-64.
Rescue arms (Q histories): R0 quantised control; R1 full fp32 forward on the same tokens (state + KV + conv, sustained) = ceiling and,
at p0, the early sustained FP32 positive control (review point 1); R2 state-only fp32 restoration, sustained (KV/conv keep the
quantised past); R3 state-only restoration once, re-quantised at once and thereafter; R5 stop quantising from t_b (past error kept).
Harm arms (F histories): H0 fp32 control; H1 full quantised forward; H2 state-only swap to the quantised state, quantised thereafter;
H5 own exact state quantised from t_b on (future quantisation only); H4 quantised state value once, fp32 thereafter.
Rows per group: forced (W = 512, teacher-forced read of the original continuation), free full-cap rows to 16,384 (p0, p1 all
histories; p2, p3 the prespecified subset panel index % 4 == 0), free 1,024-token screening rows (p2, p3, seeds k = 1..3),
2 exp0 twins (original RNG). Common random numbers across arms (seed per k); all arms of a group in one job (same MF).

## Outcomes (frozen definitions)
- nostop (full rows): no <|im_end|>/EOS by 16,384 generated tokens; open (no </think>) vs post-thinking split reported.
- correct (full rows): E-0176 score176 rule (MATH finalize87; Zebra tasks99.zebra_score after the last </think>; capped = 0).
- format (Zebra full rows that stop): the E-0178 criterion for the required solution object (code read before scoring, not changed after).
- screening rows (1,024 tokens): loop_end = a 64-gram inside the last 256 generated tokens occurred earlier in the sequence;
  closed = </think> emitted in the branch; stopped.
- forced rows: mean log p(history token) over the window (repeat-continuation score in loops), mean KL(R1f or H0f || arm),
  log p(</think>) at the original close position te (QF/FH p3 windows contain te).
Estimates: paired arm - control differences per stratum x point, 95% CI by bootstrap over histories (seeds nested), 4,000 resamples.

## Advancement thresholds (frozen; answer to review v1 point 3)
- Positive control E_pc = nostop(R0) - nostop(R1) at p0 over QL + QO (24 histories).
- Full-cap rescue by arm X at point p: Delta = nostop(R0) - nostop(X) >= max(E_pc / 3, 7.7 pp) and CI excludes 0.
  (7.7 pp = 1/3 of the E-0176 full-restore cap effect averaged over tasks, (14.6 + 31.4) / 2 / 3.)
- Full-cap harm by arm Y (FH, 16 histories): nostop(Y) - nostop(H0) >= 7.7 pp, CI excludes 0.
- Screening (p2, p3): loop_end (QL, QO) or closed (QF, FH) moved by >= 10 pp toward the fp32 control, CI excludes 0. Screening alone
  never advances a claim; the full-cap subset is read regardless of the screening result.
- A null late swap is read only against R1 at the same point and the p0 positive control: if R1@p0 passes and late arms fail,
  the conclusion is accumulated damage (then R1 vs R2 at that point separates the token path from the KV/conv cache).
- Exp 2 starts only if some state-only arm (R2 or R5, or H2 / H5) passes at some point; if only R1 passes, the head search is not
  run and Exp 2 targets the cache/path; if nothing passes but R1@p0, Exp 2 targets early writes (first-divergence layer near p0).

## Predictions (frozen, mine)
- P1: E_pc >= 25 pp (positive control works on this enriched set).
- P2 (WHEN): R1@p1 keeps >= 2/3 of E_pc; R1 still lowers loop_end at QL p2 by >= 15 pp (state-at-read, reversible before onset);
  escape at QL p3 (in-loop) is weaker (< 15 pp).
- P3: R2 carries >= 2/3 of R1's effect wherever R1 passes (KV/conv carry little).
- P4: R3 (one-shot, re-quantised) carries < 1/3 of R2's effect (ongoing quantisation re-creates the damage); R5 (stop future
  quantisation, keep past error) carries >= 1/2 of R2's effect at p0/p1.
- P5: H1@p0 raises nostop over H0 by >= 15 pp; H2 >= 2/3 of H1; H5 ~ H2 at p0/p1 (harm comes from ongoing quantisation).
- P6: at the original close position (QF/FH p3), median log p(</think>) is lower under quantised-state rows (R0, H1, H2) than under
  fp32-state rows by >= 1 nat.
Budget: 11 jobs, 141k steps at MF ~330; projected ~4 GPU-h (rate measured on the first job; stop and re-plan if > 7 GPU-h).
