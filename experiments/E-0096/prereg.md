# Hybrid stage-2 baseline table on the settled stack: Qwen3.5-4B long thinking with KIVI + Hadamard and our AWQ W4

- Id: E-0096
- Gap: Q-019 stage 2 needs one hybrid baseline table at the project's settled quantizers (D-057/D-058 KIVI 2/3/4 +
  Hadamard; D-059 our AWQ = asymmetric clipping, q/k unclipped). E-0090 phase A measured the table WITHOUT rotation and
  with AWQ-only weights (fp 87.0, kv4 65.5, kv3 62.5, kv2 48.5; loss = non-finishing at the 32K cap). Whether rotation
  removes the KV4 / KV3 loss on a hybrid is open and decides which KV bits enter hybrid allocation.
- Parent: E-0090 (phase A, no-rotation reference, closed without verdict, Q-028); E-0095 (weights-only: our AWQ vs
  AWQ-only on Qwen3.5-4B = +4.33 [0, +9] NO HARM, audit HOLD on the panel claim).
- Premises: engine93hq acceptance (E-0093 step 13, kv4 / kv3 / kv2p PASS, Q-037: packed vs fake logit gap 0.2-0.5 per
  step accepted, PACE state fake with codec bytes charged); E-0090 items and protocol.
- Strongest comparator: E-0090 phase A rows (same items, same protocol, no rotation, AWQ-only W4) as the reference;
  this table changes two factors at once (rotation and W4 recipe); E-0095 bounds the W4 recipe part on this model
  (+4.33 points, weights only), so a gain far beyond that is read as rotation's, labelled as such, not proven.
- Published reference numbers: none (no published Qwen3.5 long-thinking KIVI+Hadamard number found).
- Gate lines: none (planned stage-2 table, Q-019 / Q-028).
- Estimand: PRIMARY (the only decision contrast): paired accuracy difference FP minus W4+KV4 on the 200 E-0090 items.
  Secondary (table rows, no decision): FP minus W4+KV3, FP minus W4+KV2+PACE48, and each arm's change against E-0090's
  no-rotation row.
- Hypothesis: Hadamard spreads K / V outlier channels before 2-4 bit KIVI, so KV4 and KV3 recover most of the 21-25
  point no-rotation loss (FP - KV4 <= 5 points) and KV2+PACE48 recovers part of its 38.5.
- Rival mechanism: the hybrid loss is closed-loop length drift (non-finishing) that rotation does not touch; then FP -
  KV4 stays >= 15 points and cap rates stay near E-0090's.
- Code change: small (runner wiring of engine93hq onto E-0090's MATH thinking protocol; executor sonnet).
- Inputs: experiments/E-0090 item list and protocol code, experiments/E-0093/code/engine93hq.py (read-only),
  E-0095 Qwen3.5-4B awqclipstd packed codes, PACE48 state codec as E-0090.
- Units: one MATH item (200, E-0090's set, seed 90090); all fit-free.
- Units per arm: 200
- Pairing: paired (same items and per-item sampler seeds as E-0090)
- Arms: FP (BF16 W, BF16 KV, FP32 state; reuse E-0090's FP rows only if the engine path is identical, else rerun on
  the hybrid BF16 engine hyb93b), W4+KV4, W4+KV3, W4+KV2+PACE48 (all engine93hq, KIVI + Hadamard, W4 awqclipstd).
- Scorer: E-0090's production scorer (same file and function).
- Breakdown: MATH level; output-length bin; finished vs capped (closed thinking); arm.
- Recorded: per item generated tokens, closed-think flag, cap flag, extracted answer, correct; per arm measured peak
  and layout bytes (state at codec bytes per Q-037).
- Sanity test: smoke 4 items, B 1 vs B used identical tokens; scorer on smoke outputs.
- Sample size: E-0090 paired FP - KV4 = 21.5, 95% CI [15.0, 28.0] at n = 200 (half-width 6.5, paired SE ~3.3 points);
  the primary contrast alone (no multiplicity) detects ~9.3 points at 80% power, below the 10-point win-kill gap.
- Test: paired bootstrap 95% CI (10k resamples) of FP minus W4+KV4 (primary, one contrast, no adjustment); win / kill
  margins inclusive on that interval. KV3 / KV2 rows: paired bootstrap CIs reported, descriptive.
- Threshold basis: 5 points = E-0089 dense KV4 loss scale (fp16 93.0 vs W4KV4 91.0) plus noise; 15 points = 2/3 of
  E-0090's no-rotation KV4 loss.
- Budget: 14 GPU-h cap (4 arms x 200 items x ~20K mean tokens at ~250-476 tok/s at B 50).
- Where: gs15 container, GPUs assigned by the PI per call (5 and 7 at launch).
- Actions: win (FP - KV4 upper bound <= 5) -> hybrid allocation menus keep KV4 as a near-free point and E-0091 / the
  hybrid stage-3 allocator start from the rotated stack; kill (FP - KV4 lower bound >= 15) -> rotation does not fix the
  hybrid KV loss: the hybrid allocation question becomes a length-control question (KV bits by generation phase,
  progressive), and the stage-3 hybrid score must model non-finishing.

```predictions
- {role: win, metric: accuracy, group: fp, vs: w4kv4, direction: below, threshold: 0.05}
- {role: kill, metric: accuracy, group: fp, vs: w4kv4, direction: above, threshold: 0.15}
```

- Review 1 issue 1 (D, blocking: Holm over 3 arms raises the detectable difference to 10.7 > 10-point gap): accepted -
  FP minus KV4 is the sole primary contrast, KV3 / KV2 secondary rows.
- Reviewed: review_2 (ok_to_lock true, no issues), sha256 d74b89ac5c24c4bd48e2461c3c1dff4359e98d7d14c1b1ab02f682f77e5aab81
