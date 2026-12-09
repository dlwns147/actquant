# Preregistration — E-0064: zero-byte Weyl-dithered rounding vs error feedback for GatedDeltaNet integer states (C-0151)

**In plain words:** Storing a hybrid model's recurrent state in 8-bit integers with ordinary rounding (RTN) breaks
multi-step reasoning; error feedback (EF) fixes it but triples the state bytes (8-bit + 16-bit residual). We test
whether a rounding rule that costs no bytes (Weyl low-discrepancy dither: unbiased, bounded accumulated error) gives
back most of EF's gain. If yes, the T-4 state quantizer drops EF's residual; if no, the delta rule's non-diagonal
transitions defeat the dither and EF (or PACE) stays the state quantizer.

- Type: discriminative
- Target claims: C-0151
- Code change: small, on E-0063's validated arms (arms.py RTN-8 / Weyl-8 / EF-8 / EF-6+2 / PACE-4/8; packed tensors,
  unpack == fake-quant on all 24 layers, measured nbytes). Required before any verdict generation (review 1):
  (i) a test-split loader reading E-0063's draw_ids (300 GSM8K TEST ids), checked against one known test question, and
  each decision arm required to cover exactly those 300 ids; (ii) code/aggregate.py implementing the paired 4B rule
  below, unit-tested on constructed WIN, KILL, HOLD and INCONCLUSIVE outcome tables; (iii) the completion scorer below;
  (iv) Weyl phase recomputed from its indices (the original coordinate phase and the store-index rotation, with
  StateArm._u's casts preserved) with no persistent table, verified to give identical codes to E-0063's table version
  on 1 item. Equal resident bytes (no table) is a PREREQUISITE for any C-0151 verdict: if code identity fails, the
  run reports R for the table-backed implementation only and the C-0151 verdict is INCONCLUSIVE.
  (v) Dev re-check before any verdict generation (review 2): the 40 E-0063 dev items (GSM8K train) re-run for rtn8 and
  ef8 on 4B with the registered sampler and token-level scorer; the verdict run starts only if ef8 − rtn8 ≥ 0.10 there.
- Depends on: E-0063 (done; feasibility conditions a-c met)
- Where: gs15 GPUs 2, 5, 7 (released when the last arm writes its end line). Hardware: RTX PRO 6000, not A100/H200:
  the user moved all work to gs15 (D-040 "slurm 이 점검이라 gs15 에서 진행할거임", D-047, D-041); every arm runs on the
  same hardware and the comparison is paired within it (E-0060: cross-hardware moves are per-cell, not systematic).
- Inputs: /SSD/huggingface Qwen3.5-4B and Qwen3.5-2B (paths as recorded in E-0063 report), GSM8K test,
  E-0063 results/verdict_draw (seeded ids of the 300 fresh items, never run before), E-0054 statequant / PACE calibration.
- Start from: experiments/E-0063/code (copy into E-0064/code; change only the item list, the model list and output paths)
- Question: at 8 bits per state value, what fraction R of EF-8's GSM8K gain over RTN-8 does zero-byte Weyl-8 recover?

## Units and size
300 fresh GSM8K test items (E-0063 verdict draw from the 1,119 not used by E-0054; disjoint from E-0063's 40 train-split
dev items), thinking mode, 4,096-token cap identical across arms. Decoder: temperature 1.0, top_p 0.95, top_k 20 (the sampler E-0063's
run_dev.py ran), with the sampling generator seeded per item (seed = 64000 + item id), identical in every arm (paired;
arms diverge only where their logits differ); the fp reference check uses the same decoder and scorer. Scoring (review 1): generated token ids are recorded through the actual stop event;
an answer counts only when </think> was emitted, then EOS, before the 4,096 cap, and the final number parsed AFTER
</think> equals the gold; everything else is wrong, split into cap-open-thinking, cap-after-thinking, no-number,
wrong-number. Closure, EOS order and cap exhaustion are decided on token ids before any display truncation.
Size: E-0063's dev counts (rtn8 4, ef8 19 of 40, batch-seeded, stored scoring) and E-0054's 4B gap 0.27 only
suggest EF-8 − RTN-8 ≈ 0.25-0.35 under the old protocol; the registered protocol's gap is checked by (v) first; the precision of R is taken from the joint bootstrap of (RTN, Weyl, EF) outcomes, not from a
fixed denominator; the precondition below guards a small denominator.
Levels: model ∈ {Qwen3.5-4B (primary, decides), Qwen3.5-2B (secondary, reported per level, does not decide)}.
Weights and KV BF16; only the GDN recurrent state is quantized (conv state BF16), at every write (ingestion + decode).

## Arms (bytes per state value measured, scales included; E-0063)
- rtn8: 8.375 b · weyl8: 8.375 b (no extra bytes) · ef62: 8.375 b (6-bit + 2-bit residual; EF at matched bytes)
- ef8: 24.375 b (8 + 16-bit residual) · pace48: 6.4375 b (formula bytes; an adoption decision arm, not a recovery-verdict arm)
- fp: FP32 state reference. (weyl644 dropped: 37/40 dev items looped — a broken arm, not a comparator; recorded in E-0063.)

## Primary metric and rule (4B)
R = (acc_weyl8 − acc_rtn8) / (acc_ef8 − acc_rtn8), paired bootstrap over items (10,000 resamples, seed 64001, percentile
2.5 / 97.5). Computed by code/aggregate.py into results/metrics.json; per-unit flags verdict_win_flag / verdict_kill_flag
(the same value on every unit row of the primary level, as in E-0055) for score.py.
- WIN (recovery): R ≥ 0.8 AND lower 95% ≥ 0.5 AND weyl8 cap-hit rate ≤ ef8 cap-hit rate + 0.05.
- KILL (no recovery): R ≤ 0.3 AND upper 95% < 0.5.
The verdict is about Weyl-8's recovery of EF-8's gain only (review 1 issue 4): no conclusion about the cause (bias vs
non-diagonal transitions) is drawn from it. ADOPTION is not decided by E-0064 (reviews 1-4): no arm's resident bytes are verified in a packed live cache yet
(PACE's 6.4375 b is a formula; every arm currently holds a dequantized float state between steps). E-0064 reports, for
the record: weyl8 − ef62 and weyl8 − pace48 (paired, 95% intervals) on the same 300 ids (the 300-id check applies to
rtn8, weyl8, ef8, ef62, pace48). On a WIN, a separate engineering experiment builds packed live caches for weyl8, ef62
and pace48, counts live state tensors at batch 1 across decode steps, verifies reconstruction against the scored path,
and only then chooses the T-4 state quantizer among verified arms by these paired results. Confined to 8 bits (no lower-bit Weyl adopted from this test).
- otherwise HOLD. Precondition: acc_ef8 − acc_rtn8 ≥ 0.10 with lower 95% > 0 (else INCONCLUSIVE, no claim change).
Secondary (reported, not deciding): weyl8 − ef62 at equal bytes (if weyl8 > ef62 with lower 95% > 0, EF is dominated at
matched bytes regardless of R); pace48 vs weyl8; 2B: R and its interval; failure types (capped thinking-open, loops,
wrong number), mean entropy / top1−top2 margin per arm, 3 quoted outputs per arm (a win, a loss).

```predictions
- {claim: C-0151, role: win, metric: verdict_win_flag, group: all, direction: above, threshold: 0.5}
- {claim: C-0151, role: kill, metric: verdict_kill_flag, group: all, direction: above, threshold: 0.5}
```

## Hypotheses
| Hypothesis | if true | if false |
|---|---|---|
| C-0151 (zero-byte Weyl-8 recovers most of EF-8's gain) | R ≥ 0.8 on 4B; weyl8 ≥ ef62 | R ≤ 0.3: EF's stored residual carries the gain (cause not identified by this test) |
Dev hint (E-0063, 40 train items, not a result): rtn8 4, weyl8 18, ef8 19 correct (capped = wrong).

## Decision rule
| outcome | claim | next |
|---|---|---|
| WIN | C-0151 supported (after audit) | engineering experiment: packed live caches for weyl8 / ef62 / pace48, then the T-4 8-bit state quantizer chosen among verified arms; methods.md entry |
| KILL | C-0151 refuted -> graveyard | EF / PACE remains the state quantizer; a mechanism test (replayed update traces, transition operator varied) only if a new candidate passes the gate |
| HOLD | stays hypothesized | report R by level; no adoption |

## Sanity
Known-answer: fp arm reproduces E-0054's 4B fp accuracy within its interval on the shared protocol (E-0063 dev: same
code). Pack/unpack identity re-checked on 1 item per arm before the full run (E-0063 sanity.py).

## Budget
Max 8 GPU-h (measured 3.3 GPU-h for 6 arms x 300 on 4B; 2B less); wall-clock ≤ 2 h on GPUs 2, 5, 7.

## Review log
- Review 1 issues 1-6: accepted — test-split loader + 300-id check, aggregate.py with constructed-outcome tests, token-id
  completion scorer, sampler fixed (recommended thinking sampler, per-item seed shared by arms) with joint-bootstrap
  precision, conclusions limited to Weyl-8 recovery, separate adoption rule vs ef62 / pace48 confined to 8 bits,
  phase from a counter hash (no table) or its bytes counted.
- Review 1 issue 7: rejected — the user moved all work to gs15 (D-040, D-041, D-047); arms are paired on one hardware.
- Revision 1: 2026-12-09 09:55, before any verdict data.
- Review 2 issues 1-3: accepted — sampler locked to run_dev.py's (T 1.0, top_p 0.95, top_k 20) with item-keyed seeds and
  a dev re-check of the EF-RTN gap under the registered scorer as a start condition; table-free Weyl phase mandatory
  (equal bytes is a verdict prerequisite); adoption needs a positive paired edge over the cheaper PACE.
- Revision 2: 2026-12-09 10:00, before any verdict data.
- Review 3 issues 1-2: accepted — adoption needs a packed-resident cache check (live tensors counted, next decode
  identical) and Weyl's paired lower bound over PACE > 0; PACE covers the 300 ids as an adoption decision arm.
- Revision 3: 2026-12-09 10:05, before any verdict data.
- Review 4 issue 1: accepted in a simpler form — adoption is removed from E-0064 (no arm's resident bytes are verified,
  including PACE's); E-0064 decides only C-0151 recovery and reports the paired comparisons; adoption goes to a
  separate engineering experiment that verifies packed live caches for every candidate arm first.
- Revision 4: 2026-12-09 10:10, before any verdict data.
- Review 5: no issues (ok_to_lock).
- Reviewed: review_5, sha256 fa4c1ce91f00173ad3ee29e92dcc22e2129c7e4d6534d4249d2bb99afd6f8cae (the version locked; review 5 saw it without these two lines)
