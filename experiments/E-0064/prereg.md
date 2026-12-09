# Preregistration — E-0064: zero-byte Weyl-dithered rounding vs error feedback for GatedDeltaNet integer states (C-0151)

**In plain words:** Storing a hybrid model's recurrent state in 8-bit integers with ordinary rounding (RTN) breaks
multi-step reasoning; error feedback (EF) fixes it but triples the state bytes (8-bit + 16-bit residual). We test
whether a rounding rule that costs no bytes (Weyl low-discrepancy dither: unbiased, bounded accumulated error) gives
back most of EF's gain. If yes, the T-4 state quantizer drops EF's residual; if no, the delta rule's non-diagonal
transitions defeat the dither and EF (or PACE) stays the state quantizer.

- Type: discriminative
- Target claims: C-0151
- Code change: none (E-0063 code: arms.py RTN-8 / Weyl-8 / EF-8 / EF-6+2 / PACE-4/8, run_dev.py, finalize.py, all validated
  there: packed tensors, unpack == fake-quant on all 24 layers, measured nbytes)
- Depends on: E-0063 (done; feasibility conditions a-c met)
- Where: gs15 GPUs 2, 5, 7 (released when the last arm writes its end line)
- Inputs: /SSD/huggingface Qwen3.5-4B and Qwen3.5-2B (paths as recorded in E-0063 report), GSM8K test,
  E-0063 results/verdict_draw (seeded ids of the 300 fresh items, never run before), E-0054 statequant / PACE calibration.
- Start from: experiments/E-0063/code (copy into E-0064/code; change only the item list, the model list and output paths)
- Question: at 8 bits per state value, what fraction R of EF-8's GSM8K gain over RTN-8 does zero-byte Weyl-8 recover?

## Units and size
300 fresh GSM8K test items (E-0063 verdict draw from the 1,119 not used by E-0054; disjoint from E-0063's 40 train-split
dev items), thinking mode, 4,096-token cap identical across arms, greedy. Scoring: an answer counts only when the
generation finished (EOS after the thinking block closed) and its parsed final number equals the gold; capped = wrong
(cap hits reported separately). Paired by item. Expected gap EF-8 − RTN-8 ≈ 0.27 (E-0054 rows, capped = wrong, 4B);
paired SE of (Weyl − RTN) ≈ 0.035 at n 300, so R has SE ≈ 0.13 — enough to separate R ≥ 0.8 (lower ≥ 0.5) from R ≤ 0.3.
Levels: model ∈ {Qwen3.5-4B (primary, decides), Qwen3.5-2B (secondary, reported per level, does not decide)}.
Weights and KV BF16; only the GDN recurrent state is quantized (conv state BF16), at every write (ingestion + decode).

## Arms (bytes per state value measured, scales included; E-0063)
- rtn8: 8.375 b · weyl8: 8.375 b (no extra bytes) · ef62: 8.375 b (6-bit + 2-bit residual; EF at matched bytes)
- ef8: 24.375 b (8 + 16-bit residual) · pace48: 6.4375 b (formula bytes; reported, not a decision arm)
- fp: FP32 state reference. (weyl644 dropped: 37/40 dev items looped — a broken arm, not a comparator; recorded in E-0063.)

## Primary metric and rule (4B)
R = (acc_weyl8 − acc_rtn8) / (acc_ef8 − acc_rtn8), paired bootstrap over items (10,000 resamples, seed 64001, percentile
2.5 / 97.5). Computed by code/aggregate.py into results/metrics.json; per-unit flags verdict_win_flag / verdict_kill_flag
(the same value on every unit row of the primary level, as in E-0055) for score.py.
- WIN (bias account): R ≥ 0.8 AND lower 95% ≥ 0.5 AND weyl8 cap-hit rate ≤ ef8 cap-hit rate + 0.05.
- KILL (residual account): R ≤ 0.3 AND upper 95% < 0.5.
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
| C-0151 bias account (RTN erases sub-step updates; unbiased bounded-error rounding removes it) | R ≥ 0.8 on 4B; weyl8 ≥ ef62 | R ≤ 0.3: delta-rule transitions (I − βkkᵀ, step-varying, non-diagonal) undo the dither's cancellation; only the exact residual helps |
Dev hint (E-0063, 40 train items, not a result): rtn8 4, weyl8 18, ef8 19 correct (capped = wrong).

## Decision rule
| outcome | claim | next |
|---|---|---|
| WIN | C-0151 supported (after audit) | T-4 state quantizer = Weyl-8 (no residual); methods.md: Weyl at 6-7 b with a loop guard; state-bit menu re-derived |
| KILL | C-0151 refuted -> graveyard | EF / PACE remains the state quantizer; Weyl's guarantee marked diagonal-recurrence-only |
| HOLD | stays hypothesized | report R by level; no adoption |

## Sanity
Known-answer: fp arm reproduces E-0054's 4B fp accuracy within its interval on the shared protocol (E-0063 dev: same
code). Pack/unpack identity re-checked on 1 item per arm before the full run (E-0063 sanity.py).

## Budget
Max 8 GPU-h (measured 3.3 GPU-h for 6 arms x 300 on 4B; 2B less); wall-clock ≤ 2 h on GPUs 2, 5, 7.
