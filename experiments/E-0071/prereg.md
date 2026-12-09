# E-0071 — Do buffered GDN state codecs (PW-S8) fix rounding bias or recency? (C-0153)
Parent: C-0153 (hypothesized; feasibility E-0067). Thesis T-4. Where: gs15, 2-3 GPUs (<= 40 GPU-h).
Strongest comparators: GGA@44 + PW-S8 (arXiv:2610.39931, 5.78 b), PACE-4/8 (arXiv:2610.29545, 6.44 b formula).

## Why
E-0067 (4B, 100 GSM8K-train dev items, 8K): gga+pw-rtn - gga-rtn = +0.15 (19 / 4); gga-weyl - gga-rtn = -0.05; inside PW,
Weyl - RTN = -0.10; PW's state-error reduction is larger in short-time-constant heads (Spearman over 768 heads -0.89).
The question decides whether the T-4 state menu below 6 b can drop the buffer for a zero-byte dither (bias account) or
must keep recent writes exact (recency account).

## Units and size
GSM8K TEST, 300 items never used by the project for state codecs (exclude E-0064's 300 and E-0068's 300; seed 71071),
Qwen3.5-4B (decides), thinking mode, E-0064 sampler (seed 64000 + item) and token-level scorer, cap 16,384 (Q-014),
600 fresh items reserved (n per the precision step). Weights / KV BF16, only the GDN state quantized (conv state BF16). GGA@44 plan = E-0067's calibration (results/gga_plan.pt).

## Arms
fp; gga-rtn; gga-weyl; gga+pw-rtn (recent-write window, PW-S8 as published); gga+pw-delayed-rtn (same buffer bytes and
the same number of writes held exact, but the window holds writes aged W..2W instead of 0..W; merged when they leave);
pace48 (E-0064 arm). Bytes per arm measured as in E-0067.

## Two separate questions
### Q1 — menu decision (T-4 state codec below 6 b; decides the action)
D = acc(gga-weyl) - acc(gga+pw-rtn), paired over items (10,000 resamples, seed 71001, percentile 2.5 / 97.5).
Acceptable loss for the 1.03 b/value saved: delta = 0.02 (fixed now). Weyl REPLACES the buffer iff D lo95 > -delta;
the buffer is KEPT iff D hi95 < -delta; otherwise both stay on the menu. PACE48 vs gga+pw-rtn reported the same way.
### Q2 — mechanism (decides C-0153)
Premise check (bias removal), on shared teacher-forced fp trajectories (first 100 verdict items, first 2,048 decode
positions): the mean SIGNED state error propagated through the GDN transition (per head, relative to the head's state
norm, averaged over positions) under RTN, Weyl and PW. PREMISE holds iff |signed error| under Weyl is <= 0.5 x RTN's
(bootstrap over items, hi95) in the heads that carry >= 50% of the RTN error.
Recency contrast: Rc = acc(gga+pw-rtn) - acc(gga+pw-delayed-rtn), paired.
Precondition: G = acc(gga+pw-rtn) - acc(gga-rtn) has lo95 >= 0.05 (else INCONCLUSIVE).
- WIN (bias account): PREMISE holds AND Rc in equivalence (Rc lo95 > -0.04 and hi95 < +0.04) AND D lo95 > -delta.
- KILL (recency account): Rc lo95 >= +0.05 (exact RECENT writes matter, at equal bytes and write count), whatever the
  premise; if PREMISE fails the kill is recorded as "recency shown; bias untested by Weyl".
- otherwise HOLD. The interaction I = (gga+pw-weyl - gga-weyl) - G is NOT used (it conflates overlapping rescues).
Precision: before locking the run size, the executor recomputes from E-0067's per-item correctness bits the paired
variance of D, G and of a delayed-vs-recent contrast proxy; n = 300 unless that analysis shows the KILL / WIN
thresholds are not resolvable, in which case n rises to the 600 fresh items available (recorded before the run).
Cap rates, tokens, failure types, margins per arm reported.

```predictions
- {claim: C-0153, role: win, metric: verdict_win_flag, group: all, direction: above, threshold: 0.5}
- {claim: C-0153, role: kill, metric: verdict_kill_flag, group: all, direction: above, threshold: 0.5}
```

## Decision rule
| outcome | claim | next |
|---|---|---|
| WIN | C-0153 supported (after audit) | T-4 state menu: zero-byte dither below 6 b if Q1 says REPLACE |
| KILL | C-0153 refuted -> graveyard (revive_if: a dither shown to remove propagated signed error that still fails to match the buffer) | T-4 keeps a buffered state codec per Q1 |
| HOLD / INCONCLUSIVE | stays hypothesized | Q1 still decides the menu |

## Sanity
fp at 16K vs E-0068 a0 think (other items): same scorer, cap rates comparable; Weyl phase identity test (E-0067).

## Budget
6 arms x 300 items at 16K: ~32-40 GPU-h (E-0067 extrapolation; attention cost grows with length). Probe ~2 GPU-h.

## Review log
- rev 2 (review_1, 3 blocking): menu decision separated (direct Weyl - PW with a fixed acceptable loss); mechanism needs a measured bias-removal premise and a recency contrast at equal bytes / write count (delayed-window PW arm); interaction dropped; precision from E-0067 per-item bits before the run.
