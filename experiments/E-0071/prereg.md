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
weights / KV BF16, only the GDN state quantized (conv state BF16). GGA@44 plan = E-0067's calibration (results/gga_plan.pt).

## Arms
fp; gga-rtn; gga-weyl; gga+pw-rtn; gga+pw-weyl; pace48 (E-0064 arm). Bytes per arm measured as in E-0067.

## Primary metric and rule
Primary (Claude gate): interaction I = (gga+pw-weyl - gga-weyl) - (gga+pw-rtn - gga-rtn), paired over items (each arm's
accuracy, 10,000 item resamples, seed 71001, percentile 2.5 / 97.5). Bias account predicts the buffer adds little once
dither has removed the bias: I <= -0.10 (buffer gain shrinks under Weyl by >= 2/3 of the RTN gain). Recency account
predicts I ~ 0.
Secondary: closure C = (gga-weyl - gga-rtn) / (gga+pw-rtn - gga-rtn) (joint bootstrap); per-head recency signature
(E-0067 probe method on the first 100 items: Spearman over heads of log error ratio vs log time constant).
Precondition: G = gga+pw-rtn - gga-rtn has lower 95% >= 0.05 (else INCONCLUSIVE).
- WIN (bias account): C lo95 >= 0.4 AND C point >= 0.7 AND I hi95 < -0.03.
- KILL (recency account): C hi95 < 0.3 AND I in [-0.05, +0.05] equivalence (I lo95 > -0.08 and I hi95 < +0.08).
- otherwise HOLD.
Cap rates, tokens, failure types, margins per arm are reported; a WIN additionally needs gga-weyl's cap rate <= gga+pw-rtn's + 0.05.

```predictions
- {claim: C-0153, role: win, metric: verdict_win_flag, group: all, direction: above, threshold: 0.5}
- {claim: C-0153, role: kill, metric: verdict_kill_flag, group: all, direction: above, threshold: 0.5}
```

## Decision rule
| outcome | claim | next |
|---|---|---|
| WIN | C-0153 supported (after audit) | T-4 state menu: zero-byte dither below 6 b; buffers dropped |
| KILL | C-0153 refuted -> graveyard (revive_if: a dither that is unbiased under the GDN transition) | T-4 keeps a buffered state codec (GGA+PW or PACE) |
| HOLD / INCONCLUSIVE | stays hypothesized | per-cap / per-arm report |

## Sanity
fp at 16K vs E-0068 a0 think (other items): same scorer, cap rates comparable; Weyl phase identity test (E-0067).

## Budget
6 arms x 300 items at 16K: ~32-40 GPU-h (E-0067 extrapolation; attention cost grows with length). Probe ~2 GPU-h.

## Review log
