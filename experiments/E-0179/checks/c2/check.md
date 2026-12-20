## Verdict — problem

The reported ranking results match the saved outputs. Two issues remain with the preregistered V7 variant and the interpretation of the sampler evidence.

### Recomputed

- All 16 missing-exit counts match the raw E-0172 `ctl_{short,long}_*_s{1,2}.jsonl` records, with 1,024 observations per plan. The scoring labels match `E-0172/results/probes/p1.md:17–32`.
- The 2-percentage-point threshold gives **63 resolved pairs**, including 13 involving G7, leaving **50** without G7.
- Independently ranking the recorded Eq. 8 costs reproduces 25/63 and Spearman −0.224, falling to 13/50 and −0.446 without G7.
- Every reported variant score matches `results/agg2/gate2.json:2–64` and `gate2b.json:2–7` at the displayed precision. V1 improves on V0 by two pairs, and on V8 by eleven, both with and without G7.
- The archived plan sums cover only four distinct E-0172 plans. V1 correctly orders four of their five resolved pairs, reversing R6 versus DB7.

### Problems

1. **V7 differs from the frozen formula.** `log.md:14` specifies a sum of headwise downside variances. `code/gate2_179.py:19–26` sums signed projections across heads before calculating downside variance. Cross-head cancellation and covariance can change the result. The reported 24/63 therefore evaluates a different variant.
2. **The mechanism conclusion exceeds the evidence.** `finding.md:17–19` rules out local closing decisions. `code/grad2_179.py:124–131,199–207` evaluates support using FP32 replay logits, and `code/readpos179.py:3–10` samples every 32 writes. This does not establish whether quantization changes closing-token support at intervening positions or on actual evaluation trajectories.

The comparison is exploratory. The same 16 plans informed variant selection, as acknowledged. The recorded byte budgets differ by at most 512 bytes. The raw projection archives are absent locally, so I could not independently reconstruct every variant, verify the zero-support count, or substantiate the 3.85 GPU-hour total beyond the notebook.

**Most useful next measurement:** On the existing gs15 raw archives, recompute the frozen headwise V7 formula and export all per-plan scores and per-trace support counts. This requires CPU processing only, approximately minutes and zero additional GPU-hours. The causal interpretation would remain unproven.

```text
verdict: problem
level: recomputed
problems: [log.md:14 vs code/gate2_179.py:19–26 — V7 aggregation differs from frozen formula, finding.md:17–19 vs code/grad2_179.py:199–207 and code/readpos179.py:3–10 — local-closing mechanism ruled out beyond available evidence]
settle_by: CPU rescore of archived raw_t0..11.npz with frozen V7, per-plan predictions and per-trace support counts, minutes, 0 GPU-h
```