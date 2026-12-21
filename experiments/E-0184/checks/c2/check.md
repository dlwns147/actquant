**Keep J = {11, 12, 14} as the target for mechanism experiments.** Both preregistered behavioral tests pass. Before incorporating J into a head-level cost, confirm the effect on fresh non-benchmark prompts as planned.

### Independent recomputation

I checked all 400 raw rows, their intervention settings, paired seeds, and full-cap outcomes. The reported effects and confidence intervals reproduce.

| Intervention | Rescue (pp) | Harm (pp) |
|---|---:|---:|
| J | −37.5 | +34.4 |
| M5 | −41.7 | +46.9 |
| All layers | −50.0 | +56.3 |
| C | 0.0 | +9.4 |

J also works in both tasks independently.

| Task | J rescue (pp) | J harm (pp) |
|---|---:|---:|
| MATH | −33.3 | +37.5 |
| ZebraLogic | −41.7 | +31.3 |

Two corrections matter for interpretation.

- **The Exp 1 p1 rescue reference is −62.5 pp**, not −54.2 pp. The latter is p0. This leaves the confirmation decision unchanged.
- **C has 80 two-bit heads versus J’s 60.** It matches J in layer count, not bit allocation. J substantially outperforms C, supporting layer-specific sensitivity and weakening a simple head-count explanation. The comparison cannot establish that bit allocation is irrelevant. C’s harm is entirely on MATH (+18.75 pp).

The 75% rescue and 61% harm figures are valid ratios of intervention effects. They do not establish additive causal contributions. The localization and confirmation stages also reused the same selected histories, making fresh-prompt validation the decisive next step.

```text
learned: J passes both behavioral thresholds at p1 on the selected benchmark histories. Its effect exceeds C’s on both outcomes.
next: Retain J for mechanism diagnosis. Correct the Exp 1 reference and hold any head-cost decision pending fresh-prompt confirmation.
evidence: /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0184/out/conf_{00,01}.jsonl:1–120,121–200. Q (17−35)/48 = −37.5 pp; F (15−4)/32 = +34.375 pp. code/br184b.py:90–113,165–171,199–200; code/ana_conf184.py:9–22; results/exp2/prereg_conf.md:6–13. Exp 1 correction: results/exp1/exp1_tables.md:10–15,91–95.
settle_by: One paired fresh E-0182 non-benchmark panel at p0, retaining J, C, baseline and all-layer controls, K=2. Approximately 0.5–0.6 GPU-hours at observed throughput. Require valid all-layer controls and both frozen J thresholds with CIs excluding zero. Pass advances J to cost development; failure with valid controls keeps the result benchmark-specific.
verdict: consistent
level: recomputed
```