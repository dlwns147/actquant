## Independent check — E-0179 gate 1

**The comparison is internally consistent, but the central C2 result cannot be independently reproduced from the archived records.**

### 1. Numerical verification

I checked the 64 raw E-0172 control output files, covering 16 plans × 512 prompts × 2 seeds. All 16 missing-exit counts match `code/gate179.py:10` after rounding.

| Measurement | Reported | Recomputed |
|---|---:|---:|
| Pooled replay reads | 4,016 | 4,016 |
| Resolved pairs | 63 | 63 |
| Eq. 8 Spearman | −0.22 | −0.22353 |
| Eq. 8 correct pairs | 25/63 | 25/63 |
| Resolved pairs excluding G7 | 50 | 50 |
| Eq. 8 Spearman excluding G7 | −0.45 | −0.44643 |
| Eq. 8 correct excluding G7 | 13/50 | 13/50 |
| G7 C2 | 27.7 | 27.6523 |
| G7 16-bit heads | 32 | 32 |

Sources include `../E-0172/results/data/out/ctl_*.jsonl`, `../E-0172/code/p2/select172.py:14-22`, `../E-0172/results/lock/plans/pool172.json:2-246`, and `results/agg/plan_sums179.json:16-76,185-199`.

The reported disagreement counts reconcile algebraically:

- Full pool: 25 + 24 − 2 = **47**.
- Excluding G7: 13 + 23 − 2 = **34**.

The archived aggregate contains E-0172 costs for only HX1017, DB7, G7 and R6. The remaining twelve plan vectors and gate stdout are unavailable locally. Consequently, I cannot independently verify either C2 correlation, either disagreement count, or the C1 results.

### 2. Code and comparison checks

- **Cost construction:** `code/grad179.py:115-149`, `code/rep179.py:93-100` and `code/aggregate179.py:14-28` implement the stated gradient objectives, projected errors and pooled squared means. The recorded SHA256 matches the aggregate manifest.
- **Gradient location:** The gradient is taken after the decoder-layer MLP, while the projected readout perturbation enters before it (`code/grad179.py:94-95,127-129`). This omits the same-layer MLP Jacobian from the first-order sensitivity interpretation.
- **Baseline:** The original E-0172 Eq. 8 scores reproduce the reported comparison. `code/gate179.py:15-17` masks 16-bit heads even for Eq. 8, whereas `../E-0172/code/mkplans172.py:10` uses every width column. Only G7 is affected, and the archived baseline produces the same reported ranking statistics.
- **Leakage:** E-0178 uses E-0155 calibration traces, which appear in E-0172's overlap exclusions (`../E-0178/code/mksplit178.py:8-10`, `../E-0172/results/lock/p1cal/pool_audit172.json:38`). The historical comparison remains non-independent, as disclosed.

### 3. Sensitivity and omitted outcomes

The recomputed paired SE range is **0.57–1.11 pp**. All 63 fixed-threshold pairs exceed twice their individual paired SE, but another 18 pairs also qualify under that criterion. Eq. 8 scores 34/81 under the individual-SE rule.

The baseline remains weak separately by seed, scoring 27/66 and 27/61. C2's corresponding seed-level performance cannot be checked.

One visible C2 failure is R6 versus DB7. R6 has 907 missing exits against DB7's 936, yet its C2 is higher, 10.922 versus 10.182. Both costs misorder this resolved pair.

The notebook records the teacher-match range, but the underlying logs are absent. The job records document retries and retained captures, so the exact override count cannot be established from submissions alone (`jobs.jsonl:13-27`, `code/run179.sh:7-9`).

### 4. Decisive check

A single CPU-only reanalysis on gs15 using the frozen cost table, original 16 plan files and E-0172 rows would settle the main outstanding comparison. Save all plan sums, pair decisions, both seed splits and the leave-G7-out results. Estimated cost is under five CPU minutes and zero GPU-hours.

```text
verdict: unclear
level: recomputed
problems: [results/agg/plan_sums179.json:80-214 missing twelve E-0172 plan scores needed to verify C1 and C2, code/grad179.py:94-95,127-129 gradient and perturbation locations differ, code/gate179.py:15-17 Eq. 8 masks 16-bit heads unlike the original baseline, jobs.jsonl:13-27 capture overrides and teacher-match range lack complete raw verification]
settle_by: One CPU-only gate reanalysis on gs15 saving all 16 plan scores and pairwise decisions, including seed splits and exclusion of G7, under five CPU minutes and zero GPU-hours.
```