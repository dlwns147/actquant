**Proceed with Exp 2 layer localisation, but keep the causal mechanism open.** The sustained interventions clear the preregistered advancement thresholds convincingly. The evidence supports prioritising future quantisation, while leaving room for accumulated state error and interactions with the cache.

### What reproduces

I recomputed the paired full-cap effects from the 600 full-cap records in `results/exp1/exp1_rows.jsonl`. The reported principal effects and advancement decisions match.

| Comparison | Control nostop | Intervention nostop | Difference |
|---|---:|---:|---:|
| Qcap p0 R1 | 20/24 | 6/24 | −58.3 pp |
| Qcap p1 R2 | 19/24 | 4/24 | −62.5 pp |
| Qcap p1 R5 | 19/24 | 4/24 | −62.5 pp |
| Qcap p1 R3 | 19/24 | 20/24 | +4.2 pp |
| FH p0 H2 | 4/16 | 14/16 | +62.5 pp |
| FH p0 H5 | 4/16 | 15/16 | +68.8 pp |
| FH p0 H4 | 4/16 | 4/16 | 0 pp |

The p1 R5 rescue holds separately on MATH (9/12 → 3/12) and Zebra (10/12 → 1/12). The threshold is correctly calculated as 58.33/3 = 19.44 pp. The original 7.7 pp floor is supported by E-0176 `results/p1_analysis.md:55,234`.

The intervention definitions and pairing agree with `code/mkspec184.py:15–30`, `code/br184.py:76–99,148–174` and `code/ana1_184.py:54–73`. The preregistration hash matches.

### What changes the interpretation

- **One-shot effects remain unresolved.** H4 at p0 changes the stopping outcome on six of sixteen histories, with three changes in each direction. Its aggregate zero has a −31 to +31 pp interval. R3 at p0 rescues 3/24, with an interval extending to 29 pp rescue. Neither establishes equivalence. P4 also fails literally at p3, where R3 carries 1/2 of R2’s effect.
- **Late loop rescue is weaker than the pooled result suggests.** At p3, R1 rescues 1/4 actual QL histories and 2/2 length-matched QO histories. The QL interval includes zero. Moreover, QL screening loop incidence increases from 1/36 to 7/36 under R1, +16.7 pp [2.8, 30.6]. These observations leave the attractor interpretation unsettled (`exp1_tables.md:41–42,61–62,426–427`).
- **P6 fails under its actual preregistered statistic.** The finding reports means, whereas `prereg.md:47–48` specifies medians. Recomputed medians are −0.573 versus −1.563 nats for QF R0/R1, and −0.394 versus −0.401 for FH H1/H0. Neither supports the predicted one-nat suppression. This is evidence about the original teacher-forced closing position only.
- **Two factual corrections are necessary.** Zebra parsing succeeds on 195/197 finished rows. The exceptions are `exp1_rows.jsonl:1058,1223`. All 192 twin pairs have matching recorded generation hashes, with overall reproduction medians of 20 and 316.5 tokens. The reported 96 pairs and 21.5/822.5 medians describe only the long jobs (`exp1_tables.md:1001`).

### Cheapest decisive next test

Use the planned forced layer sweep to nominate a layer group, then confirm that group with paired **free full-cap** rescue and reverse harm at p1. Include the controls and all-layer interventions in the same job. The forced KL statistic alone cannot establish termination rescue. R3 already reduces mean forced KL from 0.053 to 0.032 while worsening full-cap nostop (`exp1_tables.md:682–686,11–15`).

One 16,384-step job at the recorded 9.5 steps/s costs approximately **0.48 GPU-hours** before overhead. If the nominated group clears both frozen thresholds, proceed to error decomposition there. If it fails while the all-layer controls pass, investigate distributed effects and layer interactions before committing to a head-level cost.

The remote token-level outputs and execution logs were unavailable locally. I verified the archived derived rows, analysis code and summaries independently, without rerunning the experiment.

```text
learned: Sustained state-precision changes strongly affect termination on the selected DB7/K3 histories in both directions. The mechanism and the harmlessness of accumulated error remain unresolved.
next: Advance to layer localisation and require free full-cap confirmation before choosing a process-based state cost. Correct the format, twin and late-loop claims.
evidence: results/exp1/exp1_tables.md:6–25,86–105; p1 R5 (4−19)/24 = −62.5 pp; p0 H5 (15−4)/16 = +68.75 pp. exp1_rows.jsonl:1058,1223 contradict universal format retention.
settle_by: One paired p1 full-cap job for the nominated layer group, approximately 0.48 GPU-h plus overhead. Require rescue ≥19.44 pp and harm ≥7.7 pp with both intervals excluding zero. Otherwise test distributed effects if all-layer controls pass.
verdict: problem
level: recomputed
```