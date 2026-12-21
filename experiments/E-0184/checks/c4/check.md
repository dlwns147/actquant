**Prioritize answer-phase precision, especially RB2, before committing to a new width allocation.** The corrected experiment establishes a large causal rescue on the selected Zebra histories. It does not establish that accumulated state error is harmless.

### Independent recomputation

I checked the mounted `E-0184/scored/q3Bf_*.jsonl` and `q3H_*.jsonl` outputs against the analysis code. All reported retention rates and rescue estimates match.

| Arm | pA retained / 96 | pB retained / 96 | pB rescue |
|---|---:|---:|---:|
| R0 | 20 | 26 | — |
| Rall | 94 | 96 | +72.9 pp |
| RB2 | 86 | 91 | +67.7 pp |
| RJ | 60 | 67 | +42.7 pp |
| RL | 58 | 80 | +56.2 pp |
| HX | 79 | 93 | +69.8 pp |

- All 240 baseline generations match bitwise across the original and corrected runs. The fixed decode is implemented in `code/br184q.py:30–49`.
- R0 parses 20/80 and 26/91 finished rows. The format failure is genuine.
- RB2 captures 66/74 and 65/70 of Rall’s rescue. All preregistered S, G and W thresholds pass.
- Retained controls reproduce 3/24 and 6/24 for R0 versus 24/24 at both points for Rall. No stopq arm lowers any control item's mean retention.
- Independent item-bootstrap calculations support the reported intervals, with endpoint differences of at most one continuation from the recorded finite bootstrap.

### What changes the interpretation

The branch fires **before reading `</think>`** (`code/br184b.py:165–168`). The thinking tokens remain fixed, but the delimiter transition and subsequent writes change. Complete rescue establishes that the inherited damage is recoverable. Earlier errors could still interact with subsequent quantization.

Two further qualifications matter for choosing layers.

- Rall rescue actually decreases by 4.2 pp from pA to pB. The paired bootstrap interval is approximately −14.6 to +6.3 pp. Equality is unproven, and the prediction of a smaller effect was directionally correct.
- RL rescue increases by 16.7 pp, but 9 of those 16 additional net retained continuations come from the change in its relative stopping rate. Its stronger pB effect cannot be attributed entirely to formatting.

The cheapest useful next experiment is a B2T replication on fresh non-benchmark structured prompts. Existing off-benchmark evidence uses other plans. A positive result would justify prioritizing RB2 in a budget-constrained width test.

```
learned: On selected Zebra histories, switching to exact recurrent writes at the closing-think transition restores 96/96 continuations. RB2 recovers 65/70 of that gain. Earlier damage remains potentially contributory.
next: Prioritize answer-phase RB2 precision. Hold the generalization and exclusive-cause claims pending independent evidence.
evidence: Mounted scored/q3Bf_00..03.jsonl:1–240 and q3H_00..03.jsonl:1–240; results/exp3/q3_effects.json:228–255,334–387; (96−26)/96 = 72.9 pp, (91−26)/70 = 92.9%; code/br184b.py:165–168.
settle_by: One B2T quad pB replication on 32 fresh structured histories, K=3, R0/Rall/RB2, 288 continuations, approximately 0.3–0.6 GPU-h estimated. Advance RB2 if Rall gains ≥20 pp and RB2 recovers ≥1/3 with both paired intervals excluding zero. Otherwise hold the corresponding generalization.
verdict: consistent
level: recomputed
```