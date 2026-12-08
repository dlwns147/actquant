# Audit E-0047

## Recomputed verdict

**HOLD overall.** Qwen produced six wrong-record answers in 200 prompts. That is exactly 3%, while the locked win row requires **above** 3%. The allocation-disagreement row clears its threshold for the two implemented allocators. Neither kill row is met. The prereg’s prose says `>= 3%`, but the machine-readable row and reference scorer both use strict inequality. That distinction decides the experiment-wide verdict. [Locked prereg](experiments/E-0047/prereg.md) · [Per-unit rows](experiments/E-0047/results/per_unit.jsonl) · [Reference scorer](scripts/score.py)

| Claim | Registered row | Recomputed value | Reference-scorer 95% interval | Decision and margin |
|---|---|---:|---|---|
| C-0145 | Win above 3% | 6/200 = 3.00% | Unavailable, one aggregate | Misses at equality. One additional wrong record would clear it. |
| C-0145 | Kill below 0.5% | 6/200 = 3.00% | Unavailable, one aggregate | Misses by 2.50 percentage points. |
| C-0146 | Win above 15% | 644/768 = 83.85% | Unavailable, one aggregate | Clears by 68.85 points for the fitted plans. |
| C-0146 | Kill below 5% | 644/768 = 83.85% | Unavailable, one aggregate | Misses by 78.85 points for the fitted plans. |

I recomputed a **prompt-level Wilson 95% interval of 1.38–6.39%** from 6/200. It crosses the C-0145 win threshold and excludes the kill threshold. For C-0146, all 768 heads of the two frozen plans are observed. Their disagreement is exact for those plans. The records do not estimate how much it would change if the plans were fitted on different calibration text. The archived production log’s `[value, value]` intervals were inspected only. The supplied reference scorer explicitly returns no interval for one aggregate and flags it in a full run. [Archived score](experiments/E-0047/results/score.log) · [Reference interval logic](scripts/score.py)

## Per level and outputs

The two deciding `group=all` units both carry `model=Qwen3.5-4B`, `layer_type=recurrent`, and `state_bits=4`. Their context labels are `all` for lookup and `cal2048` for allocation. Each of those factor levels reproduces its row value and has one aggregate. Other levels have no observations **under the deciding metric names**. The separately named arm and context rows recover the following breakdown. [Per-unit rows](experiments/E-0047/results/per_unit.jsonl)

**C-0145.** Cells are wrong-record counts. The denominators at 4K, 8K and 16K are 67, 67 and 66 respectively. At four-bit recurrent writeback, **only Qwen at 4K clears 3%**. Qwen at 8K is just below it at 2/67. Nemotron’s pooled 1/200 equals its strict kill boundary. [Arm and context results](experiments/E-0047/results/summary.md)

| Model | Arm | 4K | 8K | 16K | All / 200 |
|---|---|---:|---:|---:|---:|
| Qwen | Full precision | 0 | 1 | 0 | 1 |
| Qwen | Recurrent 4-bit snapshot | 0 | 3 | 0 | 3 |
| Qwen | Recurrent 4-bit writeback | 3 | 2 | 1 | 6 |
| Qwen | Address layers, 4-bit | 0 | 1 | 0 | 1 |
| Qwen | Control layers, 4-bit | 1 | 1 | 0 | 2 |
| Qwen | Attention KV, 2-bit | 1 | 5 | 4 | 10 |
| Nemotron | Full precision | 0 | 0 | 0 | 0 |
| Nemotron | Recurrent 4-bit snapshot | 0 | 0 | 0 | 0 |
| Nemotron | Recurrent 4-bit writeback | 0 | 0 | 1 | 1 |
| Nemotron | Attention KV, 2-bit | 2 | 2 | 13 | 17 |

The six Qwen writeback errors are identifiable two-word records. All 200 generations used four tokens, and the parser’s acceptance of trailing text did not inflate this row. On `s470452-24`, Qwen returned “lazy seal” for “clever camel,” with a gold-versus-best-other-record margin of −0.25 and gold first-token probability 0.398. On `s470452-82`, both full precision and writeback returned “white crab” for “kind hawk.” Thus five of the six errors were new relative to full precision. The registered metric counts all six. The attention-only arm also produced seven malformed Qwen answers and one Nemotron splice, which the wrong-record metric correctly excludes. [Generated outputs](experiments/E-0047/results/outputs.jsonl) · [Paired examples](experiments/E-0047/results/examples.txt)

Address versus control gave a paired wrong-record difference of −0.5 percentage points, SE 0.5 points. The address arm’s single error was already present at full precision. Restoring layers 9, 1 and 12 accounted for 14/65 successful layer–prompt restorations, or 21.5%. Those 65 fixes come from repeated interventions on six errors. The signals also show why state error alone is insufficient for localization. On the correctly answered `s470452-0`, layer 5 had relative state error 0.2022 and the gold first-token probability still reached 0.945. [Metrics](experiments/E-0047/results/metrics.json) · [Qwen prompt records](experiments/E-0047/results/c0145_Qwen3.5-4B/main_rows_a0of1.jsonl)

**C-0146.** For Qwen’s 24 recurrent layers, disagreement exceeded 15% in **every** layer. At nominal four bits the range was 19/32 to 32/32 heads per layer, totaling 644/768. At six bits it was 16/32 to 32/32, totaling 676/768. The six-bit result is descriptive. Allocation used eight 2,048-token calibration segments. Lookup length varies only in the subsequent evaluation of those fixed plans. There is no allocation-disagreement measurement for Nemotron or attention layers. [Allocation tables](experiments/E-0047/results/summary.md)

| Qwen lookup arm | Correct at 4K / 22 | Correct at 8K / 21 | Correct at 16K / 21 | Mean gold-answer NLL |
|---|---:|---:|---:|---:|
| Full precision | 22 | 21 | 21 | 0.0211 |
| Uniform 4-bit | 22 | 21 | 21 | 0.0657 |
| GGA-style 4-bit | 22 | 20 | 19 | 0.3845 |
| Direction 4-bit | 0 | 0 | 0 | 22.7954 |
| Uniform 6-bit | 22 | 21 | 21 | 0.0243 |
| GGA-style 6-bit | 22 | 21 | 21 | 0.0619 |
| Direction 6-bit | 11 | 8 | 5 | 5.6685 |

All 64 four-bit direction outputs were malformed. On `s470453-0` the model generated “a 2228” for “orange lion,” with gold first-token probability 0.002 versus 0.992 at full precision. At six bits the direction arm produced 34 malformed answers and six wrong records. GGA-style allocation beat direction on lookup, while uniform allocation had lower gold-answer NLL at **each context length and both budgets**. The pooled GGA-minus-uniform differences were +0.319 nats at four bits and +0.0376 at six bits, with reported paired SEs of 0.0876 and 0.0103. The paper’s allocation-only gain used STEPQuant as its comparator. This run supplies no estimate of that gain. [Lookup results](experiments/E-0047/results/summary.md) · [Generated examples](experiments/E-0047/results/examples.txt) · [Paper](https://arxiv.org/html/2610.39931v1)

## Validity

- **PASS — registered coverage.** Each deciding row has the required one aggregate. The underlying records cover 200 main prompts per implemented arm, 768 Qwen heads per allocation, and 64 prompts per allocation-evaluation arm. Address/control selection and restoration were Qwen-only.
- **PASS for point decisions, FAIL for archived uncertainty — production scorer.** The smoke record and full score log use the production path. The recorded values and strict row decisions agree with the supplied scorer. Its current singleton handling differs from the archived log on all four intervals. [Smoke score](experiments/E-0047/results/smoke/score_smoke.json) · [Full score](experiments/E-0047/results/score.log)
- **PASS — fit/evaluation unit separation.** Layer selection, main lookup and allocation evaluation use seeds 470451, 470452 and 470453. GGA and direction fit on language-model text. Lookup filler comes from the same WikiText training corpus, so passage-level disjointness is unverified. Restoration deliberately reuses the main errors it diagnoses. [Lookup code](experiments/E-0047/code/c0145.py) · [Allocation code](experiments/E-0047/code/c0146.py)
- **FAIL — matched-excess-NLL control on evaluation.** The selected address/control sets had excess NLL 0.0140/0.0155 on selection prompts and 0.00951/0.07065 on main prompts. The paired baseline and prompt IDs match. The measured control damage is 7.4 times the address damage on evaluation. [Metrics](experiments/E-0047/results/metrics.json)
- **PASS for internal nominal budget, FAIL for the registered paper-replica check.** Both implemented allocators satisfy the same bit sum over equal-sized heads. The direction objective counts lost and reversed updates weighted by mean squared reader queries. The GGA implementation uses the squared-adjoint residual cost, but omits the paper’s 32 FP16 pivots and admits INT2 at nominal six bits. The lookup comparison uses uniform allocation. [Allocation code](experiments/E-0047/code/c0146.py) · [Paper, Appendix B](https://arxiv.org/html/2610.39931v1)
- **FAIL — job timestamps.** All eight launches have terminal records and all eight return codes match their logs, including the initial Part A failure. `smoke2` records a start 16 seconds early. The `full-qa` end is 35 seconds late. The `full-qb` end is 32,635 seconds late. Both full logs contain successful EXIT stamps. [Job manifest](experiments/E-0047/jobs.jsonl) · [Run logs](experiments/E-0047/results/logs)
- **PASS — prereg lock.** Recomputed SHA-256 `ed0448d2536a7425210285785657e7c9781e5caa7079aeff58d434febcde5230` matches the lock. [Lock](experiments/E-0047/prereg.lock)
- **PASS — citation identity.** The prereg’s cited identifier resolves to Huang, Huang and Yin, *Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows*. I checked the title, allocation method and comparison in the paper. [arXiv record](https://arxiv.org/abs/2610.39931)
- **PASS — sanity and smoke continuity.** Eight-prompt wrapper-versus-stock parity had maximum logit difference zero on both models under identical calls. Quantizer rounding, 16-bit identity and KV mutation have recorded checks. Smoke3 and both full launches record the same experiment and library revisions. Excluding the later `examples.py` reproduces the full smoke code hash. The imported hybrid library source is absent from the audit bundle, which limits independent verification of its internals. [Sanity results](experiments/E-0047/results/partA/partA.json) · [Smoke record](experiments/E-0047/results/smoke/smoke.md)
- **FAIL — scope of recurrent writeback.** Each lookup starts with an FP context prefill, quantizes its terminal state once, then applies recurrent writeback through the question and answer. The 4K–16K document updates therefore cannot establish the wrong-record rate under quantized writeback throughout document ingestion. [Arm runner](experiments/E-0047/code/common.py)
- **PASS — aggregate reconciliation.** The deciding values agree across `per_unit.jsonl`, `metrics.json`, the summary tables and the underlying prompt counts or per-layer head counts. No result figures were supplied. [Metrics](experiments/E-0047/results/metrics.json) · [Summary](experiments/E-0047/results/summary.md)

## What could not be scored or checked

The four formal rows are scorable. Their registered aggregate-level intervals are unavailable. The records support neither a calibration-to-calibration interval for disagreement nor a corrected value for full-document writeback or paper-faithful GGA versus STEPQuant. Those are the limits on interpreting the two claim-level outcomes. The experiment-wide **hold** follows directly from the locked thresholds.

```audit
pass: true
verdict: hold
interval: "All four reference-scorer CIs unavailable (one aggregate each). Supplemental C-0145 prompt-level Wilson 95% CI 1.38–6.39%. C-0146 disagreement is exact for the two fitted plans."
blocking: []
nonblocking:
  - class: V
    flip: "hold -> hold"
    bound: "6/200 wrong records after FP document prefill; 5/200 newly wrong relative to FP. Zero document-prefix updates used quantized writeback."
    finding: "C-0145 measures lookup from a quantized terminal context state followed by question/answer writeback. The rate under writeback throughout document ingestion is unknown."
    fix: "Record the prefill boundary alongside the rate. A full-document claim requires writeback during context ingestion."
  - class: V
    flip: "hold -> hold"
    bound: "Address/control excess NLL was 0.00951/0.07065 on evaluation. The one address-arm wrong record was also wrong at full precision."
    finding: "The selected control does not establish a damage-matched address-layer effect on evaluation prompts."
    fix: "Report the paired rates as an unmatched evaluation contrast and retain the selection-set match separately."
  - class: V
    flip: "hold -> hold"
    bound: "644/768 heads disagree at four bits under the implemented plans. The replica has zero FP16 pivots versus the paper's 32, and its four-bit GGA-style arm scores 61/64 against uniform's 64/64."
    finding: "C-0146 clears its numerical feasibility threshold for the implemented allocators. The paper's allocation-only gain direction remains unscored."
    fix: "Label the measured plan as integer-only GGA-style allocation. Use the paper's pivot and budget rules and STEPQuant comparator to score the replica claim."
```