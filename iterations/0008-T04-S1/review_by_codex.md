**B is the stronger design for C-0032**, the hypothesis that changing the activation-aware weight quantization calibration sample can reverse the knapsack baseline’s lead over `s0le`, the configuration selected by prose search. B measures the signed difference in the eight-family benchmark score under each matched draw. A could stop after measuring a change in answer probabilities that has no established relationship to that difference. Neither candidate presents new calibration draws, so the hypothesis remains open. [INFER]

## Candidate A

**Fatal flaw.** A would stop before full evaluation if the draw-induced change in mean gold-answer log-probability on TREC, a question-classification task, falls below 20% of the difference between configurations. The mean can stay fixed while different questions cross a decision boundary. An unmeasured task can also reverse the overall gap. Conversely, both configurations can show large probability changes in the same direction while their advantage stays fixed. The gate can therefore stop the experiment precisely when the predicted reversal occurs. A failed gate leaves C-0032 untested and cannot justify weakening it. [INFER]

**Evidence problems.** The archived task analysis identifies TREC fine as the sole result surviving multiple-comparison correction at 5.155 GiB. At 5.762 GiB it identifies TREC coarse **and two summarization tasks**, `samsum` and `multi_news`. The prominent `json_kv` retrieval gain occurred at 4.548 GiB, outside the target pair. This matters because A uses the historical task pattern to choose which measurements control the gate. [OBS:knowledge/graveyard.jsonl] A’s two calibration citations are genuine, although A reports relying on an earlier literature check. Neither citation supplies a validation of its 20% stopping threshold. [On the Impact of Calibration Data in Post-training Quantization and Pruning](https://arxiv.org/abs/2311.09755) [FACT:arXiv:2311.09755] [Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs](https://arxiv.org/abs/2405.20835) [FACT:arXiv:2405.20835] [INFER]

**Fixable weaknesses.** Replay an original draw at a **target budget**, with the original calibration examples and quantizer settings. Agreement within 0.1 nats on a mean log-probability at 4.548 GiB can conceal item-level discrepancies and cannot validate either target artifact. Likewise, changes in quantized weights can document what calibration changed, but their size alone cannot establish that the generated answers changed. The proposed two-draw logit comparison across five configurations cannot bound the reliability of their benchmark ranking without measuring that ranking. [INFER]

**Unique value.** Keep the same-draw quantizer replay. It tests a different failure mode from scoring identical saved outputs twice. A also identifies the calibration loader’s corpus, sample size, sequence length and seed as concrete provenance checks. Per-item margins and output flips would help explain a measured reversal if collected alongside the full verdict. [INFER]

**Clarity.** “Draw-to-draw change” needs a formula specifying how the three draws and two arms are combined and what happens when the between-arm denominator approaches zero. The brief also turns three stable draws into the conclusion that the lead “is an allocation effect.” Three stable draws would count against variability of the specified size under the sampled calibration procedure. They would leave the frequency of rare reversals uncertain. [INFER]

## Candidate B

**Fatal flaws.** None identified. Matching the actual calibration examples across both intact configurations and computing a signed benchmark gap per draw directly tests the hypothesis. Checking archive provenance before counting the original draw prevents an unmatched historical comparison from being treated as a replicate. [INFER]

**Evidence problems.** B accurately reports the archived knapsack leads of 0.87 macro points at 5.155 GiB and 1.06 points at 5.762 GiB, each from one archived comparison. Its cutoffs of 0.7 and 0.3 macro points also come from the hypothesis ledger. [OBS:CHARTER.md] [OBS:knowledge/claims.jsonl] B omits the nearest related work. The shared literature matrix already records a study of calibration-dependent method ordering. The remaining question is whether the effect occurs for **these fixed allocations, budgets and benchmark weights**. [OBS:knowledge/literature/matrix.csv] [Certifying Compressed Language Models: An Audit and a Statistical Toolkit](https://arxiv.org/abs/2608.15046) [FACT:arXiv:2608.15046]

**Fixable weaknesses.** B’s eight GPU-hours per evaluation is the break-even allowance for eight new evaluations under the 64-GPU-hour cap. If the archived draw fails provenance checks, twelve fresh evaluations must average at most 5.33 GPU-hours each, including overhead. Give a timing-based cost estimate for both cases. Add A’s same-draw quantizer replay, since B’s duplicate-output check exercises only pairing and scoring. Also specify which logit or generated-output discrepancy would trigger a scoring audit. Merely retaining those outputs leaves their role in the decision unclear. [INFER]

**Unique value.** B resamples each underlying question jointly across configurations, draws and budgets, preserving dependence when coarse and fine labels share a question. Recovering the published gaps also tests pairing and weighting on distinct outputs, where the identical-copy check is silent. Reporting all six gaps lets a reader distinguish a reversal confined to one budget from a change in magnitude with stable rankings. [INFER]

**Clarity.** Replace “sufficiently narrow” with an explicit interval rule. Report separately whether the three observed gaps satisfy the ledger thresholds and whether resampling questions resolves the signs. B adds the latter requirement for support, so a reversal can satisfy the numerical prediction yet remain uncertain over benchmark items. Neither calculation establishes how often future calibration draws would reverse the ordering. [INFER]

## Head-to-head judgment

Prefer B because it measures the predicted reversal directly and allows an inconclusive outcome when the evidence is imprecise. Retain A’s target-budget quantizer replay and item-level diagnostics, and use measured runtimes to decide whether the full experiment fits the cap. [INFER]

```verdict
preferred: B
fatal:
  A:
    - "The unvalidated TREC log-probability gate can stop full evaluation and weaken the hypothesis even when the eight-family benchmark gap reverses."
  B: []
fabrication_suspected:
  A: []
  B: []
```