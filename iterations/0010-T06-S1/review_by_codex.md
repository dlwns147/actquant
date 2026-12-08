**Prefer B for the next experiment.** C-0034 is the hypothesis that, among intact configurations at equal memory, mean attention-key cache precision predicts retrieval accuracy better than mean weight precision, and that lower-key-precision configurations lose more recall as context grows. [OBS:knowledge/claims.jsonl] B directly tests the first prediction on archived outputs and leaves the length prediction open. A identifies a valuable length follow-up, but its decision rules could retire the claim on evidence that does not test its stated falsifier. [INFER]

## Candidate A

**Fatal flaws.** A’s archive analysis could send C-0034 to the graveyard if the two budgets give opposite signs for a **weight-adjusted slope in gold-answer log probability**. The ledger specifies a slope in retrieval score and compares the predictive performance of mean key bits and mean weight bits. Conditioning on attention-weight precision can reverse a marginal slope when the two precisions covary. Gold-answer probability can also change while the generated answer stays correct. A resolved reversal in A’s statistic therefore need not contradict the ledger prediction. [OBS:knowledge/claims.jsonl] [INFER]

A’s second experiment changes key precision on one base configuration at each budget, changing actual memory in the process. A flat response would establish local insensitivity over the tested settings. It would not settle whether key precision predicts differences across intact, equal-memory allocations. Its proposed controls compound the problem. Raising cache keys to 16-bit floating point changes the input to the computation, so reproducing the original logits is not a known answer. Requiring a large loss with two-bit keys assumes the effect being tested. Replaying the original key setting on the same hardware would provide a valid identity check. [OBS:candidates/A.md] [INFER]

**Evidence problems.** The historical key swap moved mean gold-span log probability from −6.06 to −6.27 in one same-device comparison over 200 retrieval prompts at 4.548 GiB. The reported values support a small observed difference, but the record supplies no equivalence bound for calling it “unchanged.” The reported 6–8% gap recovery at the target budgets concerns question classification, so it gives little direct evidence about retrieval. Likewise, the historical 2.8-unit improvement came from swapping query and key **projection weights**, with a quantization-scale change. It does not calibrate the expected effect of a cache-key bit step. [OBS:context/PROJECT_recent.md] [INFER]

**Fixable weaknesses.** Audit actual memory and unique configurations before fitting. The proposed ±0.02 GiB band admits over-budget rows, and a half-bit range alone establishes neither independence from weight precision nor robustness to one influential configuration. For the length follow-up, first verify that the same independent configurations have comparable outputs at both lengths and meet the relevant caps. The historical change from +4 to −32 recall points describes a pick’s advantage over the knapsack comparator across lengths. It does not establish a within-configuration recall drop or the availability of a multi-configuration panel. The runtime estimate also needs to account explicitly for both tasks and the longer contexts before scheduling. [OBS:CHARTER.md] [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] [INFER]

**Unique value.** Preserve A’s distinction between limited key-bit variation in the small **scored panel** and limited variation in the larger **search archive**. The latter can reveal a coverage gap without assigning retrieval scores to untested configurations. Also preserve the explicit length follow-up and the historical observation that four-bit background weights previously masked sensitivity to key precision. That observation gives a concrete reason to report the weight background for each configuration. [OBS:context/LEDGER.md] [INFER]

**Clarity.** Define `s0le` as the project’s existing search pick, give the direction of each contrast, and identify what “top-1” counts. A reader needs to distinguish correct next tokens under a supplied gold prefix from fully correct generated values. The two endpoints can disagree on suffix-copy failures. [OBS:CHARTER.md] [OBS:candidates/A.md] [INFER]

## Candidate B

**Fatal flaws.** None for the limited conclusion B proposes. It compares predictors on held-out configurations, measures exact retrieval accuracy on common prompts, and explicitly limits query-resampling uncertainty to the configurations observed. It also allows the archive audit to return an inconclusive result before any GPU expenditure. [OBS:candidates/B.md] [INFER]

**Evidence problems.** B accurately restates the ledger’s directional prediction and the charter’s count of five independent arms. The charter identifies storage locations, but does not verify a complete, aligned set of generations and logits for every eligible configuration at both budgets. Treat coverage as an audit result. Also distinguish the ledger prediction from B’s proposed operational choices. Mean absolute prediction error and the tally of queries won by each member of a pair are B’s choices for testing the claim. [OBS:CHARTER.md] [OBS:knowledge/claims.jsonl] [OBS:candidates/B.md] [INFER]

**Fixable weaknesses.** Strengthen the constructed-data check. Two predictors can have opposite rankings yet be exact affine transforms of one another. With unrestricted linear fits, both then achieve zero held-out error, even when recall was constructed from key bits. Use a non-collinear panel with variation in every training fold, and require the planted predictor to beat its rival. For the real panel, freeze the memory-accounting unit, minimum usable coverage, and treatment of zero-variation folds before reading accuracy. Define what an aligned token or logit audit would have to reveal to invalidate an apparent retrieval disagreement. [INFER]

**Unique value.** Preserve the count of configurations where key and weight precision predict opposite orderings, together with the paired counts of queries each configuration alone answers correctly. These make the comparison inspectable. Holding out whole configurations checks prediction across allocations, while resampling shared queries measures prompt uncertainty. Reporting both prevents a large prompt count from disguising a small configuration count. [OBS:candidates/B.md] [INFER]

**Clarity.** “One configuration determines the conclusion” needs an explicit rule, such as loss of the claimed direction when that configuration is omitted. B should also name the nearest historical work. The earlier key swap tested a component change at one budget, and the closed needle-retrieval work tested a search objective. B asks a distinct question about prediction across intact allocations. Neither candidate makes a verified literature comparison, so the synthesis should make no claim of external novelty. [OBS:context/PROJECT_recent.md] [OBS:knowledge/graveyard.jsonl] [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]

## Head-to-head judgment

B offers the higher-value next step at an estimated zero GPU-hours because its endpoint, comparison unit and predictor comparison match the 16K claim. Incorporate A’s broader coverage audit and retain its paired 16K-to-32K measurement if eligible configurations exist. Whether key precision actually predicts retrieval remains unknown. [INFER]

```verdict
preferred: B
fatal:
  A:
    - "The archive decision rule can retire the claim using an adjusted log-probability slope that differs from the registered retrieval-score slope."
    - "The intervention decision rule can retire an equal-memory predictive claim from a local variable-memory response, using controls whose expected outcomes are unknown."
  B: []
fabrication_suspected:
  A: []
  B: []
```