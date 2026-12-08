Candidate A gives the stronger test of why a compressed model returns the wrong value for a queried key. Exchanging payloads and moving records independently can show whether an error follows a particular key, a context position, or a difficult part of the answer. [INFER] Candidate B identifies the cheapest historical check, but overstates what archived answers and an interval containing zero can establish. [INFER] Neither candidate establishes that retrieval explains the knapsack baseline’s advantage over `s0le`, the project’s search-selected configuration, at either target memory budget. [OBS:context/LEDGER.md] [INFER]

## Candidate A

**Fatal flaws.** None identified. A treats the crossed experiment as a test of observable retrieval behavior and explicitly leaves open which internal component produced it. That distinction makes the result interpretable even if several mechanisms coexist. [OBS:candidates/A.md] [INFER]

**Evidence problems.** A’s paper citation checks out. The authors studied key–value retrieval and found that moving relevant information can change performance. That supports including a position control. The compression-specific prediction still needs a paired comparison of the two configurations. [*Lost in the Middle: How Language Models Use Long Contexts*](https://arxiv.org/abs/2307.03172) [FACT:arXiv:2307.03172] A also calls E-0010 (the archive byte recount and panel comparison) “queued,” although the supplied run state lists it as running. Its results were still pending. [OBS:STATE.yaml]

**Fixable weaknesses.** A omits the most relevant historical constraint. At 5.155 GiB, only fine-grained question classification survived the taskwise Holm correction for multiple comparisons. At 5.762 GiB, coarse question classification and two summarization tasks survived. Reporting the paired, weighted retrieval contribution at each budget would show how much of each aggregate gap retrieval could plausibly explain. [OBS:context/LEDGER.md] [INFER] A should also retain the registered falsifier for C-0043 (compression causes two queried keys to retrieve the same record). A sufficiently precise upper bound near zero on the **between-configuration excess** of collisions counts against the claim even when errors show no reproducible preference for a position or payload. [OBS:knowledge/claims.jsonl]

**Unique value.** A identifies the first token that distinguishes the two payloads and tests the suffix with both models given the same correct prefix. If both values start with the same tokens, the model can copy from the wrong record and appear correct until the suffix. A’s design directly tests that ambiguity. It also uses independently sampled record pairs as the units of uncertainty, so repeated queries and rearrangements of one pair do not inflate the apparent sample size. [OBS:candidates/A.md] [INFER]

**Clarity.** “Both queries follow the same key” needs an explicit counting rule. For each base pair and arrangement, record whether querying either key produces the same record’s complete payload. One of those two responses is correct by construction. Comparing the frequency of that joint event between configurations makes the proposed collision measurement reproducible. [INFER]

## Candidate B

**Fatal flaws.** Two errors invalidate B’s principal discrimination claims. First, it says archived output classification separates five explanations. If the same distractor key occupies the favored slot throughout the observed examples, returning its payload is equally consistent with key confusion and position preference. The archive can count such errors, but causal separation requires independent variation or evidence that the archive already supplies it. [OBS:candidates/B.md] [INFER] Second, B treats a confidence interval covering zero as evidence that retrieval is irrelevant. A wide interval can cover both zero and a contribution large enough to matter. Conversely, a precisely estimated positive contribution can be too small to explain much of the aggregate gap. The relevant test bounds the weighted contribution against a stated threshold for practical importance at each budget. [INFER]

**Evidence problems.** B correctly reports which tasks survived Holm correction. It overreads the historical finding that, at 4.548 GiB, 69 of 178 retrieval items with a correct top-ranked first token still failed generation. That observation supports inspecting later tokens, but gives no evidence of correct record selection unless the first token distinguishes the records. [OBS:context/LEDGER.md] [INFER] Likewise, a configuration exceeding its budget under an earlier tolerance documents an eligibility problem. It establishes no discrepancy between reported bytes and an independent recount. B gives no literature citation, and its estimates of graphics-processor time are explicitly unmeasured. [OBS:candidates/B.md] [OBS:knowledge/graveyard.jsonl]

**Fixable weaknesses.** Restore the full falsifier for C-0037 (memory miscounting inflates the baseline advantage). Agreement within 0.5% of budget and unchanged eligibility must also preserve which configuration uses more memory. [OBS:knowledge/claims.jsonl] Remove the table’s prediction that every retrieval mechanism yields a positive target-budget contribution. Both configurations could exhibit the mechanism equally often at a target budget, even if it explains a difference elsewhere. For the obsolete-value hypothesis, first establish that archived prompts contain updates to the same key and specify which occurrence governs the answer. [INFER]

**Unique value.** Preserve B’s archive-first analysis as a descriptive measurement. Where prompts and generations can be joined, tally exact distractor payloads, corrupted target payloads, and ambiguous outputs on the same items for both configurations. B’s suggestion to check for repeated keys costs no new generation and determines whether obsolete-value errors are even observable in the historical task. [OBS:candidates/B.md] [INFER]

**Clarity.** B defines a “physical record” by its fixed position and later says an error follows the physical record independently of position. Naming the key string, assigned payload, and occupied slot separately resolves the ambiguity. The historical count should also retain its denominator throughout: 178 items **with a correct top-ranked first token**. [OBS:candidates/B.md] [OBS:knowledge/claims.jsonl]

## Head-to-head judgment

Prefer **A** for the mechanism test. Its independent exchanges can distinguish explanations that produce identical archived answers. Keep B’s paired archive tally and budget-specific contribution estimates to establish how often the behavior occurs and how much historical score it could explain. [INFER]

```verdict
preferred: A
fatal:
  A: []
  B:
    - "Archived error categories cannot distinguish key preference from position preference without independent variation."
    - "A confidence interval containing zero cannot establish that retrieval contributes negligibly to the target-budget gap."
fabrication_suspected:
  A: []
  B: []
```