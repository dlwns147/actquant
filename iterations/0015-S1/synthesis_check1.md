I compared `synthesis.md` against both candidates, both reviews and the ledger text of the focus claims. I think it is faithful and the preregistrations can be run as written, so my verdict is approve. I found no real faithfulness or validity problems; the few weak spots are listed as non-blocking notes below.

## 1. Dropped items
Every substantive item from either candidate is either kept or dropped with a stated reason:
- **Kept from A:** the per-task contribution analysis, including `json_kv`'s share of the gap. A's check of whether the 16-bit uncompressed reference (FP16) was wrong on the knapsack's exclusive wins is kept as a hand-off to thread T09. Also kept: the end-of-sequence check after a correct partial answer, the loss-type tagging, the classification and in-context-learning prompts, and the projection checks with planted noise.
- **Kept from B:** the integer-byte recount with its one-byte boundary fixture, joint resampling of question clusters, and the count of prompts where the two diagnostics favour opposite arms.
- **Deferred:** A's crossed retrieval probe, for two stated reasons. The archived per-task table (G-0141) puts the target-budget gains in TREC classification. And the revival conditions of the closed retrieval entries G-0065 and G-0083 have not been verified.

## 2. Distortion or overstatement
None found. Each decision rule matches the ledger:
- **C-0036 (does the six-task panel keep the eight-family sign?):** the prediction and falsifier match `claims.jsonl` word for word. A's reversed labels were correctly dropped.
- **C-0037 (memory miscounting):** the 0.5%-of-budget rule matches the ledger, including its eligibility and ordering conditions.
- **C-0039 (error along answer-separating directions):** it is now tested at the two target budgets only, which is what the claim predicts.
- **C-0042 (answer stability under shuffles):** the four-budget signs and the 0.98 saturation falsifier match the ledger.
- **Fixed constant:** the isotropic-noise check now uses measured rank divided by hidden dimension, replacing A's fixed 4/4096.
- **No overclaiming:** cost estimates are still marked as unmeasured, and the synthesis says no literature was searched.

## 3. Conflicts
All three conflicts become actions rather than being argued away:
- **Which archive check comes first:** run the byte recount and the output decomposition together in one archive job.
- **What a C-0036 sign flip means:** settle the wording by reading the ledger, then apply the registered test.
- **How big the synthetic pilot should be:** freeze a prompt list that includes classification, run a timing check, then extend the panel only if throughput allows.

## 4. Review flags
Neither review found fabrication, and no papers are cited. Everything the reviews flagged was addressed:
- **R2's fatal flaw** (A's C-0036 rule could record a falsifying result as support): the rule was replaced.
- **The 1-in-16 chance rate** for four matching signs: dropped.
- **Overlapping memory-audit decision rows in B:** separated.
- **The 50/50 split check for identical retrieval keys:** dropped.
- **B's retrieval-only probe:** now includes classification prompts.
- **B's misdescription of C-0042:** fixed.
- **Zero-returning projection bug:** the planted-noise check would catch it.

## 5. Machine-readable blocks
- **Ledger blocks:** there are no claim or graveyard updates, which is correct before any experiment has run, so no ID numbering is involved.
- **Prediction blocks:** each one has a metric, direction and threshold, and the thresholds express "both targets" and "all four budgets" correctly as integer counts.
- **Queue admission:** budgets are 0, 8 and 8 GPU-hours, all well under the 64 GPU-hour cap per experiment. Each preregistration has a known-answer check and depends on no other experiment.

## 6–7. Readability, brief and research overview
- **Synthesis body:** IDs and terms are explained at first use.
- **Brief:** it is in English, has no evidence tags or A/B labels, and explains its terms. One nit: "We now have a test" slightly overstates something that is only a design.
- **Research overview:** there is no `research-md` block, so item 7 does not apply.

## Non-blocking notes
These are worth tidying but don't justify rejecting:
- **Synthetic-probe sample size:** the two synthetic preregistrations could say explicitly whether the primary decision is scored on the 32-prompt pilot or on the extended panel.
- **Brief coverage:** the brief leaves out the auxiliary checks handed to T09 and the deferral of the retrieval probe.

```verdict
approved: true
issues: []
```