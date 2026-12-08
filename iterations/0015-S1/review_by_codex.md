I prefer B because its first two diagnostics can establish whether the knapsack baseline and the search-selected configuration, `s0le`, satisfy the same memory limit and whether their score ordering survives a change in benchmark composition. A reverses the registered panel prediction, which could turn evidence against the claim into a ledger entry supporting it. I am confident about that error and the value of the archive checks. The information yield of either synthetic probe remains uncertain until a pilot shows how often the diagnostics disagree. [OBS:knowledge/claims.jsonl] [INFER]

## Candidate A

**Fatal flaw.** A labels a sign flip or disappearance of the target advantage as “C-0036 true.” C-0036 asks whether the six-task subset **preserves** the sign of the archived eight-family contrast across ten budgets. A target sign flip accompanied by a paired interval excluding zero for the change in contrast is its registered falsifier. A also examines only four budgets and treats a contrast near zero as a decision without specifying uncertainty. Its proposed “supported or rejected” update is therefore unsafe even if every score is computed correctly. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md]

**Evidence problems.** The stated chance probability of 1/16 for four correct signs assumes independent, equally likely signs. The same prompts and configuration-selection procedures recur across budgets, and A supplies no null model establishing those assumptions. The archived contrasts are also printed to two decimal places, so a reproduction check should compare at the published precision. Neither problem suggests a fabricated citation. [OBS:CHARTER.md] [OBS:candidates/A.md] [INFER]

**Fixable weaknesses.**

- C-0039 (smaller compression error along answer-discriminating directions despite larger total error) predicts an ordering at the two winning budgets. A extends it to both controls and borrows the two-wrong-sign rule from C-0042 (answer stability across shuffles). That could reject C-0039 solely because of control outcomes it never predicted. Apply each claim’s own decision rule. [OBS:knowledge/claims.jsonl]
- For C-0041 (compression corrects errors made by the 16-bit reference), A commendably requests counts, fractions and score contributions, but declares support from the fraction alone. The ledger predicts all three, and missing reference outputs would prevent rejection across all non-TREC families. The dedicated reference-error thread can own that decision while sharing the archive extraction. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] [OBS:PROMPT.md]
- For C-0043 (distinct keys retrieve the same record), identical keys do not imply a 50/50 split in greedy model outputs. A model can consistently select the first occurrence. Validate the record-tracking analysis with scripted responses from a fixed-position selector and a fixed-record selector across position and payload swaps. The proposed wrong-payload measurement is distinct from earlier retrieval scores, but A supplies no verification against the earlier outcomes required for revival. [OBS:candidates/A.md] [OBS:knowledge/graveyard.jsonl] [INFER]

**Unique value.** Preserve A’s conditional retrieval design. Measuring the `json_kv` retrieval task’s weighted contribution at each target tells the team how much of the historical gap a retrieval mechanism could explain before it spends GPU time tracing wrong payloads. Also preserve the proposed check for an actual end-of-sequence decision after a correct partial answer. Run it only where the archive records the stop decision, and compare its *net paired score contribution* with the deficit in the same units. [OBS:candidates/A.md] [INFER]

**Clarity.** “Material share” and “near 0” determine whether hypotheses advance, yet neither has a threshold. A also describes C-0011 (whether an independently generated feasible configuration beats both baselines) as a question about why `s0le` loses. Explaining the loss of one selected configuration leaves the existence question open. [OBS:candidates/A.md] [OBS:knowledge/claims.jsonl]

## Candidate B

**Fatal flaws.** I found none in the two archive diagnostics. Each has an independently checkable quantity, a known-answer test and an unresolved outcome when the evidence cannot decide the claim. [OBS:candidates/B.md] [INFER]

**Evidence problems.** B’s first memory-audit decision row allows *any* qualifying discrepancy to support the accounting prediction, while its third row treats a discrepancy favoring `s0le` as unresolved. Those rows overlap. Record separately whether the byte count was wrong, whether eligibility changed, and whether the direction could inflate the knapsack’s apparent advantage. An ordering reversal between two still-feasible configurations cannot quantify a benchmark score gain. I found no suspect citation. [OBS:candidates/B.md] [OBS:knowledge/claims.jsonl] [INFER]

**Fixable weaknesses.** B’s pilot uses 32 synthetic retrieval prompts from one generator seed. The archive identifies classification as a major source of the target gains, so sparse disagreement on retrieval prompts would say little about those gains. Use the task decomposition to choose the prompt family before reading probe outcomes. Also define how correctness is compared when an unstable arm answers correctly in one of two orders. Add A’s nonzero, in-subspace perturbation check because an implementation that always returns zero would pass B’s reference-versus-itself projection test. [OBS:CHARTER.md] [OBS:candidates/B.md] [OBS:candidates/A.md] [INFER]

**Unique value.** Retain the integer-byte eligibility test, including the one-byte boundary fixture, and the joint resampling of question clusters across both panels and arms. The latter estimates uncertainty in the *change* caused by reweighting the same archived answers. For the GPU pilot, retain the count of prompts on which the two diagnostics prefer opposite arms. If that count is small, aggregate agreement with historical winners cannot distinguish the explanations. [OBS:candidates/B.md] [INFER]

**Clarity.** Replace “order-preserving changes in meaning” with “changes in document order that preserve the correct answer.” Also identify the two control winners as winners by archived point estimate wherever their signs enter a decision rule. At 4.548 GiB the reported interval for the knapsack-minus-`s0le` contrast includes zero. [OBS:candidates/B.md] [OBS:CHARTER.md]

## Head-to-head judgment

Choose B’s byte recount and ten-budget paired re-score for the next preregistration. They test the comparison’s eligibility and panel dependence at zero estimated GPU-hours. Carry forward A’s retrieval gate and projection sanity check, then use B’s discordant-prompt count to decide whether a larger mechanism experiment is informative. [INFER]

```verdict
preferred: B
fatal:
  A: ["The panel decision rule reverses the registered sign-preservation prediction and can record a falsifying outcome as support."]
  B: []
fabrication_suspected:
  A: []
  B: []
```