The historical Qwen3-8B comparison favors the knapsack, a sensitivity-based baseline allocator, over `s0le`, the configuration selected by the project’s prose-fidelity search, at 5.155 and 5.762 GiB. [OBS:CHARTER.md] The cheapest next step is to re-score the same answers under both benchmark panels and independently recount the bytes that determine eligibility. Two benchmark-free GPU probes can run in parallel to test whether answer-direction error or stability under shuffling predicts which configuration wins. These are experiment designs; no mechanism gained empirical support this iteration. [INFER]

## Convergent

- **Panel composition.** C-0036 asks whether restricting the historical eight-family benchmark to the six tasks with verified fresh items preserves the sign of the knapsack-minus-`s0le` score. Both proposals reuse the *historical* answers. The primary prediction is that the paired 95% interval for the **six-task contrast minus the eight-family contrast covers zero at both target budgets**. Sign agreement across all ten budgets is a separate descriptive result. Neither quantity measures performance on fresh items. [OBS:knowledge/claims.jsonl] [INFER]
- **Memory eligibility.** C-0037 asks whether a memory-accounting error could inflate the apparent knapsack advantage. Both proposals retain the knapsack as an intact comparator and call for a zero-GPU recount. A change in eligibility can invalidate an equal-budget comparison. Reversing which arm uses more bytes while both remain feasible does not quantify a score advantage. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]
- **Decision mechanisms.** C-0039 predicts that the knapsack puts less compression error in directions that separate the answer from competing tokens at the two targets. C-0042 predicts that the historical winner gives more consistent answers under order changes that preserve the correct answer. Both predictions can hold. Using common prompts makes it possible to ask which diagnostic favors the more accurate arm where their rankings disagree. [OBS:knowledge/claims.jsonl] [INFER]
- **Retrieval relevance.** Both proposals measure the weighted contribution of `json_kv`, the key–value retrieval task, before attributing a target-budget advantage to retrieval. A task contribution can bound the net score gap available to explain on that task. It cannot identify the record responsible for an individual wrong answer. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]

## Divergent

| Source | Contribution retained |
|---|---|
| A | Extract the count, fraction and weighted score contribution of exclusive wins on which the uncompressed 16-bit floating-point reference (FP16) was wrong. An exclusive win is an item answered correctly by only one compressed arm. Send all three quantities and coverage to T09, the thread that owns C-0041 (compression corrects FP16 errors). Its prediction requires all three to favor the knapsack in at least one family beyond TREC coarse at both targets. Missing FP16 outputs limit the conclusion to covered families. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] |
| A | Classify exclusive losses as suffix-copy errors, valid wrong labels, bare “unanswerable” responses, restarts or other errors. For C-0045 (greedy termination after a correct proper answer prefix), inspect recorded stop decisions and, where available, the end-of-sequence logit minus the next required gold-token logit. Compare the **net paired score contribution** with the exact-match deficit in the same units. The claim remains parked pending qualifying evidence. [OBS:candidates/A.md] [OBS:knowledge/claims.jsonl] |
| B | Recount integer bytes from manifests or stored representations, test a one-byte eligibility boundary, and resample question clusters jointly across both panels, both arms and all budgets. These checks isolate accounting errors and panel changes without generating new answers. [OBS:candidates/B.md] [INFER] |
| A and B, distinct contributions | A supplies classification and in-context learning prompts and positive projection controls. B supplies a smaller pilot, a common competitor set, per-prompt disagreement analysis and separate scoring of stable wrong answers. Together these address the historical classification gains and the possibility that both diagnostics select the same arm almost everywhere. [OBS:candidates/A.md] [OBS:candidates/B.md] |
| A | Retain a conditional design for C-0043 (two keys retrieve the same physical record) and C-0044 (an update retrieves an obsolete value). Exchange payloads, include payloads with shared prefixes, counterbalance record position, reverse update order and include unchanged keys. Record-following errors, position-following errors and obsolete-value errors then make distinguishable predictions. Validate the classifier with scripted fixed-record and fixed-position selectors. The proposed cost is 3–5 L40S GPU-hours, unmeasured. [OBS:candidates/A.md] [OBS:reviews/R2.md] [INFER] |

## Conflicts

| Disagreement | Cheapest resolving action |
|---|---|
| A ranks output decomposition first. B ranks the byte recount first because eligibility is a premise of the score comparison. | Run both CPU passes in the same archive job and report their outcomes independently. A estimates 1–2 CPU-hours for output decomposition. The recount adds no GPU time and its CPU runtime is unmeasured. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER] |
| A treats a target sign flip or disappearance as support for the panel explanation. B treats sign preservation as the registered question. | Reading the ledger settles the wording at zero GPU-hours. The empirical test is the joint interval and sign rule below. A near-zero contrast alone decides neither outcome. [OBS:knowledge/claims.jsonl] |
| A proposes about 200 classification or in-context prompts and four orders. B proposes 32 retrieval prompts and two orders. A retrieval-only null would be hard to interpret because the archived target gains include TREC question classification. | Freeze a classification-inclusive prompt manifest before inspecting probe outcomes. Use a one-prompt timing and memory check, then report disagreement yield on the initial 32 prompts. B estimates 2–4 GPU-hours for its shared pilot and A estimates 4–8 for its larger shared design. Neither estimate has been measured. [OBS:candidates/A.md] [OBS:candidates/B.md] [OBS:reviews/R1.md] [INFER] |

## Dropped

- Drop the reversed C-0036 decision rule, the four-budget restriction on its descriptive sign comparison and exact-equality checks against rounded published scores. The first could record a falsifier as support; the other two discard available budgets or demand unavailable precision. [OBS:reviews/R2.md]
- Drop the claimed 1-in-16 chance rate for four matching signs. The budgets share prompts and selection history, and no independent fair-sign null was established. Drop control-budget sign requirements for C-0039, whose registered ordering concerns the two targets. [OBS:reviews/R2.md] [OBS:knowledge/claims.jsonl]
- Drop the fixed projection check of `4/4096`. Use measured subspace rank divided by hidden dimension; five competitor differences can span five directions. Drop the proposed 50/50 greedy-output check for identical retrieval keys, since deterministic position preference can produce a different split. [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- Drop string-only evidence of greedy termination and fraction-only evidence of FP16 error correction. A generation cap can truncate a correct prefix, and unequal exclusive-win counts can change the fraction independently of the score contribution. [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- Defer the crossed retrieval run. G-0141 (the archived per-task comparison) locates prominent target gains in TREC fine and coarse, whereas the strongest reported `json_kv` contrast is at the 4.548 GiB control. The proposed record-tracking test also needs comparison with the prior outcomes required by G-0065 (closed synthetic retrieval scoring) and G-0083 (withdrawn retrieval-flip scoring). Neither revival condition has been verified here. [OBS:knowledge/graveyard.jsonl] [OBS:reviews/R2.md]

## Ranked shortlist

1. **Historical panel re-score with a parallel byte recount.** One archive job tests portability and eligibility, measures retrieval’s contribution and supplies two additional error diagnostics at zero GPU-hours. [INFER]
2. **Answer-direction error on matched prefixes.** This directly tests a geometric prediction at the two target budgets and has a nonzero planted-effect check that can expose a broken implementation. [INFER]
3. **Answer stability across answer-preserving shuffles.** This independently tests a reference-free prediction at four budgets. Shared prompt identifiers also allow a comparison with the geometry probe without making either experiment wait for the other. [INFER]

## Knowledge updates

No claim, status, reference or graveyard update is warranted before execution and audit. C-0011 (whether an independently generated feasible configuration can beat both baselines) remains open even if the diagnostics explain `s0le`’s historical loss. No literature was searched in this synthesis, so the novelty of the decision-subspace and shuffle-stability diagnostics remains unverified. [OBS:knowledge/claims.jsonl] [INFER]

```concept
flowchart LR
  A[Archived paired answers] --> W["Panel weights (changed)"]
  W --> D[Paired score difference]
  M[Stored configurations] --> B[Integer-byte eligibility]
  P[Synthetic prompts] --> K[Intact model arms]
  K --> E["Error projection (changed)"]
  E --> G[Answer-direction error]
  P --> S["Prompt order (changed)"]
  S --> K
  K --> T[Agreement and correctness]
  G --> X[Discordant prompt comparison]
  T --> X
```

~~~prereg
# Preregistration — Historical panel portability and memory eligibility

**In plain words.** Re-score identical archived answers under two weighting schemes and independently reconstruct the memory used by each comparator. The two measurements distinguish a change in benchmark composition from a change in which configurations qualify for comparison. [INFER]

- Type: diagnostic
- Target claims: C-0036 (historical panel portability), C-0037 (memory accounting changes the comparison).
- Depends on: none
- Question: Do the two target-budget comparisons survive reweighting and an independent eligibility check?

## Machine-readable predictions

```predictions
- claim: C-0036
  metric: target_budgets_with_paired_95pct_panel_difference_interval_covering_zero
  group: historical_six_minus_eight
  direction: above
  threshold: 1
  why: "The jointly resampled interval for the six-task minus eight-family contrast difference is predicted to include zero at both 5.155 and 5.762 GiB."
- claim: C-0037
  metric: configurations_exceeding_half_percent_with_eligibility_loss_or_order_reversal
  group: target_budget_archive
  direction: above
  threshold: 0
  why: "The accounting prediction requires at least one discrepancy above 0.5% of its budget that makes a configuration infeasible or reverses the arm memory ordering."
```

## Hypotheses under test and predictions

| Hypothesis | Predicted observation | Competing observation |
|---|---|---|
| Historical panel portability | The paired difference interval covers zero at both targets, and the signs can be inspected directly. | A target flips sign with a resolved difference between panels. |
| Memory miscounting | A qualifying discrepancy changes feasibility or ordering. | Every comparator agrees within tolerance and retains eligibility and ordering. |

## Design

- Manipulated variables: Change the panel weights on the same answers and independently reconstruct the bytes used by the same configurations.
- Controls and baseline: Reproduce the official eight-family scorer. Use all ten archived budgets, identical items and the intact knapsack and `s0le` arms. For the six-task macro, equally weight `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `banking77` and `clinic150`. No fresh verdict items are consumed. [OBS:process/directives.md]
- Pairing and seeds: Use one deterministic archive read, with no model seeds. Bootstrap unique question clusters within task, preserving repeats and using each draw jointly across arms, panels and budgets. Record three fixed resampling seeds as numerical stability checks, never as independent model runs. [INFER]
- Memory: For every archived comparator at both targets, count packed weight codes, scales, zero points, key/value cache codes and metadata at 16K context, and pruning masks. Include padding and count shared storage once under a common definition. Compare integer bytes with the original integer budget before rounding to GiB. [INFER]
- Known answers: The historical knapsack-minus-`s0le` contrasts must reproduce −1.31, +0.87, −0.74 and +1.06 macro-score points at 4.548, 5.155, 5.357 and 5.762 GiB respectively, at published precision. On the matching TREC coarse archive slice, check the reported knapsack and FP16 accuracies of 0.789 and 0.680. Identical weights must produce a zero panel difference in every paired replicate. Hand-count an odd number of packed 4-bit codes, a partial quantization group and a padded mask. The fixture must qualify at its byte count and fail one byte below it. [OBS:CHARTER.md] [OBS:candidates/A.md] [OBS:candidates/B.md]

## Metrics

Primary metrics are the two registered quantities above. Report each target’s two contrasts, their difference in macro-score points, its paired 95% interval, integer-byte discrepancies, eligibility, memory ordering and error direction. The **ten-budget count of matching contrast signs is descriptive only**. Report per-task contributions under both weightings, including the signed `json_kv` contribution and the remaining contrast after subtracting it. [INFER]

Inventory FP16 outputs before reporting exclusive-win counts, fractions and contributions to T09. Report missing coverage and zero denominators explicitly. For the stop diagnostic, validate against planted examples of both a greedy stop and a length cutoff after a correct partial answer. Require an actual stop record, report stop-position logits where available, and compare the upper bound of the net paired contribution with the observed exact-match deficit. Missing stop evidence leaves that diagnostic unresolved. [INFER]

## Decision rule

| Outcome | Interpretation and next stage after audit |
|---|---|
| Both targets preserve sign and both panel-difference intervals cover zero. | Record historical target sign preservation. Interval coverage alone does not establish equivalence. Retain fresh-item evaluation as a separate prospective test. |
| Either target flips sign and its panel-difference interval excludes zero. | Record the registered falsifier of target portability and revisit the historical interpretation in analysis. |
| A flip is uncertain, the sign is zero, or magnitude changes with sign preserved. | Report sign and magnitude separately. A non-target mismatch alone does not trigger the target falsifier. |
| A discrepancy exceeds 0.5% of budget and changes eligibility or reverses ordering. | Record the accounting finding and its direction. Withdraw an equal-budget win if the winning knapsack is infeasible. A reversal with both arms feasible establishes the accounting change only. An error favoring `s0le` leaves inflation of the knapsack advantage unresolved. |
| Every discrepancy is within 0.5% at both targets and eligibility and ordering are unchanged. | Record the C-0037 falsifier after audit. Partial criteria or missing manifests leave the effect unresolved. |
| An auxiliary analysis lacks coverage or fails its fixture. | Mark that analysis inconclusive. Keep C-0045 parked. Revisit a retrieval study only if the target decomposition gives it a score contribution to explain and the prior revival conditions are verified. |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 4 hours as a planning limit. The decomposition estimate is 1–2 CPU-hours; archive access and recount time are unmeasured. [INFER]

## Pseudocode

```
verify published scores, stop fixtures and one-byte boundary
score both panels on identical archived answers at ten budgets
resample question clusters jointly and report paired panel differences
count target intervals containing zero; report sign counts separately
recount target manifests and compare exact bytes, eligibility and direction
export covered item diagnostics and mark missing evidence
```
~~~

~~~prereg
# Preregistration — Answer-direction error at matched decision positions

**In plain words.** Compression can move a hidden state substantially while changing little about which answer token wins. Measure how much error lies along directions separating the gold token from plausible competitors, and compare that ordering with total error. [INFER]

- Type: discriminative
- Target claims: C-0039 (smaller answer-direction error despite larger total error).
- Depends on: none
- Question: Does the knapsack have lower answer-direction error and higher orthogonal error than `s0le` at both targets?

## Machine-readable predictions

```predictions
- claim: C-0039
  metric: target_budgets_with_lower_projected_and_higher_orthogonal_energy
  group: knapsack_vs_s0le
  direction: above
  threshold: 1
  why: "The predicted separation of error directions must occur at both target budgets."
```

## Hypotheses under test and predictions

| Hypothesis | Predicted observation | Competing observation |
|---|---|---|
| Error direction explains the target ordering. | The knapsack has lower projected energy despite higher orthogonal and total error at both targets. | The knapsack has higher projected energy at either target, or projected and total energy rank the arms alike. |
| Shuffle stability also tracks decisions. | Where the diagnostics disagree, stability can favor the more accurate arm. | Lower projected error can favor the more accurate arm even when it is less stable. Neither comparison requires exclusivity. |

## Design

- Manipulated variable: Compare total error with its projection under a common decision prefix. Keep prefixes, orders, competitor tokens and reference identical across compressed arms. The simple baseline is total squared error. [INFER]
- Model and data: Use intact Qwen3-8B configurations at the two targets and two controls, with one shared FP16 reference. Freeze a common benchmark-free manifest for both GPU probes, including synthetic classification with shuffled demonstrations and retrieval with shuffled unique-key records. Require unambiguous single-token answers. Start with 32 prompts and two counterbalanced orders. If timing permits, extend to approximately 200 prompts and four orders using the frozen manifest. The extension depends only on throughput. [INFER]
- Seeds: Freeze three generator seeds and distribute the prompt total across them. The independent sampling unit is the base prompt. [INFER]
- Measurement: At the matched answer position, select FP16’s five highest-scoring non-gold competitors. Form the span of their gold-minus-competitor output-weight vectors. Project the compressed-minus-FP16 post-normalization hidden state onto that span. Average energies over orders before comparing arms. [INFER]
- Known answers: FP16 against itself must give zero. Nonzero noise planted inside the span must retain its full energy under projection. Isotropic noise must yield a mean projected fraction consistent with measured rank divided by hidden dimension. [INFER]

## Metrics

Report projected, orthogonal and total squared energy by budget, family and arm. For the shared comparison, count base prompts where lower projected error and higher shuffle agreement favor opposite arms. Compare their fractions of correct orders, retain ties, and report a paired interval across base prompts. A prompt answered correctly on one of two orders receives correctness 0.5. [INFER]

## Decision rule

| Outcome | Interpretation and next stage after audit |
|---|---|
| Both targets show the predicted separation from total error. | Retain the hypothesis for independent prospective replication on a fresh verdict. Historical alignment alone cannot validate a search metric. |
| Projected error is worse at either target or ranks the arms like total error there. | Record the registered counterevidence for C-0039. Control-budget signs cannot trigger its falsifier. |
| Signs or discordant-prompt correctness are unresolved, or fixtures fail. | Report the estimates, ties and uncertainty. Leave comparative explanatory power open. |

## Budget

- Max GPU-hours: 8 on L40S hardware, including a one-prompt memory and timing test. The source estimates of 2–4 GPU-hours for a pilot and 4–8 for a larger shared run are unmeasured. Reuse identical forward outputs across probes where available. [INFER]
- Max wall-clock: 8 hours on one GPU. Report the completed panel if the cap binds. [INFER]

## Pseudocode

```
freeze prompts, orders, seeds and reference competitor sets
smoke-test projection, throughput and memory
measure projected, orthogonal and total energy on matched prefixes
compare target orderings and summarize uncertainty over base prompts
join discordant prompt results when stability outputs are available
```
~~~

~~~prereg
# Preregistration — Answer stability under answer-preserving shuffles

**In plain words.** Reorder demonstrations or documents while keeping the correct answer fixed. Test whether the more stable compressed configuration follows the archived score ordering, and measure how often it gives a stable but wrong answer. [INFER]

- Type: discriminative
- Target claims: C-0042 (shuffle agreement tracks the historical winner).
- Depends on: none
- Question: Does reference-free answer agreement favor the knapsack at the two targets and `s0le` at the two controls?

## Machine-readable predictions

```predictions
- claim: C-0042
  metric: budgets_with_shuffle_agreement_matching_archived_point_order
  group: knapsack_vs_s0le
  direction: above
  threshold: 3
  why: "The registered prediction requires higher knapsack agreement at both targets and higher s0le agreement at both controls."
```

## Hypotheses under test and predictions

| Hypothesis | Predicted observation | Competing observation |
|---|---|---|
| Shuffle stability tracks the historical ordering. | Agreement favors the knapsack at 5.155 and 5.762 GiB and `s0le` at 4.548 and 5.357 GiB. | At least two orders reverse, or agreement exceeds 0.98 for every arm. |
| Stability carries information about correctness. | More stable arms can be more accurate on prompts where stability and geometry disagree. | Stable wrong answers, ties or sparse disagreement can leave the comparison unresolved. |

## Design

- Manipulated variable: Change demonstration or document order while holding the gold answer, content, model configuration and greedy decoding fixed. Repeating the identical order is the simple baseline. [INFER]
- Model and data: Use the same frozen, classification-inclusive synthetic manifest, single-token answers and intact arm pairs as the geometry test. Start with 32 base prompts and two counterbalanced orders across three fixed generator seeds. Extend on timing grounds alone to approximately 200 prompts and four orders. The primary stability analysis requires no FP16 outputs. [INFER]
- Known answers: Repeating an identical prompt must return identical tokens under deterministic decoding. Verify answer invariance against the synthetic generator. A scripted constant wrong answer must receive full agreement and zero correctness. [INFER]

## Metrics

For each prompt, compute the fraction of order pairs with identical greedy answers and the fraction of orders answered correctly. Average within arm and budget. Report ties, stable wrong answers, all four signed contrasts and paired uncertainty over base prompts. Report the shared discordance analysis when geometry outputs exist. The control winners are defined by archived point estimate; the 4.548 GiB historical interval includes zero. [OBS:CHARTER.md] [INFER]

## Decision rule

| Outcome | Interpretation and next stage after audit |
|---|---|
| All four agreement signs match and the saturation falsifier is absent. | Retain C-0042 for independent prospective replication. |
| At least two signs oppose the historical ordering, or every arm exceeds 0.98 agreement. | Record the registered falsifier after audit. |
| One sign is wrong, signs tie, intervals are wide or discordant prompts are sparse. | Report partial agreement and correctness separately. Keep comparative explanatory power unresolved. |

## Budget

- Max GPU-hours: 8 on L40S hardware, with a one-prompt smoke test and reuse of identical cached outputs. This is a per-experiment ceiling; the candidates estimated 2–4 GPU-hours for the shared pilot and 4–8 for the larger shared design. [INFER]
- Max wall-clock: 8 hours on one GPU. [INFER]

## Pseudocode

```
verify each permutation retains the generator's gold answer
time one prompt and check identical-order repeatability
decode frozen orders and summarize agreement and correctness per base prompt
compare four budget signs and check saturation separately
report discordance counts and paired correctness if geometry outputs exist
```
~~~

~~~brief
**What changed.** We now have a test for whether the historical advantage survives a change in benchmark composition, alongside two independent tests of why the winning configuration might answer more accurately.

**Question.** The knapsack, a sensitivity-based baseline allocator, outscored the project’s search-selected configuration at memory limits of 5.155 and 5.762 GiB. Do those wins survive a byte recount and a change from eight benchmark families to six tasks?

**Plan.** Re-score the same archived answers under both panels. At each target, measure the change in score difference and its paired 95% interval. Separately, use synthetic prompts to test whether the historical winner has less compression error along answer-separating directions or gives more consistent answers when demonstrations are shuffled.

**Why we think so.** The historical scores motivate the tests. The proposed mechanisms and runtime estimates are reasoning only. We do not yet know which mechanism predicts correctness when the two disagree.

**What would prove it wrong.** A target sign flip with an interval excluding zero for the panel change falsifies sign preservation there. A winning configuration that exceeds its byte limit loses its equal-budget interpretation.

**Disagreements.** The models differ on whether to prioritize the byte recount or score decomposition, and on how large a synthetic pilot is worthwhile.

**Next.** Run both archive checks at zero GPU-hours. Time one synthetic prompt, then run a classification-inclusive pilot. The shared pilot estimate is 2–4 GPU-hours, rising to 4–8 for the larger design.
~~~