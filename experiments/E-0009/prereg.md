# Preregistration — Can a module cutoff predict errors at fixed precision?

**In plain words.** Redistribute the same precision settings among compatible parts of Qwen3-8B. Learn where a cutoff might matter on one set of configurations, then test whether it predicts wrong answers on independently generated configurations and episodes. The inference concerns the tested calibration task and budgets. [INFER]

- Type: discriminative
- Target claims: C-0040 (crossing a few module precision thresholds causes benchmark damage).
- Depends on: none
- Question: At each target budget, does a frozen threshold predict relative calibration damage better than both mean precision and smooth placement? [INFER]

## Machine-readable predictions

```predictions
- claim: C-0040
  metric: mse_gain_over_mean
  group: heldout_5_155_GiB
  direction: above
  threshold: 0
  why: "A positive gain means the frozen threshold predicts relative error better than constant mean precision at 5.155 GiB."
- claim: C-0040
  metric: mse_gain_over_raw
  group: heldout_5_155_GiB
  direction: above
  threshold: 0
  why: "A positive gain means the cutoff adds predictive information beyond raw widths in the same modules at 5.155 GiB."
- claim: C-0040
  metric: mse_gain_over_mean
  group: heldout_5_762_GiB
  direction: above
  threshold: 0
  why: "A positive gain means the frozen threshold predicts relative error better than constant mean precision at 5.762 GiB."
- claim: C-0040
  metric: mse_gain_over_raw
  group: heldout_5_762_GiB
  direction: above
  threshold: 0
  why: "A positive gain means the cutoff adds predictive information beyond raw widths in the same modules at 5.762 GiB."
```

## Hypotheses under test and predictions

| Explanation | Expected sealed outcome | Observation against it |
|---|---|---|
| A few modules have knees. | The largest shortfall below a frozen cutoff predicts relative error better than both controls. A particular error type may concentrate below the cutoff. | A precise absence of gain over raw widths counts against the fitted knee. |
| Placement matters smoothly. | Raw widths in the selected modules improve on the inventory baseline and predict at least as well as the hinge. | A reproducible threshold advantage over the same-module control counts against that linear account. |
| Only mean precision matters, or damage is too diffuse for a few modules to capture. | Neither sparse predictor reliably improves on the inventory baseline. The prior feed-forward result makes a diffuse effect plausible. | Reliable within-inventory prediction counts against a mean-only account. A null cannot distinguish diffuse effects from inadequate sensitivity. |

These are prospective predictions. [INFER]

## Design

- **CPU coverage gate.** Inventory admissible widths in the 10,520-configuration archive and the five documented independent arms at all ten budgets, without using divergence scores or verdicts. Report minima and frequency by layer, projection, and bit width. Keep group size and pruning fraction in separate fields. Reuse the memory accounting check and require reconstructed archived memory to agree within 0.5% of reported memory. The deployment ceiling remains strict. [INFER]
- **Intervention.** At each of 5.155 and 5.762 GiB, generate two independent feasible inventories without either baseline allocation. An inventory is the collection of settings available to redistribute. Draw 16 distinct intact permutations per inventory. Exchange widths only within shape-, role-, and storage-compatible classes, preserving weight, key-cache, and value-cache means separately, fixed group sizes, pruning, and deployed bytes. One module means one indexed layer projection or one layer's key- or value-cache setting. Require below-, at-, and above-cutoff coverage in both splits. Regenerate aliased design matrices before observing responses. [INFER]
- **Data and seeds.** Use Qwen3-8B at 16,384 tokens and the frozen semantic generator, which assigns episode-random labels to known categories and supplies the correct label for each query. Use four independent inventory seeds, one per budget and split. Use 32 fresh episode seeds per split, disjoint across splits and from verdict data. Every configuration in a split receives the same complete episodes. Freeze manifests, generator version, allocation matrices, and splits before inference. There are 64 planned compressed configurations plus the paired 16-bit floating-point reference (FP16). [INFER]
- **Scoring.** Decode greedily under the same stopping rule throughout. Score the complete answer using the generator's fixed label parser. A recognized wrong label and an invalid, truncated, or extra-token answer all count as wrong. Retain their separate event types, generated tokens, gold-label score, and gold-minus-strongest-competing-label margin. Use summed conditional token log probabilities for multi-token label scores. [INFER]
- **Known answers and sensitivity.** Run the entire discovery and holdout analysis on mean-only, planted raw-linear, and planted single-knee responses. Require recovery of the noiseless knee's module and cutoff and no threshold win on either control. Simulate shared episode difficulty and paired errors around the historical low- and high-budget accuracy rates. Report false positives and power as a function of planted error increase, including the smallest increase detectable with 80% power. Record any ceiling-limited budget before GPU work. A structural failure goes back to design. Smoke-test one complete episode with gradients disabled, check duplicate reference runs give identical tokens and zero paired damage, and time loading as well as inference. [INFER]

## Metrics

Primary damage is the configuration's wrong-answer rate minus FP16's rate on identical queries, in percentage points, with queries averaged within episode. Center responses and predictions separately within each inventory to evaluate relative damage. The mean-bit control therefore predicts zero. [INFER]

At each budget, fit on discovery configurations only. For up to three eligible modules, use the largest positive cutoff-minus-width shortfall, with a nonnegative fitted coefficient. Choose modules and interior cutoffs by leave-one-configuration-out discovery squared error, favoring fewer modules and then lexical module/cutoff order on ties. Fit a linear control on the same modules' raw widths. Freeze identities, cutoffs, coefficients, and scoring code before opening test responses or inspecting `s0le`, the configuration selected by the project's token-averaged divergence from FP16. [INFER]

For each control report its held-out mean squared error minus the hinge's, in squared percentage points. Produce simultaneous 95% intervals across the four gains by resampling configurations and whole shared episodes, retaining all queries and FP16 pairs together and recentering each replicate. Inference is conditional on the sampled inventories. Report accuracy, error types, margin changes, and cutoff crossings per budget. Margin movement at ceiling can demonstrate a change in confidence while leaving wrong-answer damage unresolved. [INFER]

## Decision rule

| Outcome | Interpretation and ledger action after audit | Next stage |
|---|---|---|
| All four simultaneous lower bounds exceed zero. | Record predictive evidence for the calibration knee at both budgets. Inspect both frozen `s0le` picks for crossings. Record crossing or satisfaction separately at each budget; satisfaction contradicts that pick's crossing prediction. Benchmark causation remains hypothesized. | S7 audit, then S8 interpretation. |
| Raw widths beat the mean baseline and the interval excludes a hinge advantage over raw widths. | Record smooth placement as sufficient for the tested comparison and identify the affected budget. A merely imprecise tie leaves the shape unresolved. | S7, then S2 formulation or S1 redesign according to precision. |
| The mean baseline is at least as accurate with an interval excluding a hinge gain. | Record failure of this frozen sparse model at that budget. Other backgrounds and joint threshold effects remain open. | S7, then S2. |
| Coverage, known-answer checks, sensitivity, or holdout precision is inadequate; or only margins change at ceiling. | Report the failed condition and any responsive secondary endpoint. Leave C-0040 hypothesized. | S1 for a design failure before execution; otherwise S7, then S1. |

## Budget

Estimated 8–24 L40S GPU-hours including FP16, based on zero timing runs. Maximum 64 GPU-hours. Allow up to 64 elapsed execution hours excluding scheduler wait. Use the smoke timing to project the entire locked workload; return to design before evaluation if it exceeds the cap. CPU checks consume zero GPU-hours. [SPEC]

## Pseudocode

```
inventory archive widths and verify memory
generate feasible independent inventories and compatible permutations
check cutoff coverage and simulate known and noisy responses
seal allocation manifests, episode seeds, parser and holdout
smoke-test the reference, memory and full-workload timing
score all complete discovery episodes
fit threshold and same-module raw-width models; freeze both
score all complete sealed episodes and compute paired damage
compare centered predictions with simultaneous intervals
inspect frozen divergence-selected picks for cutoff crossings
report both budgets, generated outputs, logits and limitations
```
