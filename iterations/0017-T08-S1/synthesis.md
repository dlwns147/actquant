C-0040 (the hypothesis that crossing precision thresholds in a few modules causes benchmark damage) remains hypothesized. The most informative next measurement is whether moving a fixed inventory of bits among modules makes a *frozen* threshold predict fresh decision errors better than a smooth effect of precision in the same modules. [INFER] A CPU coverage and sensitivity check comes first. No new model runs or benchmark results were produced in this iteration. [OBS:knowledge/claims.jsonl] [OBS:candidates/B.md]

## Convergent

Both candidates ask whether a module has a **knee** — a bit width below which further reducing precision increases damage more sharply. Both would learn the threshold on benchmark-free data, measure decisions against executable answers, retain generated tokens and logits, and keep the knapsack as an unchanged outcome comparator. Neither candidate supplies experimental evidence for a knee. [OBS:candidates/A.md] [OBS:candidates/B.md]

The closest prior result changes the prediction. On the historical TREC question-classification task, the effect of changing feed-forward weight placement was distributed across the gate, up, and down projections. No single projection was shown to carry half the effect. At 5.762 GiB, changing the full feed-forward placement shifted accuracy by about 8–9 percentage points relative to the recipient configuration; the transfer was smaller and background-dependent at 5.155 GiB. This was one archived comparison at each budget with paired query-cluster uncertainty. It weakens the expectation that one feed-forward projection will dominate, while leaving a dose-response knee within an individual layer untested. [OBS:context/PROJECT_recent.md] [INFER]

The same log records an unexecuted plan for eight memory-preserving permutations of the project's own feed-forward bits at 5.762 GiB. The proposed experiment adds independent inventories for discovery and testing, two memory budgets, a smooth-placement control, and fresh episodes. A layer-16 activation spike seen in both winning and losing configurations motivates requiring a threshold to predict an actual decision. [OBS:context/PROJECT_recent.md] [INFER]

## Divergent

| Source | Contribution retained | What it can establish |
|---|---|---|
| A | Inventory observed precision levels before choosing interventions. Separate weight bits, key-cache bits, value-cache bits, quantization group size, and pruning fraction by their actual units. | A lack of level coverage makes a particular cutoff unidentifiable. Even when all observed widths are at least four bits, a higher cutoff can still be tested if there are levels below, at, and above it. [INFER] |
| A | Sweep one group at a time around an independent grid configuration, with a feasible archive draw as fallback. Candidate probes are synthetic key/value retrieval, classification with randomly renamed labels, and question answering over synthetic facts. | The slope and the generated output can localize a change to a particular background and distinguish a wrong class, a copied suffix, an early stop, or a restart. A dominant error type below a knee is a secondary prediction. The sweep also changes total precision. [OBS:candidates/A.md] [INFER] |
| B | Permute settings among compatible modules at fixed deployed memory. Seal an independently drawn inventory and fresh episodes before fitting. Compare a threshold with both constant mean precision and raw bits in the **same** selected modules. | The first control tests whether placement predicts relative damage. The second tests whether a breakpoint adds information beyond smooth placement. Two bit levels alone allow a line to reproduce a hinge exactly. [INFER] |
| A | After freezing cutoffs, compare violations with per-task historical scores, holding out one budget at a time. | This is a conditional rejection check only. A budget with no variation in violation counts contributes no test, and the historical panel has already judged about 30 metrics. [OBS:CHARTER.md] [INFER] |

The verified paper *HAQ: Hardware-Aware Automated Quantization with Mixed Precision* reports that layerwise precision policies vary with hardware and resource constraints. Its experiments provide background for varying bit placement. Whether a few cutoffs predict long-context language-model decisions remains open. [FACT:arXiv:1811.08886] [Paper](https://arxiv.org/abs/1811.08886)

## Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A prioritizes the shape of a local dose-response curve. B prioritizes transfer across equal-inventory configurations. A local knee could arise when total precision falls, and a flat local curve could depend on the chosen background. [INFER] | First test the frozen cutoff on the equal-inventory holdout, estimated at 8–24 L40S GPU-hours including the reference. A local sweep remains useful if the transferred effect needs localization. A estimates a further 15–20 GPU-hours after coverage screening, or 30–40 GPU-hours before screening; neither estimate has been timed. [OBS:candidates/A.md] [OBS:candidates/B.md] |
| A would use calibrated knees and crossings by the project's divergence-selected configurations to support the benchmark mechanism. B limits a positive finding to calibration. [OBS:candidates/A.md] [OBS:candidates/B.md] | Inspect the frozen project picks for crossings after model lock, at zero GPU-hours. This resolves the crossing prediction. Connecting a cutoff to benchmark damage requires a separately locked, fresh verdict comparison; its cost has not been measured. [INFER] |
| Wrong answers directly measure damage, but the archived semantic generator was near ceiling at the higher budget. Across two episode seeds, the original search pick reached 98.8% accuracy at 5.762 GiB versus 59.0% at 5.155 GiB. [OBS:context/PROJECT_recent.md] | Simulate paired errors at both observed operating points on CPU. Retain decision margin at both budgets so a logit change can be distinguished from a demonstrated increase in wrong answers. This adds zero GPU-hours to the proposed runs. [INFER] |

## Dropped

- **A sum of module prices and a lookup of knapsack settings.** The charter excludes additive loss decomposition and use of the knapsack allocation. G-0023 (the retired additive single-module price model) improved pair agreement on Qwen3 and reduced it on Llama. Its revival condition requires verification against that result. A proposed change in curve shape does not supply that verification. The experiment below uses the largest shortfall and requires no knapsack lookup. [OBS:CHARTER.md] [OBS:knowledge/graveyard.jsonl]
- **Eight presumed independent arms and 24 unspecified merged groups.** Five arms have documented knapsack-independent provenance: `s0le`, `rjsd`, `sgap`, `genome`, and `cpf`. The additional three require provenance checks. The proposed 24 groups cannot be reconstructed from the listed settings and depth ranges, so the primary design uses explicit layer and projection identities. [OBS:CHARTER.md] [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- **An assumed uniform two-bit cliff and a best-slope-ratio threshold of three.** The former has no known answer in the supplied record. The latter is unstable precisely when the slope above the breakpoint approaches zero, and searching many groups and breakpoints increases false discoveries. Planted responses and sealed predictive comparisons replace both. [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- **A fitted regression on three inventory means.** With one discovery inventory per budget, there are only two distinct predictor rows for an intercept and three coefficients. Within-inventory centering gives an identifiable constant baseline. [INFER]
- **Global acceptance or retirement from a local sweep or historical correlation.** One reference can miss a background-dependent threshold. Identical violation counts or too few eligible historical pairs can make a correlation uninformative. Neither outcome settles benchmark causation. [INFER]

## Ranked shortlist

1. **Fixed-inventory threshold test, including its CPU gate.** It can distinguish mean precision, smooth placement, and a repeatable knee using the same inference runs. Coverage, aliasing, and sensitivity can be checked before GPU expenditure. This is the single experiment ready for preregistration. [INFER]
2. **Local dose-response and output-event measurement.** This can explain where an effect appears and which decisions change. Its greater cost and changing total precision make it a follow-up once an identifiable group and admissible levels are known. [INFER]
3. **Historical per-task check.** This costs zero GPU-hours but depends on frozen cutoffs, verified arm provenance, and informative within-budget contrasts. It cannot qualify a selector for adoption. [INFER]

## Knowledge updates

C-0040 retains its existing status and empty evidence list. The prior feed-forward result constrains expectations, but the proposed calibration test has produced no observations. No claim or graveyard mutation is warranted. [OBS:knowledge/claims.jsonl] [INFER]

```refs-jsonl
{"id":"arXiv:1811.08886","title":"HAQ: Hardware-Aware Automated Quantization with Mixed Precision"}
```

```matrix-csv
arXiv:1811.08886,"HAQ: Hardware-Aware Automated Quantization with Mixed Precision","Hardware-aware mixed-precision neural-network inference","The hardware simulator supplies deployment feedback.","Layerwise precision policies adapt to resource constraints.","Hardware simulation and model accuracy experiments","Transfer to long-context language-model decision thresholds was not tested.","Motivates varying bit placement but supplies no evidence for the proposed hinge."
```

```concept
flowchart LR
  I[Fixed bit inventory] --> P["Module receiving each width (changed)"]
  P --> M[Qwen3-8B]
  E[Shared fresh episodes] --> M
  M --> O[Answers and label logits]
  O --> D[Damage relative to FP16]
  D --> T[Sealed prediction comparison]
  H[Frozen threshold and controls] --> T
```

~~~prereg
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
~~~

~~~brief
**What changed.** We narrowed C-0040 (the hypothesis that a few module precision thresholds cause benchmark damage) to a calibration prediction we can test while holding memory and average precision fixed.

**Question.** Does lowering precision in a particular module produce a sharp increase in wrong answers, and does the same cutoff predict damage on fresh configurations?

**Result.** The proposed test redistributes a fixed collection of bit widths among compatible modules. It learns cutoffs on one inventory and tests them on another at 5.155 and 5.762 GiB. The cutoff must predict wrong answers better than both average precision and a straight-line effect of bit width in the same modules.

**Why we think so.** The design rests on reasoning. An earlier logged question-classification experiment found that the feed-forward placement effect was spread across three projections. An earlier calibration probe also reached 98.8% accuracy at the higher budget, so sparse wrong answers may limit what we can learn.

**What would prove it wrong.** A precise failure to outperform the straight-line control would count against the fitted cutoff at that budget. A change in logits alone would leave the error mechanism unresolved.

**Disagreements.** One model favored changing one group at a time to locate a knee. The other favored redistributing bits to test whether the knee survives at fixed memory.

**Next.** We do not know yet whether the available widths and error rates can distinguish these accounts. Check coverage and simulate paired errors on CPU first. If the design passes, the estimate is 8–24 L40S GPU-hours, subject to a timing run.
~~~