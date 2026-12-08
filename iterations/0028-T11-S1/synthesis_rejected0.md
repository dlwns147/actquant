# Synthesis: Stage S1 (diagnose), thread T11, iteration 28

## Summary

This thread owns C-0042. C-0042 is the hypothesis that the benchmark ranking of compressed Qwen3-8B 16K configurations follows each configuration's own answer agreement under shuffles that leave the correct answer unchanged, with no FP16 reference. The two candidates disagree on what to do next.

- **Candidate A** treats E-0012 as the experiment already testing C-0042. E-0012 is listed as running and targets only C-0042. A adds a zero-GPU decomposition of E-0012's saved answers. The question it answers is whether a configuration's higher agreement comes from repeating the correct answer or from repeating the same wrong answer.
- **Candidate B** proposes three new GPU experiments without mentioning E-0012. Its top proposal is a new four-budget synthetic shuffle probe. Both reviews judged it a likely duplicate of E-0012 and dropped it as fatal.

Several pieces of B survived review and are kept here. They are the fidelity-confound rival hypothesis, the position-versus-identity rival, the damaged-arm control, a mechanism check on labelled historical items (with its control repaired), and a pool-level rank-correlation test that follows T07's uniform sample.

Confidence: nothing here is measured yet. Every prediction below is reasoning only. The E-0012 preregistration and output schema were not in the bundle, so how much the zero-GPU analysis adds is unknown. Reading them takes minutes and costs no GPU time.

---

## 1. Convergent (both candidates support; agreement is not evidence)

1. **C-0042 is motivated by an answer-identity observation, not by confidence.** On the archived 5.762 GiB in-context-learning (ICL) comparison, the gold first-token top-1 rate was 1.000 for both the knapsack comparator and `s0le` (the project's own earlier J-search pick). Even so, 38 items were correct only for the knapsack and 5 only for `s0le` [OBS:CHARTER.md]. Both candidates take this to mean that which label gets emitted is the decision that matters, and that sensitivity to ordering is a plausible source of the difference [INFER].
2. **C-0042's own falsifier must be kept as the decision rule.** It is falsified if agreement orders the knapsack and `s0le` against the archived verdict sign at two or more of the four budgets (4.548, 5.155, 5.357 and 5.762 GiB), or if every arm's agreement exceeds 0.98 [OBS:knowledge/claims.jsonl].
3. **Saturation is a live rival outcome.** Both candidates list as an outcome to discriminate that shuffles barely move either configuration, giving agreement above 0.98 everywhere. A calls this "shuffles rarely perturb the decision"; B calls it H-ceil [INFER].
4. **Agreement and correctness must be reported separately.** Both candidates want per-item correctness and generated tokens next to agreement, as C-0042's prediction already requires [OBS:knowledge/claims.jsonl].
5. **Resample whole items, with the pairing kept.** Bootstrap over original items, keeping all of an item's permutations and both arms together [INFER].

## 2. Divergent (one candidate only, survived review)

### From A
- **A1. Decompose the agreement statistic by what is repeated.** For each item, classify every pair of distinct shuffles as *same-correct*, *same-wrong*, *different answers*, or *invalid output present*. Average within each item before averaging across items, so items with many permutations do not dominate. Report knapsack minus `s0le` per synthetic task and per budget [INFER]. Both reviewers kept this as the main new contribution.
- **A2. Known-answer fixture.** Take gold answer `A`. The outputs `A,A,B` and `B,B,A` both have exactly 1/3 pairwise agreement. The first is one same-correct pair; the second is one same-wrong pair. The pipeline must separate the two while reproducing the same total, and must give the same result when row order is reversed [INFER].
- **A3. Logit check at the first divergent token.** Where saved logits cover both the gold answer and a repeated wrong answer after a shared prefix, report the gold-minus-wrong logit gap at the first token where they diverge. A consistently negative gap means the configuration persistently prefers the wrong answer. If the tokens encode the correct identity but the parser marks an error, that comparison needs a scoring audit [INFER].
- **A4. The 4.548 GiB cell is weak.** The archived knapsack-minus-`s0le` verdict there is −1.31 macro points, with a paired 95% interval of [−2.62, +0.04] that crosses zero [OBS:CHARTER.md]. Matching that sign is weaker evidence than matching the other three, and should be reported as such [INFER].
- **A5. A literature anchor (verified in this session by one review).** Lu et al. show that reordering the same few-shot demonstrations changes classification accuracy [FACT:arXiv:2104.08786]. This establishes order sensitivity in general. It says nothing about compression, so C-0042's link to compression is still the project's own gap [INFER].

### From B
- **B1. H-fid (fidelity confound).** Shuffle agreement may be one more FP16-fidelity reading. If so, it ranks `s0le` at or above the knapsack wherever `s0le` matches FP16 more often. That is the pattern every prose fidelity reading has shown at 5.155 and 5.762 GiB [OBS:CHARTER.md] [INFER]. One review called this the most important rival given the project's history. A does not include it, and it is kept.
- **B2. H-pos (position, not identity).** Instability may come only from where the gold document sits, as a KV-cache retrieval effect. Under this rival, shuffling documents separates the arms and shuffling demonstrations does not. B suggests reading gold-document position in quintiles. This links to C-0043 (distinct keys collide under compression) [INFER].
- **B3. Damaged-arm control.** A deliberately damaged arm (uniform 2-bit KV cache) is used as a known-answer check. One review **repaired the criterion**: a damaged arm can repeat the same wrong answer on every shuffle, so requiring its agreement to fall below FP16 would reject a valid measurement. The usable known answer is that its **accuracy** is clearly below FP16, while its agreement composition is reported, not required [INFER].
- **B4. Mechanism check on historical discordant items.** Items correct for only one arm at 5.155 and 5.762 GiB are rerun under answer-preserving shuffles, as labelled diagnosis only, which the charter allows. This asks whether `s0le`'s losses are unstable answers or stable wrong ones [INFER]. One review **repaired the control**. B compared `s0le` on knapsack-only wins with items both arms answer correctly, but wrong answers are less stable than right ones for any model, so that comparison would confirm C-0042 even if C-0042 were false. The repaired design compares the two arms within the same correctness stratum, and adds items both arms answer wrongly and the knapsack's own 5 losses at 5.762 GiB.
- **B5. Pool-level generalization.** Compute the rank correlation between shuffle agreement and fresh six-task verdict across T07's uniformly sampled memory-feasible configurations (knapsack-independent), with J as comparator. J is the project's token-averaged JSD-to-FP16 score on 16 gov_report documents; here it is only a comparator, not a proposed metric. B and one review both note that only this test could promote C-0042 to a candidate search metric. It depends on T07's E-0013.
- **B6. Nearest previous attempts (both reviews checked them against `context/LEDGER.md`).**
  - R14 "NL": a self-noise nonlinearity index that perturbed weights. It was closed before running.
  - "PERM": a spectral permutation control, descriptive only, with mean concordance 0.47.
  - "FD": first divergence from teacher text. It was FP16-referenced and did not replicate.

  C-0042 differs from all three because it perturbs input order, holds the answer fixed and uses no FP16 reference [OBS:context/LEDGER.md] [INFER].

### Reviewer repairs that apply to the merged plan
- **Same-correct is set by accuracy (R1).** With one accepted answer per item, *k* correct outputs among *m* shuffles give exactly k(k−1)/[m(m−1)] same-correct pairs. A higher same-correct rate therefore follows mechanically from higher accuracy. The informative quantity is **wrong-answer concentration**: the share of agreeing pairs among pairs where both outputs are wrong, which accuracy does not determine. The decomposition can account for the agreement difference but cannot show that stability caused the wins [INFER].
- **Report FP16 match next to the split (R2).** Each arm's FP16 match rate goes beside the agreement components, so that H-fid can be read [INFER].
- **Check E-0012 before claiming new information (R2).** E-0012's preregistration may already cross-tabulate agreement with correctness. Read its prereg and output schema first [INFER].
- **No difficulty tuning that hides saturation (R2).** If any generator difficulty is adjusted, it must use FP16 only, under a rule fixed beforehand. A saturation result is reported, not tuned away [INFER].
- **Define B's "partial correlation" (R1, R2).** As written it is unspecified. It is replaced below by an explicit item-level model: outcome = agreement, predictor = arm, adjustment = per-item FP16 match.

## 3. Conflicts (not resolved by argument)

| # | Conflict | Cheapest resolving action | Cost |
|---|---|---|---|
| 1 | **Is a new four-budget shuffle probe needed?** B says yes (its Proposal 1). A says E-0012 already runs that test. | Read E-0012's preregistration and output schema. Check arms, budgets, generators (demonstration vs document shuffles), number of shuffles, and whether item id, permutation, generated answer, gold answer and document order were saved. | 0 GPU-h, about 15 minutes |
| 2 | **What the 5.762 GiB "1.000" means.** B reads it as the first-token *probability* (confidence). A, and the ledger, read it as a top-1 *rate*. A token can rank first with probability well below 1, so B's "not confidence" inference does not follow from the archive. | Read the stored 5.762 GiB ICL logit pass under `search/save/logit/` and report the gold first-token probability distribution per arm. | 0 GPU-h, CPU minutes |
| 3 | **Cost of B's new probe.** B estimated about 20 GPU-h. One review recounted 2 generators × 120 items × 8 shuffles × 9 arms = 17,280 prompt evaluations, which is about 33.6 GPU-h at B's assumed 7 s each (36.6 GPU-h with controls). The 7 s per pass is itself unmeasured. | Only matters if Conflict 1 shows E-0012 leaves the test undone. Then smoke-time one 16K pass on L40S. | under 0.1 GPU-h |
| 4 | **Is stability a rival to C-0041 or compatible with it?** B's historical-item table treats "compression corrects FP16 errors" (C-0041) and "shuffle instability" as competing. One review notes they can both hold: a configuration can correct an FP16 error on the original order and still flip under shuffles. | Report both properties on the same items in the historical-item experiment (Prereg 2 below). | included in Prereg 2 |

## 4. Dropped

| Item | Source | Reason |
|---|---|---|
| New four-budget synthetic shuffle-agreement probe (knapsack vs `s0le`, two generators, 8 shuffles, about 20 GPU-h as stated) | B, Proposal 1 | **Fatal in both reviews.** It repeats running experiment E-0012, which targets C-0042 with its four-budget prediction, and B never named E-0012 as the nearest previous attempt (required by the 12-02 directive). Its rival readings (H-fid, H-pos) and damaged control are kept and folded into Prereg 1. It can be revived only if Conflict 1 shows E-0012 lacks the four-budget test or the item-level outputs. |
| "FP16 agreement ≥ 0.99 means the generator must be made harder before any arm is read" | B | It would make C-0042's saturation falsifier unreachable. Saturation is reported as an outcome. |
| "Damaged arm must have lower agreement than FP16" | B | It rejects a valid measurement: a damaged arm can repeat a wrong answer consistently. It is replaced by an accuracy-based known answer. |
| Proposal 2's control (knapsack-only wins vs both-correct items) | B | It is confounded by correctness: wrong answers are less stable for any model. It is replaced by within-stratum comparisons. |
| "Determinism: same order twice gives agreement 1.000" as a key sanity check | B | Near-tautological under greedy decoding. It is kept only as a pipeline smoke test, not as a known-answer check. |

## 5. Ranked shortlist (experiments for this thread)

1. **Prereg 1: zero-GPU decomposition of E-0012 outputs.** It costs nothing, duplicates nothing, adds the fidelity and position readings that the bare ranking test lacks, and separates repeated-correct from repeated-wrong stability. It depends on E-0012 finishing with item-level rows.
2. **Prereg 3: pool-level rank correlation on T07's uniform sample.** This is the only test that could promote C-0042 from an explanation of one pair to a candidate search metric, which is the charter goal. It costs about 28 GPU-h (B's estimate, unmeasured) and depends on E-0013.
3. **Prereg 2: shuffle reruns of the historical discordant items, with stratified controls.** It is a mechanism link (do `s0le`'s losses come from unstable answers or stable wrong ones?), but it cannot support a metric by itself. It costs about 14 GPU-h (B's estimate, unmeasured) and is independent of both other experiments.

---

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0042","status":"hypothesized","notes":"Iter-28 synthesis (thread T11): the ranking test is E-0012 (running). Queued follow-ups: a zero-GPU decomposition of E-0012 answers into same-correct, same-wrong, different and invalid shuffle pairs with FP16 match and gold-position readings; a historical discordant-item shuffle rerun with correctness-stratified controls; and a rank correlation of shuffle agreement with the fresh six-task verdict across T07's uniform configuration sample. Status changes only on audited results."}
{"op":"add","id":"C-0049","kind":"hypothesis","title":"Shuffle agreement is an FP16-fidelity proxy","statement":"On Qwen3-8B 16K at 4.548, 5.155, 5.357 and 5.762 GiB, the knapsack-minus-s0le difference in shuffle agreement is explained by the difference in how often each arm's answers match FP16 answers, so shuffle agreement ranks s0le at or above the knapsack at 5.155 and 5.762 GiB as every prose FP16-fidelity reading has.","status":"hypothesized","evidence":[],"parents":["C-0042"],"predictions":["In an item-level regression of shuffle agreement on arm with per-item FP16 match rate as covariate, the arm coefficient's 95% interval contains 0 at each of 5.155 and 5.762 GiB, and the unadjusted knapsack-minus-s0le agreement difference has the same sign as the knapsack-minus-s0le FP16-match difference at both budgets."],"falsified_by":"At 5.155 or 5.762 GiB the FP16-match-adjusted arm coefficient for shuffle agreement has a 95% interval excluding 0 with the sign of the archived verdict (knapsack better).","source":"B"}
{"op":"add","id":"C-0050","kind":"hypothesis","title":"Stability gain comes from repeated wrong answers","statement":"Where a compressed Qwen3-8B 16K configuration has higher shuffle agreement than its comparator, the excess comes from repeating the same wrong answer identity across answer-preserving shuffles rather than from repeating the correct answer.","status":"hypothesized","evidence":[],"parents":["C-0042"],"predictions":["For the arm with higher shuffle agreement at a budget, the item-averaged wrong-answer concentration (agreeing pairs among pairs where both outputs are wrong) is higher than its comparator's with a paired 95% interval excluding 0, while its per-item accuracy is not higher."],"falsified_by":"At every budget where the arms' shuffle agreement differs with a 95% interval excluding 0, the higher-agreement arm has higher per-item accuracy with a 95% interval excluding 0 and no higher wrong-answer concentration.","source":"A"}
{"op":"add","id":"C-0051","kind":"hypothesis","title":"Shuffle instability is gold-position driven","statement":"Differences in shuffle agreement between compressed Qwen3-8B 16K configurations arise only from the position of the answer-bearing document in long contexts, so document-order shuffles separate the knapsack from s0le while demonstration-order shuffles do not.","status":"hypothesized","evidence":[],"parents":["C-0042","C-0043"],"predictions":["The knapsack-minus-s0le agreement difference has a 95% interval excluding 0 on the document-shuffle generator and containing 0 on the demonstration-shuffle generator, with the document-shuffle difference concentrated in specific gold-position quintiles."],"falsified_by":"The demonstration-shuffle generator shows a knapsack-minus-s0le agreement difference with a 95% interval excluding 0 at 5.155 or 5.762 GiB, or the document-shuffle difference does not vary across gold-position quintiles.","source":"B"}
```

```refs-jsonl
{"id":"arXiv:2104.08786","title":"Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity"}
```

```matrix-csv
arXiv:2104.08786,"Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity","Few-shot in-context classification with GPT-family models","Fixed demonstration set; only order varies; uncompressed models","Demonstration order changes predictions and accuracy substantially","Empirical across tasks and model sizes","Says nothing about quantized or pruned models or about ranking configurations","Establishes that answer-preserving shuffles perturb ICL decisions, which is the premise of C-0042; the compression link remains the project's gap"
```

## Concept

```concept
flowchart LR
  G["synthetic prompt (fresh seed)"] --> S["answer-preserving shuffle ×m (changed)"]
  S --> FP[FP16]
  S --> KN["knapsack (comparator, unchanged)"]
  S --> SL["s0le"]
  S --> U["uniform pool configs (T07)"]
  FP --> R[greedy answers + logits]
  KN --> R
  SL --> R
  U --> R
  R --> D["pair split: same-correct / same-wrong / different / invalid"]
  D --> V["vs verdict sign / rank, adjusted for FP16 match"]
```

## Preregistrations

~~~prereg
# Preregistration — E-pending: Decompose E-0012 shuffle agreement into repeated-correct vs repeated-wrong, with fidelity and position readings

> Created by the synthesis of S1 or S6 and locked with `prereg.lock` (sha256) once the synthesis check passes.

**In plain words:** E-0012 already measures whether the compressed configuration that wins on benchmarks also gives more consistent answers when its prompt is shuffled. This analysis reads E-0012's saved answers to find out *what* the winner repeats: the correct answer, or the same wrong answer. It also checks whether the agreement gap is just agreement with the 16-bit model in disguise, and whether it depends on where the answer-bearing document sits. No new GPU time is used.

- Type: diagnostic
- Target claims: C-0042, C-0049, C-0050, C-0051
- Depends on: E-0012
- Question (one sentence): Is any knapsack-minus-s0le difference in E-0012 shuffle agreement made of repeated correct answers, repeated wrong answers, FP16-match differences, or gold-position effects?

## Machine-readable predictions
```predictions
- claim: C-0050
  metric: wrong_concentration_diff_5p762
  group: knapsack_minus_s0le
  direction: above
  threshold: 0.0
  why: "If the knapsack's wrong-answer concentration at 5.762 GiB exceeds s0le's (lower bound above 0), its extra agreement is repeated error rather than preserved correctness."
- claim: C-0049
  metric: fp16_adjusted_arm_coef_5p762
  group: knapsack_minus_s0le
  direction: above
  threshold: 0.0
  why: "A lower bound above 0 after adjusting for FP16 match means agreement carries information beyond FP16 fidelity at 5.762 GiB, against C-0049."
- claim: C-0049
  metric: fp16_adjusted_arm_coef_5p155
  group: knapsack_minus_s0le
  direction: above
  threshold: 0.0
  why: "Same reading at 5.155 GiB."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| Stability of correct answers drives the ranking (C-0042, mechanism reading) | Higher-agreement arm has higher accuracy, and its wrong-answer concentration is not higher | Excess agreement is in same-wrong pairs |
| Repeated wrong answers (C-0050) | Higher-agreement arm has higher wrong-answer concentration (95% interval excludes 0) and accuracy not higher | Excess is explained by accuracy (same-correct = k(k−1)/[m(m−1)]) |
| FP16-fidelity proxy (C-0049) | FP16-match-adjusted arm coefficient's interval contains 0 at 5.155 and 5.762 GiB, with the unadjusted difference following the FP16-match difference | Adjusted coefficient excludes 0 with the knapsack better |
| Gold-position effect (C-0051) | Difference only on the document-shuffle generator, concentrated in particular gold-position quintiles | Demonstration-shuffle generator also separates the arms |
| Saturation (C-0042 falsifier) | Every arm's agreement > 0.98 | At least one arm ≤ 0.98 |

## Design
- Manipulated variable: none (analysis of E-0012 outputs). The arm is the comparison factor.
- Controlled variables: identical items, shuffle seeds, answer parser and decode settings across arms, all as in E-0012.
- Strongest simple baseline: per-item accuracy alone (the accounting identity: same-correct pairs = k(k−1)/[m(m−1)]) and per-item FP16 match rate.
- Model / data: Qwen3-8B 16K; E-0012's synthetic items and arms (FP16, knapsack as unchanged comparator, s0le at 4.548, 5.155, 5.357 and 5.762 GiB); any damaged control E-0012 contains.
- Step 0 (gate): read the E-0012 prereg and output schema. Record whether it already reports an agreement-by-correctness cross-tab, and whether item id, permutation, generated text, gold answer, FP16 answer, document order and logits were saved. Any missing required field (item id, permutation, generated answer, gold) means outcome I.
- Seeds: E-0012's shuffle seeds (actual count recorded). Bootstrap with 2,000 resamples of whole original items, keeping all permutations and both arms.
- Known-answer / sanity test:
  - Fixture with gold `A`: outputs `A,A,B` → agreement 1/3, same-correct 1/3, same-wrong 0. Outputs `B,B,A` → agreement 1/3, same-correct 0, same-wrong 1/3. Both must hold under reversed row order.
  - The components must sum to the original E-0012 agreement statistic, including its treatment of invalid outputs.
  - If E-0012 has a damaged arm (for example uniform 2-bit KV), its accuracy must be below FP16's with a 95% interval excluding 0. Its agreement is reported, not required to be lower.

## Metrics
- Primary:
  - Per budget, knapsack minus s0le in item-averaged wrong-answer concentration, defined as agreeing pairs among pairs whose two outputs are both wrong and valid.
  - The FP16-match-adjusted arm coefficient from an item-level regression of agreement on arm, with per-item FP16 match rate as covariate and item-cluster bootstrap intervals.
- Secondary:
  - Per arm and budget: agreement; same-correct, same-wrong, different and invalid shares; per-item accuracy; FP16 match.
  - Per generator: demonstration-shuffle vs document-shuffle differences, with gold-position quintiles where saved.
  - Gold-minus-repeated-wrong logit gap at the first divergent token, where logits exist (unavailable cells marked).
  - Generated tokens of repeated wrong and invalid outputs.
  - The archived verdict sign per budget, with the 4.548 GiB cell flagged as having an interval that crosses zero.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Required fields missing, or a sanity check fails | Analysis not possible | none (I) | S1: revive the dropped new shuffle probe with item-level logging |
| E-0012's locked rule passes; accuracy-driven; wrong concentration not higher; FP16-adjusted coefficient excludes 0 with the knapsack better at both targets | Stability of correct answers beyond FP16 fidelity | C-0050 → refuted-candidate, C-0049 → refuted-candidate (only via audited evidence); C-0042 mechanism note | Run Prereg 3 (pool test) |
| E-0012 passes, but the higher-agreement arm's wrong concentration is higher (interval excludes 0) | Ranking holds through repeated errors | C-0050 supported-candidate; C-0042 mechanism qualified | S1: rethink stability as a metric |
| Adjusted coefficient's interval contains 0 at both targets | Agreement is a fidelity proxy | C-0049 supported-candidate | Pool test deprioritized |
| Difference only on document shuffles, by quintile | Position effect | C-0051 supported-candidate; pointer to C-0043 | Hand to the C-0043 owner |
| All arms > 0.98 | Saturation | C-0042 falsified under its own rule | Graveyard |

## Budget
- Max GPU-hours: 0 (CPU only: `--gpus 0`, partition cpu-max10, QOS nogpu)
- Max wall-clock: 4 h after E-0012's outputs exist

## Pseudocode
```
schema = read(E-0012 prereg, outputs); gate(required_fields) else outcome I
run fixtures (A,A,B / B,B,A, reversed); assert components sum to E-0012 agreement
for budget, arm, generator, item:
    pairs = combinations(shuffle_outputs, 2)
    classify each pair -> same_correct | same_wrong | different | invalid
    item_stats = means over pairs; acc = k/m; fp16_match = mean(out == fp16_out)
    wrong_conc = same_wrong / pairs_with_both_wrong_valid
aggregate per arm (item-averaged); diff = knapsack - s0le
regress agreement ~ arm + fp16_match at item level; cluster bootstrap by item (2000)
by gold-position quintile where doc order saved; first-divergent-token logit gaps where logits saved
report per task, per budget, with tokens
```
~~~

~~~prereg
# Preregistration — E-pending: Shuffle reruns of historical discordant items with correctness-stratified controls

> Created by the synthesis of S1 or S6 and locked with `prereg.lock` (sha256) once the synthesis check passes.

**In plain words:** On past benchmark items, the knapsack and s0le sometimes disagree, with only one of them correct. We rerun those items with their demonstrations or documents shuffled to see whether the losing configuration's answers are unstable (they wander under shuffling) or stably wrong. The items are used only as labelled diagnosis, never for selection. Arms are compared within the same correctness group, so the plain fact that wrong answers wobble more cannot fake a result.

- Type: discriminative
- Target claims: C-0042, C-0050, C-0041
- Depends on: none
- Question (one sentence): At 5.155 and 5.762 GiB, are s0le's losses on knapsack-only-correct items unstable under answer-preserving shuffles beyond what correctness alone predicts, or stably wrong?

## Machine-readable predictions
```predictions
- claim: C-0042
  metric: within_wrong_stratum_agreement_diff
  group: s0le_minus_knapsack
  direction: below
  threshold: 0.0
  why: "If, among items an arm answers wrongly on the original order, s0le's answers are less stable than the knapsack's (upper bound below 0), instability is a property of s0le beyond correctness, supporting C-0042's mechanism."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| Instability explains s0le's losses (C-0042) | Within the original-wrong stratum, s0le's agreement < knapsack's; s0le's original wrong answer is one of several under shuffles | No difference within stratum |
| Stably wrong (C-0050 reading) | s0le's wrong answers on knapsack-only items repeat under shuffles; wrong concentration ≥ knapsack's on its 5 losses | s0le's wrong answers vary |
| FP16-error correction coexists (C-0041) | On knapsack-only wins, FP16 is wrong more often than on s0le-only wins; reported alongside stability on the same items | FP16-wrong fraction equal |

## Design
- Manipulated variable: answer-preserving shuffle of demonstrations (ICL) or documents (KILT RAG).
- Controlled variables: arms (knapsack as unchanged comparator, s0le, FP16), prompts otherwise identical, greedy decoding, A100-80GB as for the stored outputs.
- Strata at each of 5.155 and 5.762 GiB:
  - knapsack-only-correct items;
  - s0le-only-correct items (including the 5 ICL items at 5.762 GiB);
  - a matched sample of both-correct items;
  - a matched sample of both-wrong items.

  Arms are compared within each correctness stratum, not across strata.
- Strongest simple baseline: the correctness-only prediction that wrong items are less stable regardless of arm.
- Model / data: Qwen3-8B 16K, historical-panel ICL and RAG items (labelled diagnosis only), about 200 items × 6 shuffles × 3 arms × 2 budgets.
- Seeds: 6 shuffle seeds per item, fixed before running. Item-cluster bootstrap with 2,000 resamples.
- Known-answer / sanity test: on the original order, each arm reproduces its archived answer on at least 98% of items before any shuffle is read. The run is smoke-tested on one item first.

## Metrics
- Primary: within the stratum "arm wrong on the original order", s0le minus knapsack mean per-item pairwise agreement, per budget.
- Secondary:
  - per-item same-correct / same-wrong / different / invalid shares;
  - whether the original answer is the modal answer under shuffles;
  - FP16 correctness on the same items;
  - generated tokens;
  - first-divergent-token logit gaps.

  All are reported per task and per budget.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Sanity reproduction < 98% | Reruns do not match the archive | none (I) | Fix the harness |
| Within-stratum diff < 0 (upper bound below 0) at both budgets | s0le is intrinsically less stable | C-0042 mechanism evidence (audited) | Prereg 3 gains priority |
| Within-stratum diff interval contains 0; s0le's losses stably wrong | Losses are stable wrong decisions | C-0042 mechanism not supported on these items; pointer to C-0039 / C-0041 | S1 for those threads |
| Mixed across budgets or tasks | Task-specific | Notes only | Report per task |

## Budget
- Max GPU-hours: 30 (the proposer estimated about 14; the timing is unmeasured)
- Max wall-clock: 48 h including queue

## Pseudocode
```
items = discordant + matched both-correct + both-wrong at 5.155, 5.762 (labelled diagnosis only)
for arm in [FP16, knapsack, s0le]: assert reproduce(original) >= 0.98
for item, seed in 6 shuffles: out[arm,item,seed] = greedy(shuffle(item, seed))
per item: pairwise agreement, pair classes, modal answer, FP16 correctness
within stratum (original-wrong): diff = s0le - knapsack; cluster bootstrap
report per task/budget with tokens and logit gaps
```
~~~

~~~prereg
# Preregistration — E-pending: Does shuffle agreement rank a knapsack-independent uniform pool?

> Created by the synthesis of S1 or S6 and locked with `prereg.lock` (sha256) once the synthesis check passes.

**In plain words:** Even if the winning configuration of one pair is more stable, a search metric must rank many configurations. We measure shuffle agreement on the uniformly sampled memory-feasible configurations that thread T07 is scoring on fresh benchmark items. We then check whether agreement predicts their fresh scores better than J, the project's existing search score. Only a positive result here could make shuffle agreement a candidate search metric.

- Type: discriminative
- Target claims: C-0042, C-0049
- Depends on: E-0013
- Question (one sentence): Across T07's uniform feasible configurations at 5.155 and 5.762 GiB, does the rank correlation between shuffle agreement and the fresh six-task verdict exceed J's?

## Machine-readable predictions
```predictions
- claim: C-0042
  metric: spearman_diff_agreement_minus_J_pooled_targets
  group: uniform_pool
  direction: above
  threshold: 0.0
  why: "A 95% lower bound above 0 for (Spearman of agreement with verdict) minus (Spearman of J with verdict) means agreement ranks configurations better than J."
- claim: C-0042
  metric: spearman_agreement_verdict_pooled_targets
  group: uniform_pool
  direction: above
  threshold: 0.0
  why: "A lower bound above 0 means agreement carries any ranking signal at all."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| Agreement ranks configurations (C-0042) | Spearman(agreement, verdict) > Spearman(J, verdict), with the difference's 95% interval excluding 0 | Difference interval contains 0 or is negative |
| Fidelity proxy (C-0049) | Spearman(agreement, verdict) ≈ Spearman(J, verdict); agreement and J highly rank-correlated with each other | Agreement and J weakly correlated |
| Saturation (C-0042 falsifier) | Every configuration > 0.98 agreement; correlation ≈ 0 | Spread in agreement |

## Design
- Manipulated variable: configuration (T07's uniform feasible sample; knapsack as unchanged comparator only).
- Controlled variables: the same synthetic shuffle generator, items, seeds and parser as E-0012 (half its item count); greedy decoding; L40S.
- Strongest simple baseline: J (token-averaged JSD to FP16 on 16 gov_report documents), used as comparator only, never as a proposed metric.
- Model / data: Qwen3-8B 16K; the configurations and fresh six-task verdict from E-0013. The synthetic prompts contain no verdict items.
- Seeds: E-0012's shuffle seeds. The interval is a bootstrap over configurations and items, 2,000 resamples, for the difference between two dependent Spearman correlations.
- Known-answer / sanity test: the E-0012 arms rerun on the half-size item set reproduce their E-0012 agreement within its bootstrap interval. The run is smoke-tested on one configuration and one item first.

## Metrics
- Primary: Spearman(agreement, fresh six-task verdict) minus Spearman(J, verdict), pooled over 5.155 and 5.762 GiB with budget as a stratum.
- Secondary:
  - per-budget correlations;
  - Spearman(agreement, J);
  - the same-correct / same-wrong decomposition per configuration;
  - per-task verdict correlations, with tokens for top and bottom configurations.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Sanity reproduction fails or E-0013 has no usable verdict | Not interpretable | none (I) | Wait or fix |
| Difference lower bound > 0 | Agreement is a better ranker than J | C-0042 supported-candidate (audited) | S3: prospective locked-pick trial on a fresh pool |
| Difference interval contains 0 and agreement–J correlation is high | Fidelity proxy | C-0049 supported-candidate; C-0042 weakened | Graveyard review |
| All agreement > 0.98 | Saturation | C-0042 falsified | Graveyard |

## Budget
- Max GPU-hours: 40 (the proposer estimated about 28 for about 30 configurations × 0.9 GPU-h; unmeasured)
- Max wall-clock: 72 h including queue

## Pseudocode
```
configs = E-0013 uniform pool at 5.155, 5.762; verdict = E-0013 fresh six-task scores
assert E-0012 arms reproduce agreement on half item set
for cfg in configs: agreement[cfg] = mean pairwise agreement over shuffles (item-averaged)
rho_a = spearman(agreement, verdict); rho_J = spearman(J, verdict)
bootstrap(configs, items) -> CI of rho_a - rho_J, stratified by budget
report per budget/task with tokens
```
~~~

---

~~~brief
**What changed.** C-0042 (answer stability under shuffling predicts which compressed configuration wins) now has three alternative explanations that can be tested, and the next step is a free analysis of an experiment already running, not a new GPU probe.
**Question.** When a compressed configuration answers more consistently under prompt shuffles that keep the correct answer fixed, does that track benchmark wins, and if so, why?
**Result.** E-0012 (the running experiment that measures shuffle agreement for the knapsack and our earlier pick s0le at four memory budgets) already tests the ranking. We add a zero-GPU analysis of its saved answers. It checks whether the more stable configuration repeats correct answers or the same wrong answer, whether the gap is just agreement with the 16-bit model, and whether it depends on where the answer-bearing document sits. Two follow-ups are queued: shuffle reruns of past items where only one arm was right (about 14 GPU-hours), and a test of whether agreement ranks thread T07's random pool of configurations better than our existing score J (about 28 GPU-hours, after T07's verdict).
**Why we think so.** Reasoning only. The motivating fact is from the archive: at 5.762 GiB both arms tie on first-token accuracy, yet 38 items are right only for the knapsack and 5 only for s0le. Order sensitivity in few-shot prompting is reported in a verified paper, but not under compression.
**What would prove it wrong.** Agreement ordering the arms against the benchmark at two or more budgets, every arm above 0.98 agreement, or the gap vanishing once 16-bit match is accounted for.
**Disagreements.** One model wanted a new shuffle probe now. The other found it duplicates E-0012. Reading E-0012's design resolves this at no cost.
**Next.** Read E-0012's design and outputs (minutes), then run the zero-GPU analysis.
~~~