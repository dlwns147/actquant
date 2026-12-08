C-0039 (compression error along directions that separate likely next tokens) remains a hypothesis. At both target memory budgets, the knapsack allocation beats the search-selected allocation on the historical benchmark and has greater aggregate logit error on prose. Neither observation tells us which allocation has less hidden-state error in the directions that separate the leading token from its competitors. [OBS:knowledge/claims.jsonl] [OBS:context/PROJECT_recent.md] [INFER] The cheapest immediate check is to recover the archived top-two gap ordering for this exact pair. The decisive first measurement is the pending full-sample hidden-state comparison. [OBS:experiment/prereg.md] [INFER]

## 1. Convergent

Both candidates distinguish two questions. **Does the prose reversal occur?** E-0011 (the full-sample prose projection experiment) asks whether the knapsack has **higher total error and lower own-competitor projected error** than `s0le`, the allocation selected by minimizing average next-token distribution divergence from the 16-bit floating-point reference (FP16). Both inequalities must hold at **both 5.155 and 5.762 gibibytes (GiB)**. **If it occurs, do the current competitors matter?** E-0018 (matched competitor substitution) addresses that narrower question. Neither experiment has an audited result in this record. [OBS:experiment/prereg.md] [OBS:PROMPT.md]

For one prose prefix, let \(e\) be the compressed model’s hidden state minus the FP16 state **after final normalization**, at the input to the shared output head. Let \(V\) contain five output-weight differences, each subtracting a competitor’s row from the FP16 leading token’s row. Then \(Ve\) gives the exact changes in those five logit gaps. With \(P=V^\dagger V\), \(\|Pe\|^2\) gives squared hidden-state error inside their span. Rescaling a row changes its contribution to \(\|Ve\|^2\) while preserving the span. Thus the registered primary quantity is \(\|Pe\|^2\), in squared hidden-state units. Gap error, in squared logit units, answers a complementary question. [OBS:experiment/prereg.md] [INFER]

Both candidates retain two geometric explanations. Protection could depend on the particular alternatives plausible **at this prefix**, or it could extend to **natural token distinctions shared across prefixes**. A prose reversal alone would be compatible with either. Even a resolved prose mechanism would leave open whether it explains benchmark wins or selects a better allocation. [SPEC] [INFER]

## 2. Divergent

**A — The leading token could account for apparent sharing.** Every answer-minus-competitor row contains the same leading-token row. A *recipient* is the prefix whose error is scored. A *donor* lends a competitor set while the recipient error stays fixed. Substitution within the same document and leading token can test dependence on the alternatives. A second comparison changing the leading token, with comparable rank, overlap and coverage, is needed to separate leading-token protection from broader sharing. For a uniformly random rank-\(r\) span in dimension \(d\), expected energy is \(r\|e\|^2/d\). This gives a known-answer control for the projection code. [OBS:candidates/A.md] [INFER]

**A — The reversal might exist only in the benchmark narrative.** Benchmark answer positions and ordinary prose prefixes can involve different decisions. An audited failure of the parent ordering would remove the need to explain a prose reversal even if the historical benchmark advantage persisted. [SPEC] [INFER]

**B — The archive already constrains a logit explanation.** Total centered-logit squared error (TR), measured against FP16 on the final 512 tokens of each of 16 `gov_report` documents, was \(1.516\times10^5\) for knapsack versus \(1.427\times10^5\) for `s0le` at 5.155 GiB, and \(6.879\times10^4\) versus \(6.657\times10^4\) at 5.762 GiB. These are approximately 6.2% and 3.3% excess error in the archive’s squared-logit aggregate, with one quantized model per allocation per budget and no reported interval. For \(n\) token logits with errors \(z_i\), \(\sum_i(z_i-\bar z)^2=(2n)^{-1}\sum_{ij}(z_i-z_j)^2\). The aggregate therefore constrains average pairwise gap error over the archived token support. It leaves open protection of plausible competitors and the ordering of orthogonal projected energy. [OBS:context/PROJECT_recent.md] [INFER]

**B — The archived top-two measurement is informative at the right level.** Squared top-two logit-gap error, \(dm^2\), had panel concordance of 0.36 and 0.41 at the lower and upper budgets, versus 0.31 and 0.45 for the original divergence score \(J\). Concordance measures agreement with benchmark ordering across configuration pairs. At **5.155 GiB**, third- and fourth-margin-quartile concordances were **0.54 and 0.38**. At **5.762 GiB**, they were **0.50 and 0.55**. A low-margin weighting scored 0.05 at the upper budget. These were exploratory splits. The exact knapsack-versus-`s0le` \(dm^2\) ordering remains unknown. Its proposed source is `save/spec/Qwen3-8B_H1q.jsonl`, the per-allocation gap archive named by B. [OBS:context/PROJECT_recent.md] [OBS:candidates/B.md]

**B — Position and sampling mechanisms give different predictions.** Error could move between confident and uncertain prefixes, accumulate differently with context length, or concentrate in a few extreme positions or channels. A fourth possibility is that the allocation difference varies too much across documents or calibration draws to reproduce. Margin strata, absolute position, trimming and paired document resampling address different parts of these accounts. [SPEC] [INFER]

**Literature context.** *Accuracy is Not All You Need* reports offsetting answer flips under compression, and *Flat Score, Amplified Failures: How the Error Budget Masks Damage in Quantized LLM Agents* reports process-level damage under similar aggregate scores. They motivate examining individual decisions. Neither measured this allocation pair. [FACT:arXiv:2407.09141] [FACT:arXiv:2607.27275] [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141) · [Flat Score, Amplified Failures](https://arxiv.org/abs/2607.27275)

*Massive Activations in Large Language Models* documents unusually large activations. *KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference* studies layer-dependent key/value cache quantization. Both provide motivation. Concentration of **post-normalization compression error** and a **late-position advantage for this knapsack** remain unmeasured. [FACT:arXiv:2402.17762] [FACT:arXiv:2502.04420] [Massive Activations](https://arxiv.org/abs/2402.17762) · [KVTuner](https://arxiv.org/abs/2502.04420)

## 3. Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A prioritizes matched substitution for identifying prefix specificity. B prioritizes varying the number \(K\) of leading tokens for characterizing where distortion accumulates. | Check the E-0011 artifact manifest and tensor shapes at zero graphics processing unit (GPU) hours. If the parent reversal is audited and aligned states exist, compute the registered donor contrast and report both forms of the \(K\)-sweep descriptively. The donor analysis allows zero additional GPU-hours and up to 24 CPU wall-clock hours. A separate replay for exploratory diagnostics was estimated at about one GPU-hour without a timing record. [OBS:experiment/prereg.md] [OBS:candidates/B.md] |
| A permits protection shared across many natural token distinctions. B emphasizes a shared set of plausible tokens whose advantage becomes diluted by the vocabulary tail. | On the same recipient errors, compare same-token donors, changed-token donors and a fixed plausible set. Match rank and report overlap and coverage. This costs zero additional GPU-hours if states and the head are available. Negative effects under same-token donors alone leave both accounts open. [INFER] |
| A gives the absence of a prose reversal substantial weight. B emphasizes noise as a reason an apparent ordering could disappear. | Read the audited parent effect and paired document intervals. A resolved contrary ordering and a wide interval spanning zero have different implications. This costs zero additional GPU-hours for saved outputs. Dependence on the quantization draw requires independently calibrated models and belongs to the calibration thread. Its cost is unknown. [INFER] |

For E-0018, let \(O\) and \(D\) be knapsack-minus-`s0le` projected energy with own and borrowed competitors on the **same eligible recipients**, and let \(Q=O-D\). Report \(O,D,Q\), total error and coverage separately. A negative \(Q\) can occur with both \(O\) and \(D\) positive. The registered evidence for extra own-competitor protection is a simultaneous interval wholly below zero at both budgets. A negative \(D\) point estimate describes retention. An interval for \(Q\) spanning zero leaves equivalence unresolved. Comparable retention requires a prespecified equivalence margin. Missing states or fewer than three common eligible documents make the conditional comparison unassessable. [OBS:experiment/prereg.md] [INFER]

## 4. Dropped

- **A’s implication that relevant direct archive evidence is absent.** The hidden-state projection is unmeasured, but TR already compares these exact allocations, and an archived top-two diagnostic exists. Omitting both understates the historical constraint. [OBS:context/PROJECT_recent.md]
- **B’s identification of competitor specificity with the parent claim, and of early versus late \(K\)-crossings with a mechanism.** The parent permits shared protection. Varying \(K\) changes token rank, span geometry and gap weighting without exchanging competitors. The proposed crossing ranges of tens versus hundreds of tokens are speculative and cannot serve as falsifiers. [INFER]
- **A full-vocabulary TR endpoint for every sweep.** A full-rank projector returns total hidden-state error. Answer-anchored gaps yield a different sum from centered all-pairs gaps. Only a separately centered-logit calculation with matching prefixes, support, centering and aggregation can reproduce archived TR. A mismatch first calls for checking those definitions. [INFER]
- **Panel concordance as evidence against the target pair, and mandatory loss of projected advantage after trimming.** The first inference substitutes a panel statistic for an unknown pair ordering. The second confounds changes in total error with changes in projected error. Report both trimmed quantities separately. [INFER]
- **Reviving closed selectors or inferring long-context growth from relative position inside a short tail.** G-0001 (confidence and margin reweightings), G-0084 (repeated centered-logit direction), G-0085 (logit trace), G-0086 (margin erosion) and G-0087 (top-two margin quartiles) remain closed as selector proposals. Stratification here diagnoses an explanation. The archive’s 512-token windows require absolute positions and adequate coverage before they can test accumulation over a 16K-token context. [OBS:knowledge/graveyard.jsonl] [OBS:context/PROJECT_recent.md] [INFER]

## 5. Ranked shortlist

The ranking orders questions by what can be learned from the available measurements. Priors are qualitative judgments. Every proposed mechanism remains unconfirmed. [INFER]

| Rank and source | Mechanism, prior and discriminating result | What becomes worth pursuing if true |
|---|---|---|
| 1 · A | **The prose reversal is absent. Medium.** Existing aggregate prose comparisons favor `s0le`. An audited reversal on the full sample at both budgets falsifies this account. [OBS:knowledge/claims.jsonl] [INFER] | Examine the actual benchmark decision positions. [INFER] |
| 2 · Both | **The current competitors receive extra protection. Low–medium to medium.** The shared output head provides a direct route from error to gap changes. A resolved \(Q>0\) at either budget contradicts extra own-competitor protection at both. [INFER] | Prefix-specific competitor geometry could inform a benchmark-free diagnostic. [INFER] |
| 3 · A | **Protection follows the leading token. Medium.** Its row recurs across all five gaps. Same-token donors should retain the advantage and changing the leading token should weaken it. Comparable retention after changing tokens would undermine this account. [SPEC] | Study recurrent distinctions associated with the leading token. [INFER] |
| 4 · Both | **Protection is shared across natural plausible tokens. Low for unrestricted sharing, medium for the plausible-set version.** Changed-token donors or a fixed plausible set should retain the advantage. Loss under matched changed-token donors challenges broad sharing. The probability-weighted \(J\) already favors `s0le`, making a simple tail explanation less persuasive. [OBS:knowledge/claims.jsonl] [INFER] | Characterize shared output geometry and the role of the vocabulary tail. [INFER] |
| 5 · B | **Error moves between confidence strata. Medium.** A pooled projected advantage could arise from lower total error at confident positions and higher error elsewhere. Higher total error in confident strata or a resolved within-stratum projected-fraction difference contradicts the pure account. The archived quartile signal was post hoc, and a related registered hybrid failed. [OBS:knowledge/graveyard.jsonl] [SPEC] | Identify which positions carry decision error, subject to existing graveyard conditions. [INFER] |
| 6 · B | **Document sampling obscures the ordering. Medium.** Sixteen documents and one model per arm leave sampling and model-draw uncertainty distinct. A resolved paired energy difference contradicts the prediction that all document intervals span zero. [OBS:context/PROJECT_recent.md] [INFER] | Determine document coverage and separately estimate calibration variability. [INFER] |
| 7 · B | **Extreme positions or channels dominate total energy. Low–medium.** Trimming should reverse the total-error ordering. Persistence of positive total error under both proposed trims challenges the account. Final normalization weakens a simple raw-magnitude explanation. [OBS:context/PROJECT_recent.md] [SPEC] | Diagnose aggregation sensitivity before interpreting the mean. [INFER] |
| 8 · B | **Key/value cache error accumulates more slowly for the knapsack. Low–medium.** Total-error difference should fall with absolute position and become negative late. A flat or rising profile over adequately covered long contexts challenges the account. Short coverage leaves it untested. [SPEC] | Study the context lengths at which allocation changes affect decisions. [INFER] |

### Discrimination table

Signs refer to **knapsack minus `s0le`**. A minus favors knapsack for an error measurement. “≈0” means the pure rival predicts no systematic extra own-competitor benefit. It does not establish equivalence. The absence account has no conditional donor prediction once the parent fails. The entries are predictions, not results. [SPEC]

| Explanation | Archived top-two \(dm^2\) | Full-sample own / total energy | Same-token \(Q\) | Changed-token donor | \(K\)-sweep: projected energy / answer-anchored gaps | FP16 margin quartiles | Absolute position | Trimmed total | Paired document interval |
|---|---|---|---|---|---|---|---|---|---|
| Prose reversal absent | Either sign | Required −/+ fails at ≥1 budget | No systematic effect expected; gated | Gated | No required joint reversal | No required pattern | No required pattern | No required sign | Can resolve a contrary ordering |
| Own competitors | Small-set − expected | −/+ at both | **Negative at both** | Advantage generally weakens | Small-set protection possible in both; crossing unspecified | Fraction difference can persist | No required trend | Usually remains + | Own and \(Q\) can resolve below zero |
| Leading token | − possible | −/+ at both | ≈0 | Advantage weakens | Both curves can depend on leading-token identity | No required crossover | No required trend | Usually remains + | Same-token donor advantage can resolve |
| Shared plausible tokens | − plausible | −/+ at both | ≈0 | Advantage persists | Protection may persist as plausible tokens enter either curve | No required crossover | No required trend | Usually remains + | Changed-token donor advantage can resolve |
| Confidence mixture | − mainly in confident strata | Pooled sign depends on mixture | ≈0 | Little dependence on identity | Within-stratum effects track position mix; curves need not coincide | **Confident total −, uncertain total +; similar fractions** | No required trend | Usually remains + | Stratum effects can resolve |
| Document sampling | Unstable | Both differences uncertain | ≈0, unresolved | Unstable | Both curves have uncertain signs | Unstable | Unstable | Unstable | **Intervals span zero** |
| Extreme observations | Unspecified | Own may be − while total is + | ≈0 | No required change | Curves sensitive to extremes; assess each after trim | No required crossover | Isolated spikes possible | **Reverses to −** | Sensitive to which documents contain extremes |
| Context accumulation | Unspecified | Depends on positions sampled | ≈0 | No required change | Both can vary with absolute position | No required crossover | **Falls; last decile −** | Usually remains + overall | Late-position effect can resolve |

For a descriptive sweep, use the FP16 top \(K\) tokens at \(K=2,6,20,100,1000\) and full support where feasible. Report \(\|P_K e\|^2\) and answer-anchored \(\|V_K e\|^2\) separately. The random-span control follows \(r\|e\|^2/d\) in expectation for **every** explanation. It checks the implementation and has no power to rank the mechanisms. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]

**Highest discrimination per additional GPU-hour.** For **prefix specificity**, the single best measurement is the registered matched \(Q\). Its scope is deliberately narrow: it separates rank 2 from the other seven explanations, conditional on the parent reversal. There is no defensible single scalar winner across all eight. The best first measurement across the shortlist is E-0011’s **paired per-prefix total and own-projected energies**, retaining document ID, FP16 margin and absolute position. The same readout tests the premise and supports stratum, outlier and sampling checks. The \(K\)-sweep describes where error appears; matched substitution identifies whether exchanging competitors changes it. First inspect the manifest and look up the archived \(dm^2\) pair at zero GPU-hours. Top-\(K\) logits alone support gap diagnostics; the hidden-state analyses require aligned states or recoverable errors. [OBS:experiment/prereg.md] [INFER]

**Parking lot.** *What LLMs Do in the Shadows: Reading Context Reliance from the Unembedding Dark Space* reports a context-reliance signal in directions weakly expressed at the output. An intermediate-layer retrieval account overlaps T06 (key precision and retrieval), C-0043 (confusion between keys), C-0054 (capture by a favored context position) and C-0055 (value corruption after selecting the record). It remains outside this output-head test. [FACT:arXiv:2610.23182] [OBS:knowledge/claims.jsonl] [What LLMs Do in the Shadows](https://arxiv.org/abs/2610.23182)

## 6. Knowledge updates

The full-sample absence account is the existing parent’s falsifying outcome. Calibration-draw variability already has its own thread. The additions below record the narrower, independently testable explanations without changing the parent’s status. [OBS:knowledge/claims.jsonl] [INFER]

```claims-jsonl
{"op":"add","id":"C-0057","kind":"hypothesis","title":"Current competitors receive extra protection","statement":"Conditional on E-0011 establishing higher total error but lower own-competitor projected error for knapsack than s0le at both 5.155 and 5.762 GiB on Qwen3-8B prose, the knapsack gains an extra projected-energy advantage from using each prefix’s own competitors.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["At each budget the simultaneous interval for the matched own-minus-borrowed difference in knapsack-minus-s0le projected energy lies below zero when donors share the document, leading token and span rank."],"falsified_by":"If borrowed competitors give the knapsack a resolvably larger relative projected-energy advantage than each prefix’s own competitors at either budget, the predicted extra own-competitor advantage at both budgets fails.","source":"both"}
{"op":"add","id":"C-0058","kind":"hypothesis","title":"Protection follows the leading token","statement":"On Qwen3-8B prose at 5.155 and 5.762 GiB, the knapsack’s hypothesized projected-energy advantage over s0le is shared among prefixes with the same FP16 leading token and weakens when that token changes.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["Same-token donor projected energy favors the knapsack at both budgets, and changing the donor leading token increases the knapsack-minus-s0le difference under comparable rank, overlap and coverage."],"falsified_by":"A resolved extra own-competitor advantage within the same leading token contradicts a pure leading-token account, as does equivalent retention under changed-token donors within a prospectively specified tolerance.","source":"A"}
{"op":"add","id":"C-0059","kind":"hypothesis","title":"Protection spans shared plausible tokens","statement":"On Qwen3-8B prose at 5.155 and 5.762 GiB, the knapsack’s hypothesized projected-energy advantage over s0le extends to natural plausible-token spans shared across leading-token identities.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["The knapsack-minus-s0le projected-energy difference remains negative with rank-matched changed-token donors at both budgets, and a fixed plausible-token set retains the advantage if vocabulary-tail dilution explains the aggregate gap error."],"falsified_by":"A resolved loss of the advantage under comparable changed-token donor spans at either budget contradicts broad sharing across token identities.","source":"both"}
{"op":"add","id":"C-0060","kind":"hypothesis","title":"Confidence strata explain pooled projection","statement":"If the knapsack shows lower pooled own-competitor projected energy than s0le on Qwen3-8B prose at both target budgets, the difference arises from how total error is distributed across FP16 confidence strata.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["At 5.155 and 5.762 GiB the knapsack has lower total error in confident margin quartiles and higher error in uncertain quartiles, with comparable projected fractions within quartiles under a prespecified tolerance."],"falsified_by":"Higher knapsack total error in confident quartiles at either budget or a resolved within-quartile difference in projected fraction beyond the prespecified tolerance contradicts the pure confidence-mixture account.","source":"B"}
{"op":"add","id":"C-0061","kind":"hypothesis","title":"Document sampling obscures energy orderings","statement":"Sampling prose documents leaves knapsack-minus-s0le energy differences unresolved for the fixed Qwen3-8B allocations at 5.155 and 5.762 GiB.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["Paired 95% document-bootstrap intervals for total, own-projected and gap error contain zero at both budgets."],"falsified_by":"A paired document interval excluding zero for total or own-projected energy at either budget contradicts the prediction of uniformly unresolved fixed-model orderings.","source":"B"}
{"op":"add","id":"C-0062","kind":"hypothesis","title":"Extreme observations determine total error","statement":"A small set of positions or channels accounts for the knapsack’s hypothesized excess total post-normalization error over s0le on Qwen3-8B prose at both target budgets.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["Removing the top 1% of positions by error norm or the eight channels with largest FP16 magnitude reverses the positive total-error contrast at 5.155 and 5.762 GiB."],"falsified_by":"A positive knapsack-minus-s0le total-error contrast at both budgets after both proposed trims contradicts the proposed outlier explanation.","source":"B"}
{"op":"add","id":"C-0063","kind":"hypothesis","title":"Knapsack error grows more slowly with context","statement":"On long Qwen3-8B prose contexts at 5.155 and 5.762 GiB, slower accumulation of key/value cache error under the knapsack produces lower late-position total error than s0le.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["Knapsack-minus-s0le total error falls with absolute token position and is negative in the last position decile at both budgets."],"falsified_by":"A flat or rising profile over adequately covered long contexts, or resolved positive last-decile total error at either budget, contradicts the accumulation prediction.","source":"B"}
```

```threads
threads:
  - problem: C-0039
    key_hypothesis: C-0057
    key_solution: null
    why: "Matched competitor substitution can identify an extra prefix-specific advantage if the full prose experiment establishes the reversal."
  - problem: C-0011
    key_hypothesis: C-0046
    key_solution: null
    why: "Uniform feasible sampling tests whether independent pools contain configurations competitive with the knapsack."
  - problem: C-0014
    key_hypothesis: C-0023
    key_solution: null
    why: "Paired variance determines which gains the fresh evaluation can resolve against both baselines."
  - problem: C-0015
    key_hypothesis: C-0032
    key_solution: null
    why: "Independent calibration draws separate model variation from uncertainty over evaluation items."
  - problem: C-0016
    key_hypothesis: C-0041
    key_solution: null
    why: "Paired outcomes on reference errors show whether compression gains arise from correcting those errors."
  - problem: C-0019
    key_hypothesis: C-0055
    key_solution: null
    why: "Correct record identification followed by a wrong suffix predicts a recognizable class of retrieval failures."
  - problem: C-0020
    key_hypothesis: C-0024
    key_solution: null
    why: "A constant class-preference shift is a testable explanation of the coarse question-classification gain."
  - problem: C-0021
    key_hypothesis: null
    key_solution: null
    why: "The disagreement between probability scores and alias-based retrieval scoring requires blinded adjudication."
  - problem: C-0035
    key_hypothesis: C-0034
    key_solution: null
    why: "Opposing key and weight precision rankings are needed to distinguish a key-specific retrieval account."
  - problem: C-0036
    key_hypothesis: C-0056
    key_solution: null
    why: "Bounding retrieval’s contribution helps explain how changing task weights could change the archived contrast."
```

```refs-jsonl
{"id":"arXiv:2407.09141","title":"Accuracy is Not All You Need"}
{"id":"arXiv:2607.27275","title":"Flat Score, Amplified Failures: How the Error Budget Masks Damage in Quantized LLM Agents"}
{"id":"arXiv:2610.23182","title":"What LLMs Do in the Shadows: Reading Context Reliance from the Unembedding Dark Space"}
{"id":"arXiv:2402.17762","title":"Massive Activations in Large Language Models"}
{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"}
{"id":"arXiv:2410.02694","title":"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly"}
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts"}
```

~~~brief
**What changed.** We separated the question of whether compression preserves likely-token distinctions on prose from the question of whether the particular competing tokens at each prefix matter.

**Question.** Why does the knapsack allocation beat the search-selected allocation on benchmarks at two memory budgets while producing greater aggregate logit error on prose?

**Result.** C-0039 (protection of likely-token distinctions) remains open. E-0011 (the full prose comparison) tests whether knapsack has greater total hidden-state error but less error along directions separating the leading token from its alternatives at both 5.155 and 5.762 gibibytes. If so, E-0018 (matched competitor substitution) tests whether the advantage weakens when another prefix supplies the alternatives.

**Why we think so.** The benchmark and logit orderings are archived observations from one model per allocation per budget. The proposed explanations rest on reasoning. No audited experiment establishes the prose effect.

**What would prove it wrong.** A resolved contrary projected-error ordering at either budget defeats the two-budget claim. If borrowed alternatives give a larger advantage, that contradicts the narrower current-competitor explanation.

**Disagreements.** One model prioritizes exchanging competitors. The other prioritizes measuring how error changes as more tokens enter the comparison. Only the exchange directly tests competitor identity.

**Next.** Recover the archived top-two gap ordering and inspect saved states at zero additional graphics processing unit hours. We do not yet know whether the states needed for substitution are available.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview

## Problem

We seek a benchmark-free way to allocate weight precision, key/value cache precision and pruning under a hard memory budget. A locked allocation must beat a sensitivity-based knapsack and a preset grid on fresh items. On the archived Qwen3-8B evaluation with a 16K-token context and one model per allocation per budget, knapsack beat the original search pick by 0.87 eight-family macro points at 5.155 gibibytes (paired 95% interval +0.11 to +1.60) and 1.06 points at 5.762 gibibytes (+0.38 to +1.75). At 4.548 gibibytes it lost 1.31 points despite gaining 19 points on synthetic key/value retrieval.

C-0003 (the archived candidate-pool ceiling) records that even perfect retrospective selection among five independent configurations fell short of knapsack by 1.01 and 0.92 macro points at the target budgets. The prospective verdict requires positive lower bounds against both baselines on fresh synthetic retrieval, three knowledge-intensive question-answering tasks and two classification tasks, plus no significant historical-panel loss.

## What is established

Verified papers establish that long-context evaluations cover distinct capabilities, that performance across categories can correlate weakly, and that moving relevant information changes retrieval accuracy. These results motivate reporting separate tasks and context positions. [HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly](https://arxiv.org/abs/2410.02694) · [LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding](https://arxiv.org/abs/2308.14508) · [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)

No audited project experiment has established why knapsack wins. E-0001 (fresh-item and baseline-output audit) ended inconclusive because the required 200-item grid verdict was unavailable. Preliminary deduplicated counts range from 373 synthetic retrieval clusters to 2,392 clinic classification clusters. The archived long-context benchmark, passage reranking and question-classification tasks had zero fresh clusters under that audit.

## Current hypotheses

C-0039 (error along likely-token distinctions) is hypothesized. E-0011 (full prose projection test) compares each allocation with the same 16-bit reference. The knapsack must have greater total hidden-state error and lower error along leading-token-versus-competitor directions at both budgets. Archived aggregate logit error favors the search pick at both. This measures a different quantity.

If the prose reversal holds, E-0018 (matched competitor substitution) asks whether borrowing competitors weakens the knapsack’s advantage while keeping the prefix, error and leading token fixed. C-0057 (current competitors), C-0058 (shared leading token) and C-0059 (shared plausible-token geometry) are competing hypotheses. Changing the leading token in a separate comparison would distinguish the latter two. C-0060 (confidence strata), C-0061 (document sampling), C-0062 (extreme observations) and C-0063 (long-context accumulation) predict different responses to stratification, resampling, trimming and absolute position. All are reasoning only. A prose result would still require a prospective test of allocation quality.

Other live questions concern memory accounting and task weights, the frequency of competitive configurations in a uniform feasible sample, module precision thresholds, answer stability under shuffling, and whether compression corrects reference errors. Running or queued comparisons address each. At the lowest budget, a two-record retrieval probe can separate similar-key confusion, capture by a favored position and corruption while copying the selected value. Returning outdated values requires a separate repeated-key test. Other threads examine classification preference shifts, repeated evaluation queries, calibration draws and near-tied search seeds. Evaluation power remains uncertain.

## Tried and dropped

Closed directions include reweighting prose divergence, margin and spectral selectors, synthetic retrieval selectors, reference-based context-response scores and format-failure explanations. Part swaps and knapsack hybrids are outside scope. The archived winner test was deferred at an estimated 300 A100 GPU-hours. Early stopping after a correct prefix remains parked pending stored stop decisions.

## Open questions and next step

We do not know the exact allocation-pair ordering under archived top-two gap error or whether aligned post-normalization states survive. Check both at zero additional graphics processing unit hours. Then read the audited full prose result. If the reversal holds, matched substitution can use the stored states at zero additional GPU-hours. In parallel, the existing project priorities are to recount memory, bound retrieval’s share of the score difference, and check repeated keys and position coverage before timing a retrieval probe.
~~~