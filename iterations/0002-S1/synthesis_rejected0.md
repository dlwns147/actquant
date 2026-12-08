# Synthesis: S1 Diagnose, iteration 2 (focus C-0014, C-0020, C-0021)

**What I checked.** I read the candidates, both reviews, CHARTER, directives, STATE, claims, graveyard, `prev/` and `context/codex_rounds/R17_review_by_codex.md`. No `check_feedback.md` exists. In this session I looked up every citation that is new to the refs file. All of them resolve to the stated titles, including the one the reviewer added (arXiv:2405.00632) and the Hand–Till DOI.

**Overall shape.** A and B propose the same three experiments in the same order, and each costs 0 GPU-h at its first step. The reviews disagree on which candidate is better: R1 prefers A and lists three fatal flaws in B; R2 prefers B and finds no fatal flaw in either. Most of the differences are design details inside each experiment, so this synthesis mainly merges designs.

---

## 1. Convergent (both candidates; agreement is not evidence)

**Ranking.** Both rank the experiments the same way. C-0014 (fresh-item and joint-power audit) comes first, then C-0020 (TREC class offset vs ordering), then C-0021 (blinded RAG adjudication). Both rank C-0014 first because its result determines how any later prospective win or null result at both targets can be read. [INFER]

**C-0014 (fresh items and joint power).**
- Both deduplicate verdict items against every earlier verdict and diagnostic manifest, including LongBench-E. [OBS:context/PROJECT_recent.md] LongBench-16K was reused at full size.
- Both estimate paired variance per contrast rather than reusing R9's pooled 0.183. [OBS:prev/synthesis.md]
- Both resample task–prompt clusters with every arm and budget carried together. [FACT:arXiv:2411.00640]
- Both estimate the probability that the full §7 rule passes: positive lower bounds at both targets against **both** knapsack and grid, and no significant loss at any other budget. [OBS:CHARTER.md]
- Both report a power curve or minimum detectable effect, and both treat the variance of a future pick as unknown. [INFER]
- Both require reproducing the historical contrasts as a known-answer check. [OBS:knowledge/claims.jsonl C-0001]

**C-0020 (TREC: class offset or discrimination).**
- **Shared theory.** For a fixed label map, the terminated-label log odds of class a over class b is s_ab(q) = log P(a⏎|q) − log P(b⏎|q). A constant per-pair offset leaves the ordering of questions within that pair unchanged; accuracy can still move. [INFER] [FACT:arXiv:2102.09690]
- Both need terminated scores for all six TREC-coarse labels.
- Both flag that R17 may hold only two-label odds. A says the archive "may" be incomplete; B adds a CPU Step 0 check. [OBS:context/codex_rounds/R17_review_by_codex.md:30] The reviewed minimum scored "the same original losing answer and its mapped counterpart."
- Both report class frequencies, recall and confusions per map.
- Both resample by question across maps.

**C-0021 (RAG answer identity).**
- Both blind the adjudication, present the two answers in random X/Y order, and include scorer ties.
- Both code the entity each answer asserts, valid aliases and incidental substring matches, and report paired results per task and per budget. [FACT:arXiv:2109.05289]
- Shared facts: at 5.762, 22 items were correct only for the knapsack and 15 only for `s0le` (exact p = .324). The knapsack also had lower first-listed-gold log probability on all four RAG tasks. [OBS:context/codex_rounds/R18_review_by_codex.md] [OBS:context/PROJECT_recent.md]

## 2. Divergent (from one candidate only, and survived review)

**A: power audit**
- Reconstruct each task score and the macro from archived generations.
- A prompt-hash or scoring-convention mismatch disqualifies a historical contrast as a variance estimate.
- Report cells with only partial overlap. Keep fresh answers sealed.
- Known-answer checks: a used item re-inserted under a different split ID must count as 0 fresh items, and an arm compared with itself must give 0 difference on every resample. Both reviews kept these. [OBS:reviews/R2.md]

**A: TREC**
- Measure within-pair ordering as the probability that a true-a question has a higher s_ab than a true-b question, with half credit for ties.
- Fix equal pair weights in advance. Cluster intervals by original question across maps.
- Keep a separate outcome for question-dependent changes whose effect on discrimination is unresolved.
- Use deterministic fixtures: one class constant chosen to flip an argmax with every ordering unchanged, and one cross-label score swap that changes a known ordering. R1 recommends these over B's checks.

**A: RAG**
- Two independent readers. Report bounds that assign unresolved cases in either direction.
- Join first-gold span log probability to each *adjudicated output type*.
- Include a fixture where the answer explicitly rejects the gold entity and must get no credit even when the substring matches. Swapping arm labels must reverse the signed difference exactly.
- Keep A's narrow wording: a surviving advantage alongside lower first-gold probability establishes an endpoint *discrepancy* for that cell. Both reviews endorsed this.

**B: scope note**
- Results from P2 and P3 have task-specific scope and move no target loss.
- Neither may become a selection score or calibration object (CHARTER §3).
- B names the nearest previous attempt for each proposal (directive 2026-12-02).

**B: power audit**
- Count fresh items against every stored verdict output, HELMET-50, the R17 rename run and the calibration sets. Keep only items that fit 16K.
- Deduplicate by normalized query text. R2 questioned B's attribution of the "175 / 152" figure; see the review note under Dropped.
- Distinguish regenerable items (`json_kv`) from fixed ones.
- Use arm-specific paired SDs for all five independent arms against knapsack **and** grid, citing compression-induced answer flips. [FACT:arXiv:2407.09141]
- Report P(≥ 1 significant loss elsewhere | true tie) and the correlation across budgets.
- Known-answer checks: reproduce C-0001's intervals within ±0.05; recover a planted +1.0 arm within ±0.05 of analytic power; flag 20 seeded used items; give identical decisions on 3 bootstrap seeds.
- LongBench-E is a length-balanced LongBench variant. [FACT:arXiv:2308.14508]

**B: TREC**
- Collect all six terminated label scores plus the greedy output, for FP16, `s0le` and the knapsack at 5.155 and 5.762.
- Primary population P-main: 500 held-out TREC-coarse train-split questions in 3 disjoint draws. These consume no fresh verdict items, which R2 flagged as the correct interaction with P1.
- Secondary population P-verdict: the 175 unique verdict questions × 4 R17 maps.
- Compare class-indexed with name-indexed offsets across R17 maps. This links C-0020 to C-0013.
- Check agreement between free-greedy and constrained-argmax labels, and report invalid-label mass.
- Costed GPU fallback: about 3.3 L40S-h, cap 5, about 1.4 h if scores are already stored.
- Theory from the calibration literature: [FACT:arXiv:2309.17249] [FACT:arXiv:2305.19148] [FACT:arXiv:2405.02743]. Per R1, these motivate the test but supply no evidence that allocation induces a question-independent offset.
- B's consequence if the offset account holds: no FP16-fidelity reading can reward an offset gain that FP16 plus the same offsets reproduces. [INFER] This bears on C-0002.

**B: literature gap, as corrected by R2**
- [INFER] B found no study of quantization changing ICL label *bias versus discrimination*.
- [FACT:arXiv:2405.00632] The closest neighbor reports that 4-bit GPTQ lowers confidence in true labels, mostly on items where the full-precision model was already unsure.
- That paper studies confidence and calibration, not per-class offsets versus ordering, so the narrowed gap stands.

**B: RAG**
- Coding categories: asserted entity, correct, incorrect, hedged multi-entity, abstention, incidental substring.
- Report κ between adjudicators. Seed 20 known items into the blinded stream; each adjudicator must score ≥ 19/20, with κ ≥ 0.8.
- Count non-first-alias use among knapsack-only wins, as a descriptive count (see Dropped).
- B judges 5.762 unresolvable (37 discordant) and 5.155 the informative budget. [OBS:context/PROJECT_recent.md] That file reports +2.1 pp at 5.155.
- 1–3 A100-h alias-mass scoring follows only if adjudication resolves a difference.
- Lexical matching misjudges correctness. [FACT:arXiv:2305.06984]

**B: parking lot.** C-0015 (crossed AWQ draw × allocation), C-0016 (matched FP16 A100 verdict, about 4 A100-h), and TREC fine / Banking77 only if the offset account holds on coarse.

## 3. Conflicts (not resolved here)

| # | Conflict | Cheapest resolving action and cost |
|---|---|---|
| 1 | **Overall preference.** R1 prefers A (sounder TREC comparator, narrower RAG claims). R2 prefers B (TREC produces data, sharper preregistered rules, runnable RAG). | None needed. The ranked items are the same; each conflict below is handled separately. |
| 2 | **C-0020 decisive endpoint.** A uses a within-pair ordering test. R2 says it can only *reject* offsets, because "constant to numerical precision" never occurs. B uses R, the cross-fitted offset-corrected gap ratio. R1 calls R fatal: wrong comparator (knapsack − `s0le`, not − FP16), unstable when the raw gap is small, and fitted offsets can hide question-dependent changes. R2 suggests log-likelihood (batch-calibration-style) offsets and a preregistered interval width. | **0 GPU-h, under 1 CPU-h.** On synthetic six-class scores shaped like FP16 output, plant (i) a pure per-class offset that raises accuracy 0.10, and (ii) a question-dependent ordering gain of the same accuracy. Run both estimators, with FP16 as comparator and pairwise log-odds AUROC. Keep an endpoint only if it classifies both fixtures correctly at n = 175 and n = 500, and record its interval width. That width sets the equivalence bound for C-0024. |
| 3 | **C-0020 population and cost.** A uses archived verdict prompts only, at 0 GPU-h, and stops if scores are missing. B collects new scores on 500 train-split plus 175 × 4 verdict questions, at about 3.3 L40S-h. R17's review measured about 1.6 s per prompt for gold-only scoring, and the KIVI cache cannot batch-repeat, so B's about 2 s per six-label prompt is unverified. [OBS:context/codex_rounds/R17_review_by_codex.md:42] | **CPU Step 0:** check whether `save/rename` holds all six terminated scores. Then **time one complete six-label prompt per arm** on L40S under no_grad (under 0.1 GPU-h, and also the required smoke test). |
| 4 | **C-0021 adjudicators.** A wants two human readers but names neither who nor how many hours (R2). B uses Claude and Codex, which R2 says are not independent because both know the arm history. | **0 GPU-h.** Use two fresh model sessions given only the question, alias list and two answers, plus B's 20 seeded fixtures with ≥ 19/20 and κ ≥ 0.8 as a gate. The PI spot-checks only adjudicator disagreements (non-blocking). |
| 5 | **C-0021 budgets.** B treats 5.155 as informative and 5.762 as not. R1: reopening scorer ties means 37 does not bound the adjudicated discordances, and "+17" carries no interval without the two directional counts. | Adjudicate both budgets. Extract the directional discordant counts at 5.155 from archived outputs first (0 GPU-h, CPU minutes). |
| 6 | **C-0014 decision thresholds.** A gives none ("an identifiable range", per R2). B uses ≥ 200 fresh items per family, δ80 ≤ 1.0 / > 1.3, and false loss ≤ 0.10 / > 0.25. R1 calls B's blocking trigger fatal: under 100 items can still give a power curve, a family total can hide an empty task, intermediate outcomes are unclassified, and a common gain assumes equal baseline means. R2 says ≥ 200 will almost certainly fail on LongBench. | Resolved by merging the reviewers' fixes in the prereg below: coverage per task, a separate effect against each comparator, an intermediate class, and a PI checkpoint only if a gate change is proposed. B itself calls 1.0 and 1.3 planning references (the C-0003 oracle shortfall and the largest gap in C-0001), not feasibility bounds. |

## 4. Dropped

| Item (source) | Reason |
|---|---|
| "Hand–Till M is exactly invariant to per-class offsets" (B) | **Fatal (R1); mathematical error (R2).** Ranking by normalized p̂(a\|x) changes when a third class's logit shifts. R2's counterexample: logits (0,0,0) and (0,−5,5) reverse order after +10 on class b. [FACT:doi:10.1023/A:1010920819831] Replaced by pairwise AUROC on s_ab, which both reviews accept. |
| B's TREC known-answer checks (+1 nat, M unchanged; noise must lower M) | The first fails as defined (R2). +1 nat can leave every winner unchanged, and noise can raise an empirical ordering by chance (R1). Replaced by A's deterministic fixtures. |
| R defined as knapsack − `s0le` as the sole decisive endpoint (B) | **Fatal (R1):** it cannot identify an above-FP16 mechanism. R with FP16 as comparator survives as a candidate endpoint in Conflict 2. |
| "Pure offset: log-odds shift constant to numerical precision" as a reachable supporting outcome (A, row 1) | Unreachable (R2). Replaced by an equivalence bound on the ordering change, with width set by Conflict 2. |
| "TREC coarse ≈ 59–70 % of the HELMET deficit" (B) | Misread (R2). The source says "TREC coarse / fine explain ~59 % / 70 %" [OBS:context/PROJECT_recent.md:19]. A coarse-only result cannot attribute the combined share (R1). Re-derive per budget before any ledger use. |
| −6.06 vs −6.10 as a TREC score tolerance (B) | That comparison was `json_kv` at 4.548 (R1). Use a TREC-specific replay instead. |
| H-null → "weaken C-0008 / winner's curse" from P-main alone (B) | Non-replication on train-split prompts does not show a verdict-item winner's curse (R1, R2). Weaken C-0008 only if P-verdict also fails. |
| H21-A → "first-listed-gold log-prob is invalid for all later diagnoses" (B) | Overreach (R1, R2). It establishes a discrepancy for the measured cell only. |
| "Non-first-alias share high" as a prediction of H21-A (B) | Not implied by H21-A (R2). Kept as a descriptive count. |
| Blocking PI trigger at < 100 items per family (B) | **Fatal (R1).** It does not justify a gate change; replaced in the prereg. |

**Review note not adopted.** R2 wrote that B mis-attributed "175 / 152 unique hashes" to the R17 review. In fact `context/codex_rounds/R17_review_by_codex.md:21-22` lists 175 and 152 distinct prompts for TREC coarse and fine. The RAW1 entry at `context/PROJECT_recent.md:19` reports the same figures. B's attribution is supported. [OBS]

## 5. Ranked shortlist (S1 experiments)

| Rank | Experiment | Justification |
|---|---|---|
| 1 | **E: fresh-item inventory and joint §7 power audit** (C-0014; A + B) | 0 GPU-h. It sets the effect size any prospective trial must reach and prices the §8 uniform-sample branch (C-0011). It is preregistered below. |
| 2 | **TREC offset vs ordering** (C-0020; A + B) | It would explain the C-0008 anomaly (knapsack above FP16). It starts with CPU Step 0, the estimator simulation (Conflict 2) and a one-prompt timing; the GPU cap is 5 L40S-h, inside the 8 GPU-h limit. |
| 3 | **Blinded RAG adjudication** (C-0021; A + B) | 0 GPU-h, but RAG is a small share of the deficit and 5.762 is probably unresolvable. The adjudicator design (Conflict 4) must be fixed first. |

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0022","kind":"hypothesis","statement":"Fresh-item coverage limits the prospective §7 verdict: at least one task entering the 8-family macro has zero deduplicated (normalized query/source text), 16K-feasible items unexposed in every prior verdict, diagnostic and calibration run, so the macro cannot be formed on fresh items.","status":"hypothesized","evidence":[{"type":"log","ref":"context/PROJECT_recent.md"}],"parents":["C-0014"],"predictions":["LongBench tasks (reused at full size) show zero eligible fresh items unless LongBench-E or regeneration supplies non-overlapping ones."],"falsified_by":"The inventory finds at least one eligible fresh cluster in every macro task.","source":"both"}
{"op":"add","id":"C-0023","kind":"hypothesis","statement":"Paired variance limits the §7 verdict: at the available fresh n and the historical range of contrast-specific paired variances, the effect needed for 80% probability of passing the full rule (4 simultaneous target lower bounds > 0 vs knapsack and grid, no significant loss in the other 16 budget-comparator contrasts) exceeds 1.3 macro points, or P(>=1 significant loss | true tie) exceeds 0.25.","status":"hypothesized","evidence":[{"type":"log","ref":"knowledge/claims.jsonl"}],"parents":["C-0014","C-0001"],"predictions":["delta80 > 1.3 under the median historical arm variance."],"falsified_by":"delta80 <= 1.3 and P(false loss | tie) <= 0.25 under the median historical arm variance.","source":"both"}
{"op":"add","id":"C-0024","kind":"hypothesis","statement":"Per-class-pair constant log-odds offsets account for the knapsack's TREC-coarse accuracy gain over FP16: within each fixed map, the pairwise log-odds AUROC change (knapsack minus FP16) lies inside a preregistered equivalence bound while class frequencies shift.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2102.09690"},{"type":"log","ref":"context/codex_rounds/R17_review_by_codex.md"}],"parents":["C-0020","C-0008"],"predictions":["Offset-corrected (cross-fitted) accuracy of FP16 matches the knapsack's raw accuracy; class-indexed offsets explain more than name-indexed offsets across R17 maps."],"falsified_by":"A positive paired lower bound on the pairwise-AUROC improvement vs FP16 at 5.762 with the same direction at 5.155.","source":"both"}
{"op":"add","id":"C-0025","kind":"hypothesis","statement":"The knapsack's TREC-coarse gain over FP16 includes improved within-map, within-pair ordering of questions (discrimination), not only class-preference shifts.","status":"hypothesized","evidence":[{"type":"log","ref":"knowledge/claims.jsonl"}],"parents":["C-0020","C-0008","C-0013"],"predictions":["Pairwise log-odds AUROC, knapsack minus FP16, has a positive paired lower bound at 5.762, same direction at 5.155 and under renaming."],"falsified_by":"The AUROC change lies inside the equivalence bound at both targets on the verdict population.","source":"both"}
{"op":"add","id":"C-0026","kind":"hypothesis","statement":"Alias handling or incidental substring matches account for the knapsack's net RAG discordance over s0le (22 vs 15 at 5.762; about +2.1 pp at 5.155), so blinded entity-level adjudication removes or reverses it.","status":"hypothesized","evidence":[{"type":"log","ref":"context/codex_rounds/R18_review_by_codex.md"},{"type":"citation","ref":"arXiv:2109.05289"}],"parents":["C-0021"],"predictions":["Incidental or hedged matches are enriched among knapsack-only scorer wins."],"falsified_by":"The adjudicated paired difference keeps a positive lower bound robust to assigning unresolved cases either way.","source":"both"}
{"op":"update","id":"C-0014","status":"open","notes":"iter 2: competing answers registered as C-0022 (coverage) and C-0023 (variance); preregistered CPU audit (0 GPU-h) is the top S1 experiment. Thresholds 1.0 / 1.3 are planning references (C-0003 oracle shortfall, max |C-0001| gap), not feasibility bounds."}
{"op":"update","id":"C-0020","status":"open","notes":"iter 2: competing hypotheses C-0024 / C-0025. Primary comparator is FP16 (the C-0008 anomaly). Use pairwise log-odds AUROC on terminated labels, not probability-based Hand-Till M (not offset-invariant). Decisive endpoint unresolved between A's ordering test and B's offset-corrected ratio R: settle by a planted-effect simulation (0 GPU-h) before scoring. Step 0: check save/rename for all six terminated scores; time one prompt per arm before any GPU run (cap 5 L40S-h)."}
{"op":"update","id":"C-0021","status":"open","notes":"iter 2: competing hypothesis C-0026. Adjudicator choice unresolved (A: two human readers; B: Claude/Codex, not independent). Proposed: fresh model sessions blind to history plus 20 seeded fixtures (>=19/20, kappa>=0.8); PI checks disagreements. Extract directional discordant counts at 5.155 first. A surviving advantage establishes only an endpoint discrepancy for that cell."}
```

```refs-jsonl
{"id":"arXiv:2411.00640","title":"Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations"}
{"id":"arXiv:2102.09690","title":"Calibrate Before Use: Improving Few-Shot Performance of Language Models"}
{"id":"arXiv:2309.17249","title":"Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering"}
{"id":"arXiv:2305.19148","title":"Mitigating Label Biases for In-context Learning"}
{"id":"arXiv:2405.02743","title":"Beyond Performance: Quantifying and Mitigating Label Bias in LLMs"}
{"id":"arXiv:2405.00632","title":"When Quantization Affects Confidence of Large Language Models?"}
{"id":"arXiv:2109.05289","title":"What's in a Name? Answer Equivalence For Open-Domain Question Answering"}
{"id":"arXiv:2305.06984","title":"Evaluating Open-Domain Question Answering in the Era of Large Language Models"}
{"id":"arXiv:2407.09141","title":"Accuracy is Not All You Need"}
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
{"id":"doi:10.1023/A:1010920819831","title":"A Simple Generalisation of the Area Under the ROC Curve for Multiple Class Classification Problems"}
```

```matrix-csv
arXiv:2411.00640,"Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations","LM evaluation statistics","Eval items are draws from a larger population; CLT-based errors","Pairing and clustered standard errors reduce and correctly size variance; power planning","Statistical methodology","CLT error bars can understate uncertainty on small evals","Basis for the clustered paired power audit of C-0014"
arXiv:2309.17249,"Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering","ICL classification calibration","Contextual bias is approximately an additive per-class score shift","Averaging scores over a batch estimates and removes the class bias","Experiments on 10+ NLU tasks with PaLM 2 and CLIP","Bias that is not class-constant is not removed","Offset model for C-0024; source of log-likelihood offset fitting"
arXiv:2305.19148,"Mitigating Label Biases for In-context Learning","ICL text classification","Label biases include vanilla, context and domain-label bias","Domain-context calibration removes label bias","GPT-J / GPT-3 experiments","Gains concentrate where domain-label bias is strong","Documents FP label bias; no compression setting"
arXiv:2405.02743,"Beyond Performance: Quantifying and Mitigating Label Bias in LLMs","Label bias across 10 LLMs and 279 tasks","Bias needs direct metrics, not accuracy alone","Few-shot calibration lowers label bias","Large empirical evaluation","Calibration can hurt bias and performance in some cases","Separating bias from accuracy motivates offset vs ordering split"
arXiv:2405.00632,"When Quantization Affects Confidence of Large Language Models?","4-bit GPTQ quantization","FP confidence on true labels is a reference","Quantization lowers true-label confidence, mostly on items the FP model was unsure of","Empirical calibration study","Effect varies by model; no per-class offset analysis","Nearest neighbor to the C-0020 gap (confidence, not offset vs discrimination)"
arXiv:2109.05289,"What's in a Name? Answer Equivalence For Open-Domain Question Answering","Open-domain QA scoring","Gold annotations omit equivalent names","Expanded alias coverage changes measured correctness","QA evaluation with additional aliases","A valid entity answer may receive no credit","Motivates blinded adjudication including scorer ties (C-0021)"
arXiv:2305.06984,"Evaluating Open-Domain Question Answering in the Era of Large Language Models","Open-domain QA evaluation","Lexical matching approximates correctness","Lexical matching misjudges many semantically equivalent answers","Manual re-evaluation on NQ-open","Regex matching remains overly strict","Supports entity-level adjudication for C-0021 / C-0026"
arXiv:2308.14508,"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding","Long-context benchmark","Fixed item sets across 21 datasets","Benchmark definition (incl. LongBench-E length-balanced variant)","Benchmark paper","Reused items are exposed","Fresh-item inventory for C-0022"
doi:10.1023/A:1010920819831,"A Simple Generalisation of the Area Under the ROC Curve for Multiple Class Classification Problems","Multiclass AUC","Ranks a class's score across examples of two classes","Average of pairwise AUCs","Methodology paper","Probability-based version is not invariant to other-class logit shifts","Why C-0020 uses pairwise log-odds AUROC, not standard M"
```

~~~prereg
# Preregistration — E-TBD: Fresh-item inventory and joint §7 power audit

- Type: diagnostic
- Target claims: C-0014, C-0022, C-0023 (informs C-0011)
- Question (one sentence): Can the §7 prospective rule be evaluated on fresh items, and if so, what true target-budget gain gives it 80% probability of passing against both knapsack and grid, and how often does it declare a false loss under a true tie?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0022 item-limited | ≥1 macro task has 0 eligible fresh clusters → fresh macro undefined | every macro task has ≥1 eligible fresh cluster |
| C-0023 variance-limited | at available n, delta80 > 1.3 macro (median historical arm variance) OR P(≥1 sig. loss \| tie) > 0.25 | delta80 ≤ 1.3 and P(false loss \| tie) ≤ 0.25 |
| Adequate (complement of both) | delta80 ≤ 1.0 and P(false loss \| tie) ≤ 0.10 | either bound missed |

## Design
- Manipulated variable: none for the audit. The simulated true effect δ ∈ {0, 0.5, 1.0, 1.5, 2.0} macro points is applied **separately against each comparator** (knapsack, grid) at 5.155 and 5.762, so equal baseline means are not assumed. The true effect is 0 against each comparator at the other 8 budgets.
- Inventory (per task, not per family):
  - Normalize query and source text (lowercase, whitespace, punctuation), then hash.
  - Exclude anything exposed in m_helmet200_a100, HELMET-50 runs, m_lb16k_a100, the R17 rename run, every diagnostic probe manifest, and the calibration sets (RULER, LBE).
  - Check overlap of LongBench vs LongBench-E. Keep only items that fit 16K.
  - Mark tasks as regenerable (e.g. json_kv, new seeds) or fixed.
  - Report eligible, exposed and unresolved counts per task.
  - Fresh answers stay sealed. Only source text and metadata are read.
- Variance inputs:
  - Item-level paired differences at all 10 budgets between each knapsack-independent arm (s0le, rjsd, sgap, genome, cpf) and the knapsack, and between each such arm and the grid. Macro weights stay fixed.
  - A contrast is disqualified as a variance source if its prompt hashes or scoring conventions mismatch; the disqualification is reported.
  - HELMET-50-only arms contribute per-item SDs, rescaled to n.
- Resampling:
  - Task–prompt clusters, with every arm, budget and comparator carried together.
  - TREC coarse and fine queries that share text are resampled as one cluster.
  - Simulated new-pick outcomes are historical arm-minus-comparator item differences, re-centred to the scenario mean, using each arm's variance in turn (min / median / max across arms).
- Decision statistics:
  - Target contrasts: 4 simultaneous two-sided 95% intervals (Bonferroni, 98.75% each); pass requires all 4 lower bounds > 0.
  - Loss tests at the 16 other budget-comparator contrasts: primary is a per-contrast 95% interval with upper bound < 0, the literal §7 reading; sensitivity is Holm across the 16.
  - The PI may restate this convention; that is non-blocking unless it changes the §7 gate.
- Controlled variables: macro weights, budgets, hardware (A100 verdicts only), and the actual measured memory of each comparator arm. [OBS:context/codex_rounds/R13_review_by_codex.md] (synthesizer note): grid arms were recorded at 5.17968 / 5.78612 GiB, above the nominal caps. Flag this in the output.
- Strongest simple baseline: independence-assumption paired-normal power using C-0001's standard errors (about 0.38 / 0.35).
- Model / data: stored item-level verdict outputs, HELMET and LongBench(-E) source files. CPU only.
- Seeds: 3 bootstrap seeds (2000 resamples each); all three must give the same outcome class.
- Known-answer / sanity tests:
  1. Reproduce C-0001's four knapsack − s0le intervals within ±0.05.
  2. Plant a synthetic arm: knapsack outputs with random wrong items flipped to correct to give +1.0 macro. Simulated power must be within 0.05 of analytic paired-normal power.
  3. Seed 20 known-used items into the candidate list; all 20 must be flagged.
  4. Re-insert one exposed item under a different split ID; it must count 0 fresh.
  5. An arm against itself must give 0 difference on every resample.

## Metrics
- Primary:
  - eligible fresh clusters per task;
  - delta80, the δ with P(pass full §7 rule) = 0.80, at the available fresh n under min / median / max arm variance;
  - P(≥ 1 significant loss in 16 contrasts | δ = 0).
- Secondary:
  - per-task and per-family paired SD for each arm vs knapsack and vs grid;
  - correlation of paired differences across budgets;
  - independence baseline vs cluster-bootstrap power;
  - count of disqualified historical contrasts.

## Decision rule (outcome → next action)
Outcome classes are mutually exclusive and evaluated in order.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| O-B: some macro task has 0 eligible fresh clusters | Fresh §7 macro undefined as specified | C-0022 → observed-consistent note; C-0014 answered (add observation) | Blocking PI checkpoint **only if** a §7 or verdict-design change is proposed; otherwise S2 |
| O-C: delta80 > 1.3 (median variance) or P(false loss \| tie) > 0.25 | §7 test under-resolved at available n | C-0023 noted as consistent; C-0014 answered | S2. PI checkpoint only if a gate change is proposed |
| O-A: delta80 ≤ 1.0 and P(false loss \| tie) ≤ 0.10 | §7 trial resolvable for effects near the oracle shortfall | C-0022, C-0023 noted as inconsistent; C-0014 answered | S2/S3 with quantified trial size |
| O-M: anything else | Intermediate precision | C-0014 answered with delta80 and false-loss rate | S2 |
| Sensitivity flag: delta80 crosses 1.0 between min and max arm variance | Answer depends on the future pick's variance | Note on C-0014 | Carry the range into S2 |
| Any known-answer check fails | Pipeline invalid | No claim change | Fix and rerun (new E-id if the design changes) |

C-0022 and C-0023 cannot become supported or refuted until this experiment's audit passes.

## Budget
- Max GPU-hours: 0 (CPU ≤ 2 h on cpu-max10 via sbatch; no login-node work)
- Max wall-clock: 1 day

## Pseudocode
```
inv = {}
for task in MACRO_TASKS:
    src = load_source_items(task, include_longbench_e=True)
    src = [x for x in src if fits_16k(x)]
    exposed = union(hashes(manifest) for manifest in ALL_PRIOR_RUNS + CALIB_SETS)
    inv[task] = classify(src, key=norm_hash, exposed=exposed)  # eligible/exposed/unresolved, regenerable flag
assert known_used_20_all_flagged(inv) and reinserted_item_counts_zero(inv)

D = {}  # item-level paired differences
for arm in [s0le, rjsd, sgap, genome, cpf]:
    for comp in [knapsack, grid]:
        for b in BUDGETS:
            if prompt_hash_or_scoring_mismatch(arm, comp, b): log_disqualified(arm, comp, b); continue
            D[arm, comp, b] = per_item_diff(arm, comp, b)
assert reproduce_C0001(D, tol=0.05) and self_diff_zero()

clusters = build_clusters(task_prompt, merge_shared_trec_text=True)
for seed in [0, 1, 2]:
    for var_level in [min, median, max]:
        for delta in [0, 0.5, 1.0, 1.5, 2.0]:
            passes = []
            for r in range(2000):
                s = cluster_resample(clusters, n=inv_eligible_n, seed=seed)
                sim = {(c, b): recentre(D[var_level_arm, c, b][s], mean=delta if b in TARGETS else 0)
                       for c in COMPARATORS for b in BUDGETS}
                tgt_ok = all(lower_bound(sim[c, b], level=0.9875) > 0 for c in COMPARATORS for b in TARGETS)
                loss = any(upper_bound(sim[c, b], level=0.95) < 0 for c in COMPARATORS for b in OTHERS)
                passes.append(tgt_ok and not loss)
            power[seed, var_level, delta] = mean(passes)
    false_loss[seed] = P(loss | delta = 0)
delta80 = interpolate(power, 0.80)
assert planted_plus1_power_within(0.05) and same_outcome_class_across_seeds()
report(inv, delta80, false_loss, holm_sensitivity, rho_across_budgets, comparator_memory_flags)
```
~~~