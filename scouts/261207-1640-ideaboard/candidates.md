# Candidates (idea board: untested engine-era hypotheses, gated once at the kit move 12-07)

## K1
- question: Shared item failures among five archived independent Qwen3 configurations leave an eight-family deficit against knapsack even under item-wise hindsight selection.
- predictions: ['The native-score item-wise oracle leaves a positive knapsack-minus-oracle gap in macro points at both 5.155 and 5.762 GiB.']
- falsified_by: An item-wise oracle that closes the full paired gap at both targets rules out shared failures as a sufficient explanation of both archived deficits.
- notes: 

## K2
- question: In one logged Qwen3-8B joint weight, key/value cache and pruning search, evaluating 25 proposals chosen by cap-feasible allocation coverage recovers more of the full 50-proposal batch's available calibration-score gain than the best equal-count ordering policy, including a historical nearest-neighbor score ranker.
- predictions: ['On the validated archive, the lower leave-one-round-out advantage over the strongest equal-count rival is at least 10 percentage points of available gain overall, over rounds 100–200 pooled, and over rounds 100–200 at each of 5.155 and 5.762 GiB.']
- falsified_by: On a valid and informative replay, the upper leave-one-round-out bound on the pooled recovery advantage of cap-feasible allocation coverage over the strongest equal-count rival is at most zero percentage points.
- notes: 

## K3
- question: At 5.155 and 5.762 GiB on Qwen3-8B 16K, json_kv's weighted contribution to the knapsack-minus-s0le eight-family macro difference is too small to explain a material share of the knapsack advantage, so retrieval-failure mechanisms do not explain the target-budget wins.
- predictions: ["At each of 5.155 and 5.762 GiB, the upper bound of the paired 95% interval of json_kv's weighted contribution to the knapsack-minus-s0le eight-family macro difference lies below a practical-importance threshold fixed in the preregistration before the archived outputs are read."]
- falsified_by: At either 5.155 or 5.762 GiB, the lower bound of the paired 95% interval of json_kv's weighted contribution to the knapsack-minus-s0le macro difference exceeds the preregistered practical-importance threshold.
- notes: Iter 50 D: nothing new to run. The audited E-0010 contributions (-0.125 and -0.0625 macro points) already exist; a threshold fixed now would be post hoc, so the reviewer should judge the claim at the next gate, e.g. against 25% of the macro gap (0.22 and 0.27 points).

## K4
- question: On Qwen3-8B 16K key-value retrieval, compression weakens access to some context positions more in one intact configuration than in the other, so a record in a favored slot captures queries for other keys and produces that configuration's excess retrieval errors.
- predictions: ["In a synthetic two-record probe with independently crossed payload and position exchanges, moving intact records changes which key's payload is returned while the favored slot stays the same, and the knapsack-minus-s0le difference in slot preference recurs on freshly drawn key pairs.", 'Under counterbalanced positions, the excess error rate of the worse configuration changes with record-to-query distance, and the error does not depend on key edit distance when position and payload are held fixed.']
- falsified_by: In the crossed probe the favored key stays the same when whole records are moved and the paired 95% interval of the between-configuration slot-preference difference is narrow and centred near zero, or under counterbalanced positions the excess error rate is flat in record-to-query distance within the paired interval.
- notes: 

## K5
- question: The knapsack's archived advantage at 5.155 and 5.762 GiB partly reflects memory miscounting, where a configuration's reported bytes differ from bytes recomputed with one formula covering weights, scales, zero points, KV codes and pruning masks.
- predictions: ['For at least one compared configuration at 5.155 or 5.762 GiB, the absolute difference between reported and independently recomputed bytes exceeds 0.5% of the budget and either makes the configuration infeasible (memory > b) or reverses which arm uses more memory in the knapsack-versus-s0le comparison.']
- falsified_by: For every archived configuration at both target budgets, reported and independently recomputed bytes agree within 0.5% of the budget and no eligibility status or baseline memory ordering changes.
- notes: Iter-30 S3 synthesis: priors differ (candidate A low, candidate B low-to-medium). The registered falsifier needs agreement within 0.5% of budget for every archived configuration at both targets, unchanged eligibility, and preserved knapsack-versus-s0le memory ordering; a small discrepancy can still 

## K6
- question: Weight, cache or pruning error makes two distinct keys indistinguishable, so queries for either key retrieve the same physical record (a key occurrence at a fixed context position).
- predictions: ["In synthetic two-key records with exchanged payloads, shared-prefix payloads and counterbalanced positions, excess errors of the worse arm return the other record's payload and follow the physical record after payload exchange."]
- falsified_by: After payload exchange with counterbalanced positions, wrong answers follow the payload or position rather than the record, or the paired collision excess has an upper bound near zero.
- notes: Iter 82 A: E-0022 observational row: only 93 of 1,602 failed json_kv outputs (5.8%) of band-uniform draws equal another record's value, below the preregistered 10% line that speaks against record collision as the main failure mode for these configurations; status unchanged because no payload-exchang

## K7
- question: In the deployed ThinK+KIVI fake-quant path (mask, Hadamard-rotate, per-channel quantize, un-rotate, mask), the second mask deletes the rotated quantization noise on pruned key channels, so at 2-bit keys a frozen moderate prune depth lowers decode-time attention-output error, while at 4-bit keys it does not and with the final mask disabled the 2-bit gain disappears.
- predictions: ['With FP V and s0le-5.155 weights on 16 gov_report documents at 8K context, one prune depth per layer chosen at 2 bits on documents 0-7 gives, on documents 8-15, at least 12 of 36 layers with 2-bit error at most 0.90 times the p=0 error, no improvement at 4 bits, and no 10% improvement when the final mask is disabled.']
- falsified_by: Three or fewer of 36 layers meet the strict criterion (2-bit gain of at least 10%, no 4-bit gain, gain lost with the final mask off).
- notes: Iter 104 (T18 P, after gate): re-preregistered as a frozen common-byte-cap comparison of a joint bit-and-depth choice against a depth-from-4-bit policy, with the final mask on versus off as the mechanism test; the strict-layer count is secondary. Reasoning only.

## K8
- question: An inferred demonstration exposure incorrectly excludes at least one genuinely fresh cluster from a provisionally exhausted task.
- predictions: ['At least one excluded cluster has an original prompt contradicting the inferred exposure and no other exposure after a complete trace.']
- falsified_by: Direct exposure witnesses for every excluded cluster in a task falsify the inventory-error explanation for that task.
- notes: Iter-4: tested per task. One PopQA cluster certified fresh (exact-hash witness that its inferred demonstration was never run, plus full clearance) supports C-0029 regardless of the exhaustion test; witnessed exposure of all three PopQA clusters rejects it for PopQA only, not globally. C-0029 and C-0

## K9
- question: On Qwen3-8B 4,096-token gov_report prose, the knapsack-minus-s0le difference in hidden-state error energy projected onto each position's own five answer-minus-competitor unembedding directions has the same sign as the difference in total hidden-state error energy at each of 4.548, 5.155, 5.357 and 5.762 GiB, so the projection carries no ranking information beyond total error.
- predictions: ['Projected and total energy knapsack-minus-s0le point estimates share sign at all four budgets on held-out documents.']
- falsified_by: At any budget the paired document-bootstrap 95% intervals for projected and total differences both exclude zero with opposite signs.
- notes: 

## K10
- question: On Qwen3-8B at 16K tokens, memory-matched allocations that keep most weight layers at 2 bits at the 5.155 GiB cap answer fewer than 15 percent or more than 85 percent of UUID key-value lookups correctly with one gold copy, so exact-match accuracy cannot resolve a ranking interaction there.
- predictions: ['In a 30-item pilot with one gold copy, at least one of the weight-lean and cache-lean allocations at 5.155 GiB has mean exact match below 0.15 or above 0.85.']
- falsified_by: Both allocations at 5.155 GiB have mean single-copy exact match between 0.15 and 0.85 on the 30-item pilot.
- notes: 

## K11
- question: On Qwen3-8B 16K key-value retrieval, the worse compressed configuration selects the correct record and emits its record-identifying token but then corrupts the multi-token copy of the value, producing near-miss answers with a wrong suffix.
- predictions: ['In a synthetic probe with exchanged payloads, the excess failures follow the difficult payload across keys and positions, the generated answer contains the correct identifying token followed by an incorrect suffix, and the correct suffix token loses logit support relative to the strongest alternative when both configurations are given the same correct prefix.', "In archived json_kv generations, the excess wrong answers of the worse configuration share a correct prefix with the gold payload and are closer in edit distance to the gold payload than to any other record's payload."]
- falsified_by: The worse configuration consistently emits the rival record's entire value with its first error at the record-identifying token and shows no conditional suffix logit deficit after a correct prefix, or its excess wrong answers are no closer to the gold payload than to other records' payloads.
- notes: Iter 82 A: E-0022 observational row met: 70.3% of 1,602 failed json_kv outputs of band-uniform draws are near-miss copies of the gold value; no payload-exchange test, so status unchanged.

## K12
- question: Changing the activation-aware weight quantization calibration sample for otherwise fixed procedures can reverse the archived knapsack advantage over the prose-search configuration.
- predictions: ['Across three matched draws per target, the paired gap has a standard deviation of at least 0.7 macro points and changes sign at one or both targets.']
- falsified_by: Across three draws at each target, standard deviations below 0.3 macro points with stable signs at both targets count against draw sensitivity of the proposed size.
- notes: Iteration 8 synthesis registered a crossed experiment: both unchanged allocations (knapsack and s0le) at 5.155 and 5.762 GiB, three matched AWQ calibration draws, full HELMET-200 plus LongBench-16K verdict, with a joint question-cluster bootstrap. A log-probability gate was rejected because mean gol

## K13
- question: R16-H1 answer-name preference: s0le's extra ICL errors follow the label STRING rather than the class. Prediction: s0le - knapsack same-string incidence > 0 at 5.762. Falsified by: errors follow the class (same-class persistence) with no same-string excess. (Interim R17 evidence points to falsification.)
- predictions: []
- falsified_by: 
- notes: imported from the pre-loop record (PROJECT.md / twin/codex) on 2026-12-02 | 12-02 R17 full result: same-string excess s0le-knapsack +0.0001 [-0.0023,+0.0027] at 5.762 (needed > 0), same-class +0.021 [+0.005,+0.037] -> falsified by its registered rule; to be refuted once the loop audits E-R17 (out/ac

## K14
- question: At fixed search budget, seed variation selects materially different Qwen3 allocations with indistinguishable prose-fidelity scores and different benchmark performance.
- predictions: ['Across three new full-budget seeds, target picks remain within measured prose-score repeatability of the archive, move more than 0.3 within-budget allocation standard deviations from the archived pick, and span at least 1 macro point in verdict score.']
- falsified_by: Convergence to the same allocations or a between-seed score range below 0.4 macro points defeats the proposed non-convergence signature.
- notes: The audited feasibility replay ended before final selection at either 5.155 or 5.762 GiB, leaving prose repeatability, allocation distance and benchmark spread unmeasured. Because two saved attempts with the same seed proposed different first-round batches, one with incomplete job provenance, a futu

## K15
- question: Alias handling or incidental substring matches produced the archived knapsack RAG advantage.
- predictions: ['Documented directional scorer corrections remove or reverse the net difference: point estimate <= 0 and upper bound below the archived scorer net under both ambiguity assignments.']
- falsified_by: Adjudicated lower bound > 0 under both ambiguity assignments.
- notes: 

## K16
- question: The TREC coarse gain arises from question-dependent log-odds changes that preserve within-pair ordering (neither a pure offset nor improved discrimination).
- predictions: ['AUROC change within +/-0.02 while kappa_q exceeds 0.10 above the measured re-score noise floor.']
- falsified_by: kappa_q upper bound <= 0.10, or a resolved AUROC change outside the margin.
- notes: Iter-6 synthesis (thread T02): C-0026 (order-preserving, question-dependent log-odds changes explain the TREC coarse gain) is consistent only if the average AUROC change is practically equivalent (90% interval inside +/-0.02), the reversal fraction (corrected plus spoiled cross-class comparisons) do

## K17
- question: Compression allocation improves within-pair question ordering (class discrimination) on TREC coarse relative to FP16.
- predictions: ['Positive lower bound on the pairwise log-odds AUROC change, knapsack minus FP16, at 5.762 on P-verdict, with the same direction at 5.155 and under renaming.']
- falsified_by: The AUROC change has an upper bound at or below zero, or lies within the +/-0.02 equivalence margin.
- notes: Iter-6 synthesis (thread T02): C-0025 (compression improves within-pair question ordering on TREC coarse vs FP16) is tested by a six-class terminated-label scoring of the 175 archived TREC coarse questions x 4 R17 label maps on L40S, contrasting the knapsack with FP16 pass 1 at 5.762 GiB (primary) a

## K18
- question: Paired variance and dependence limit the joint verdict: with full fresh coverage, the margin over the stronger baseline at both targets needed for 80% joint section-7 power (delta80) exceeds 1.3 macro points or is censored above 3.0, or the probability of at least one significant non-target loss when the pick ties the stronger baseline exceeds 0.25.
- predictions: ['delta80 > 1.3 (or censored) for the median variance-source arm, or false-loss probability > 0.25.']
- falsified_by: delta80 <= 1.0 for every variance-source arm and false-loss probability <= 0.10 under the primary gap scenario.
- notes: E-0004 shows question-level dependence inflates paired macro variance by at most about 8% at the target budgets on the historical panel (query/row variance ratio 1.08 at 5.155, 0.99 at 5.762 GiB); any power limit must come from per-item variance and fresh-item counts rather than clustering.

## K19
- question: Benchmark damage from compression is a hinge function of precision in a few specific modules, and J-selected configurations violate thresholds that the knapsack respects.
- predictions: ["Thresholds fitted only on independently generated benchmark-free calibration data explain held-out calibration damage better than a linear model in mean W, K and V bits, and the selector's choice is locked before any fresh verdict."]
- falsified_by: A piecewise model with at most three module thresholds does not beat the linear model on held-out calibration configurations, or J-selected arms satisfy every fitted threshold.
- notes: 

## K20
- question: At a given target budget, more knapsack generations than s0le generations assert the correct RAG entity under blinded entity-level adjudication including scorer ties.
- predictions: ['Exact paired-interval lower bound > 0 under both ambiguity assignments at that budget.']
- falsified_by: Point estimate <= 0 with upper bound below the archived scorer net under both ambiguity assignments.
- notes: 

## K21
- question: Among independent intact configurations at equal memory, lower attention-key precision predicts greater loss in long-context retrieval.
- predictions: ['At both targets mean key bits have a positive retrieval-score slope and predict scores better than mean weight bits, and the lower-key-precision arms lose more recall from 16K to 32K.']
- falsified_by: With adequate within-budget key-bit variation, resolved opposite slope signs at the two targets contradict the proposed common direction.
- notes: Iteration 10 S1: the top diagnostic compares, on memory-matched intact configurations at 5.155 and 5.762 GiB, how well mean key-cache bits and mean weight bits predict json_kv exact-match accuracy, using leave-one-configuration-out error. Weight precision winning that comparison counts as evidence a
