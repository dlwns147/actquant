# Synthesis — Iteration 30, Stage S3 (competing hypotheses): C-0037 (memory miscounting) and C-0043 (compressed keys collide in retrieval)

## Summary
This iteration asked two questions about Qwen3-8B at a 16K-token context. First, did the compared configurations really qualify for the same memory limit (C-0037)? Second, why does a compressed model asked for one key's value sometimes return the wrong text on `json_kv`, a synthetic key–value retrieval task (C-0043)? Both candidates proposed byte miscounting, key collision, position-dependent access, payload-copy corruption and, in one candidate, an obsolete-value mechanism. Candidate B added a "boring" hypothesis: retrieval may contribute little at the two target budgets, because no `json_kv` effect survived taskwise Holm correction there [OBS:context/LEDGER.md]. Every hypothesis remains reasoning only; nothing has been tested. The two reviewers disagree on which measurement is most informative, and a cheap check of the archived task can settle that.

This version fixes every issue the faithfulness checker raised: the full C-0037 falsifier, a narrower scope for the crossed probe, the restored edit-distance prediction, the C-0043 falsifier, the corrected discrimination table, Candidate A's ranking stated accurately, the new-claim count, and stand-alone PI-facing text.

### What needs explaining
- **Target-budget wins.** On the enlarged verdict, knapsack minus `s0le` (the project's prose-fidelity search pick) on the eight-family macro score is +0.87 [+0.11, +1.60] at 5.155 GiB and +1.06 [+0.38, +1.75] at 5.762 GiB (paired 95% CI; one archived pick per arm, with no independent search-seed replication given) [OBS:CHARTER.md].
- **Trade at 4.548 GiB.** At 4.548 GiB the knapsack gained 19.0 points on `json_kv` but lost 10.1 on qasper and about 5 on code. Its macro was −1.31 [−2.62, +0.04] [OBS:context/LEDGER.md].
- **Which tasks drive the targets.** Only `trec_fine` (+7.9) survived taskwise Holm correction at 5.155 GiB. At 5.762 GiB only `trec_coarse` (+9.7), `samsum` (+1.9) and `multi_news` (+0.8) did. Here TREC means question-type classification [OBS:context/LEDGER.md].
- **Consequence.** The retrieval failure motivates a mechanism test. It cannot by itself explain the target-budget wins [INFER].

---

## 1. Convergent (both candidates; agreement is not evidence)

1. **Memory miscounting (C-0037) is a necessary boring check that needs no GPU.**
   - **Mechanism.** Storage for quantization scales, zero points, KV-cache group overhead or ThinK pruning masks and indices may be left out of the reported bytes. One configuration would then have more usable capacity at a nominally equal budget [SPEC].
   - **Registered prediction.** For at least one compared configuration at 5.155 or 5.762 GiB, reported and recomputed bytes differ by more than 0.5% of the budget, **and** this either makes the configuration infeasible (memory > b) or reverses which arm uses more memory [OBS:knowledge/claims.jsonl].
   - **Registered falsifier.** For **every** archived configuration at **both** target budgets, reported and recomputed bytes agree within 0.5% of the budget, **and** no eligibility status changes, **and** the knapsack-versus-`s0le` memory ordering is preserved [OBS:knowledge/claims.jsonl].
   - **Outcomes in between.** A small discrepancy can still cross an eligibility boundary. A reversed ordering with both arms still eligible would show an accounting discrepancy but leave its effect on the score unknown [INFER].
   - **Nearest check.** E-0010 (the archive byte recount and panel re-score) is listed as *running* in the run state and has no analyzed result [OBS:STATE.yaml].

2. **Key collision (C-0043) is a live mechanism, but not the only one that produces wrong-record-looking answers.** Both candidates note that the archived `json_kv` failures are described as "suffix copy errors" [OBS:CHARTER.md]. If two payloads share a prefix, a wrong-record answer looks exactly like a late copying error. So the location of the first token that **identifies the record** decides the reading [INFER].

3. **Position-dependent access is a distinct rival.**
   - **Mechanism.** Compression weakens access to some context locations, so a record in a favored slot captures queries for other keys [SPEC].
   - **Support.** Published retrieval experiments show that moving relevant information within a long context changes key–value retrieval accuracy [FACT:arXiv:2307.03172].
   - **Nearest project attempt.** G-0128 (length laws, RoPE checks, pruning position) studied length and pruning position. It did not study the two intact arms' response to moving the *same* records [OBS:knowledge/graveyard.jsonl].

4. **Payload-copy corruption is a distinct rival.**
   - **Mechanism.** The correct record is found, but the multi-token copy of its value is corrupted after the identifying token [SPEC].
   - **Support.** It is the closest match to the documented "suffix copy error" failure type [OBS:CHARTER.md] [INFER].

5. **Prior selector attempts do not decide the mechanism.** Earlier synthetic retrieval metrics were closed as selectors: G-0065 (KVR, macro 0.58 vs J 0.72), G-0073 (AFR, top-key routing flips) and G-0083 (EVR, expected retrieval flips) [OBS:knowledge/graveyard.jsonl]. That limits their usefulness as selection scores. It says nothing about whether collision is the failure mechanism in these two arms [INFER]. The hypotheses here are diagnostics on intact configurations, which the charter allows, so no `revive_if` condition is needed.

## 2. Divergent (one candidate only; survived review)

**Candidate A**
- **A1 — Crossed payload × position design.** Use fresh synthetic two-record prompts and exchange payloads and positions independently. Query both keys in every arrangement. Payloads share a prefix but have distinct identifying tokens and distinct multi-token suffixes. Score each answer as exact target, exact rival, identifiable-but-corrupted, or other [OBS:candidates/A.md]. Both reviewers want this kept. The **joint-event counting rule** requested by one reviewer is added: for each base pair and arrangement, record whether querying *either* key yields the *same* record's complete payload (one of the two responses is correct by construction), and compare that joint-event frequency between configurations [INFER].
  - **Scope.** This probe discriminates **key collision, position preference and copy corruption** only. It cannot test the obsolete-value hypothesis (C-0044): exchanging the payloads of two *distinct* keys creates no obsolete value. That test needs several updates to the same key, a rule for which value is current, and a reversal of update order [INFER].
- **A2 — Logit readings on a common correct prefix.** Record the target-minus-rival logit difference at the first distinguishing token. After the correct identifying token, record the correct suffix token's logit relative to the strongest alternative, with both arms given the same correct prefix [OBS:candidates/A.md].
- **A3 — Unit of inference.** Uncertainty is computed over independently drawn **base record pairs**. Both queries and all rearrangements of one pair are repeated measures [OBS:candidates/A.md].
- **A4 — Collision falsifier as A wrote it.** A reproducible preference that stays at the old position or follows the old payload falsifies the record-specific account. One reviewer asked that the **registered** C-0043 falsifier be kept as well: "After payload exchange with counterbalanced positions, wrong answers follow the payload or position rather than the record, **or the paired collision excess has an upper bound near zero**" [OBS:knowledge/claims.jsonl]. A tight upper bound on the between-configuration excess of collisions rules collision out as the explanation of the excess errors, even when neither position nor payload shows a stable preference [INFER].
- **A5 — Copy-corruption falsifier.** If the worse arm consistently emits the rival's *entire* value, with the first error at the identifying token and no later conditional suffix deficit, copy corruption does not explain those errors [OBS:candidates/A.md].

**Candidate B**
- **B1 — Boring hypothesis: retrieval contributes little at the targets (new claim C-0056).** This is backed by the Holm survivors listed above [OBS:context/LEDGER.md].
  - One reviewer judged B's original test fatal: "the paired CI of the `json_kv` contribution covers zero". A wide interval can cover both zero and a contribution that matters [INFER].
  - The claim is restated as a **bound against a practical-importance threshold** fixed in the preregistration before the archive is read. Neither candidate proposed a numeric threshold, so none is given here.
- **B2 — Edit-distance prediction for collision (restored).** If collision is the mechanism, the error rate rises as the edit distance between the two keys falls [OBS:candidates/B.md].
  - One reviewer noted that the archived `json_kv` keys may not vary in similarity. That is a feasibility question for the *archive*. It does not refute the prediction [OBS:reviews/R2.md].
  - The prediction is testable in a **synthetic key-similarity sweep that holds position and payload fixed**. Position preference and copy corruption predict no dependence on key similarity [INFER].
- **B3 — Paired archive tally (descriptive).** Where prompts and generations can be joined, count for both arms on the same items at all four budgets:
  - exact other-record payloads;
  - near-misses of the gold payload with a correct prefix;
  - superseded values;
  - "unanswerable" outputs;
  - record-to-query distance.

  The cost is 0 GPU-hours [OBS:candidates/B.md]. It measures **how often** each error type occurs. It establishes no cause (see Conflicts) [INFER].
- **B4 — Obsolete-value hypothesis (C-0044).** If addressing is correct but the recency signal is weakened, the model returns the superseded value of an updated key. Reversing update order should move the error to the other payload [OBS:candidates/B.md]. B says there is no evidence yet, because the `json_kv` generator may contain no repeated keys. The cheapest check is to grep the stored prompts [OBS:candidates/B.md]. Prior: low.
- **B5 — Per-position teacher-forced gold-span log-prob.** Copy corruption predicts decay concentrated at late span positions. Position-dependent attenuation predicts a uniform drop that grows with distance. B estimates about 2 L40S GPU-hours, or 0 if the stored logit passes cover it (unmeasured estimate) [OBS:candidates/B.md].
- **B6 — Historical observations used as evidence.**
  - At 4.548 GiB, 69 of the 178 `json_kv` items **with a correct top-ranked first token** still failed in generation [OBS:context/LEDGER.md]. This supports inspecting later tokens. It shows correct record selection only if the first token distinguishes the records [INFER].
  - The knapsack's 60 of 178 bare "unanswerable" qasper outputs are a possibly related abstention signature [SPEC].
- **B7 — Memory-accounting history.**
  - The historical picker tolerated 0.5% overspend before the Nov 23 rule.
  - An attention hybrid overspent by 0.020 GiB at 4.548 GiB (G-0143).
  - Every historical 128K pick overspent [OBS:context/LEDGER.md] [OBS:knowledge/graveyard.jsonl] [OBS:CHARTER.md].
  - The stage-1 memory model fits with R² = 0.99998 (G-0118). One reviewer could not find this number; this synthesis checked it, and it is in G-0118 [OBS:knowledge/graveyard.jsonl].
  - Caveats: an over-budget pick documents an eligibility problem, not a reported-versus-recount discrepancy. The 128K overspends are at a different context length. The R² shows internal consistency, not agreement with an independent formula [INFER].
- **B8 — Cross-thread notes.** If C-0056 holds, the target-budget explanation belongs to the classification-decision threads:
  - T09 (whether compression corrects FP16 reference errors);
  - T10 (error in answer-discriminating directions).

  The teacher-forced passes for B5 should be shared with T10 instead of rerun [OBS:candidates/B.md].

## 3. Conflicts (not resolved here)

| # | Conflict | Cheapest resolving action | Cost |
|---|---|---|---|
| K1 | **Most discriminating measurement.** A ranks the crossed synthetic probe highest for discrimination and says its GPU cost is unknown until one complete prompt is timed. B ranks the archived error-type tally highest at 0 GPU-hours. One reviewer judged B's claim fatal: if one distractor occupies the favored slot throughout, its payload is equally consistent with collision and position preference. The other reviewer preferred B's ordering. | Check in the stored `json_kv` prompts whether key position, key similarity and payload already vary independently across items, and whether prompts and generations can be joined. If they do, part of the separation is possible from the archive. Separately, time one complete crossed-probe prompt on an L40S. | Archive check: CPU-only, no GPU. Timing: one smoke prompt; GPU cost unknown until measured. |
| K2 | **Prior on collision.** A: medium. B: low–medium, because the documented failure type points to copy corruption. | B3 tally of exact other-record payloads vs near-misses on the same items in both arms. | 0 GPU-hours |
| K3 | **Prior on copy corruption.** A: medium. B: medium–high, also citing G-0143 swap numbers (dropped as evidence, see §4). | Same B3 tally plus the conditional suffix logit (A2). | 0 GPU-hours for the tally; A2 needs the probe |
| K4 | **Prior on memory miscounting.** A: low for explaining the wins. B: low–medium. | E-0010 byte recount (running). | 0 GPU-hours |
| K5 | **Whether retrieval matters at the targets.** A raises it only in prose ("if retrieval contributes little at a target…"). B makes it a hypothesis (C-0056). | Paired bound on `json_kv`'s weighted contribution at each target against the preregistered threshold, from archived outputs. | 0 GPU-hours |

## 4. Dropped

- **B's reading of the G-0143 swap numbers as support for copy corruption.** G-0143 is a part swap of knapsack and `s0le` components on `json_kv` at 4.548 GiB. Its gold-span log-probs were V-only −5.92, `s0le` −6.06, knapsack −2.23, attention hybrid −1.74. Reason: a V-only swap barely differs from `s0le`, so the data does not single out the value path. The attention-hybrid gain fits addressing at least as well. The swap is also a forbidden why-ablation built from knapsack parts (charter §3) [OBS:reviews/R2.md] [OBS:knowledge/graveyard.jsonl].
- **B's claim that the archived error classification causally separates five mechanisms.** Fatal per one reviewer, because without independent variation, a distractor in a fixed slot is consistent with both collision and position preference. The tally is kept only as the descriptive measurement B3 [OBS:reviews/R1.md].
- **B's test "the contribution CI covers zero, so retrieval is irrelevant".** Fatal per one reviewer, because an interval covering zero can also cover a large contribution. It is replaced by the threshold bound in C-0056 [OBS:reviews/R1.md].
- **B's discrimination-table entries.** Two entries are removed. The first predicted a positive target-budget contribution for *every* retrieval mechanism. Both arms could show a mechanism equally often at a target even if it explains a difference elsewhere [OBS:reviews/R1.md]. The second predicted "indistinguishable error patterns at the targets" under C-0056. Different error types can offset in the weighted score, so only the bound on the paired contribution tests C-0056 [INFER].

## 5. Discrimination table

Each cell is the prediction of one mechanism acting alone. Several may coexist.

**Measurements**
- **M1:** independent byte recount (E-0010).
- **M2:** paired archive tally of error types (B3).
- **M3:** bound on `json_kv`'s weighted contribution at each target.
- **M4:** crossed payload × position synthetic probe with the joint-event rule (A1).
- **M5:** synthetic key-similarity sweep with position and payload fixed (B2).
- **M6:** logits on a common correct prefix (A2), or per-position gold-span log-prob (B5).
- **M7:** duplicate-key grep of stored prompts, then an update-order reversal probe (B4).

| Hypothesis | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---|---|---|---|---|---|---|
| C-0037 memory miscounting | Discrepancy > 0.5% of budget that changes eligibility or ordering | — | — | — | — | — | — |
| C-0043 key collision | No discrepancy needed | Excess errors include exact other-record payloads | — | Both queries return the same record's payload; the favored key travels with its record; joint-event excess > 0 | Error rate rises as key edit distance falls | Rival wins at the first distinguishing token | — |
| C-0054 position-dependent access | No discrepancy needed | Excess errors rise with record-to-query distance (descriptive) | — | The favored slot stays fixed; the favored key changes when another record occupies it; the between-arm slot effect recurs on fresh pairs | No dependence on similarity | The identifying-token preference reverses with the move | — |
| C-0055 copy corruption | No discrepancy needed | Near-misses of gold with a correct prefix | — | A malformed suffix follows the payload to its new key and position | No dependence on similarity | Correct identifying token emitted, then a suffix logit deficit; late-position decay | — |
| C-0044 obsolete value | No discrepancy needed | Superseded values (only if prompts contain repeated keys) | — | Not testable (no obsolete value exists) | — | — | Error follows whichever payload is obsolete; unchanged keys stay correct |
| C-0056 retrieval negligible at targets | — | — | Upper bound below the preregistered threshold at both targets | No target-budget prediction | — | — | — |

**Most discriminating measurement per GPU-hour.** The candidates disagree here (Conflict K1).
- **Candidate A** ranks M4 highest for discrimination, because one crossed measurement separates collision, position preference and copy corruption. A leaves its GPU cost unknown until one prompt is timed.
- **Candidate B** ranks M2 highest at 0 GPU-hours. One reviewer found that M2 cannot separate collision from position preference unless the archive already varies them independently.
- **Free measurements first.** M1 (running in E-0010), M3, M7's duplicate-key grep and K1's archive-structure check all cost 0 GPU-hours. M3 is the only test of C-0056, and M1 the only test of C-0037.

## 6. Ranked shortlist

1. **M3 + C-0056 (retrieval contribution bound at the targets), 0 GPU-hours.** This decides whether any retrieval mechanism can bear on the 5.155 and 5.762 GiB wins.
2. **M1 / E-0010 (byte recount, already running) for C-0037, 0 GPU-hours.** It is the only test of equal-memory eligibility, which every other comparison assumes.
3. **K1 archive-structure check + M2 tally + M7 grep, 0 GPU-hours, CPU only.** These describe error frequencies, resolve the measurement-ranking conflict, and decide whether C-0044 is even observable in the historical task.
4. **M4 crossed probe with the joint-event rule and M6 logits (C-0043, C-0054, C-0055).** It is the strongest causal discriminator among the three behavioral mechanisms. Its cost is unknown until one prompt is timed; B's unmeasured guess for a similar probe is 3–5 L40S GPU-hours. It is most valuable if M3 shows that retrieval is not negligible at a target, or to explain the 4.548 GiB trade.
5. **M5 key-similarity sweep (C-0043 edit-distance prediction).** It is a cheap add-on to M4 that isolates key similarity.
6. **C-0044 update-order probe.** Run it only if the grep finds repeated keys, or as a separate synthetic design. Its prior is low.

## 7. Knowledge updates

Three new claims (position-dependent access, payload-copy corruption, negligible target-budget retrieval contribution) and updates to three existing hypotheses (C-0037, C-0043, C-0044).

```claims-jsonl
{"op":"add","id":"C-0054","kind":"hypothesis","title":"Position-dependent access captures retrieval queries","statement":"On Qwen3-8B 16K key-value retrieval, compression weakens access to some context positions more in one intact configuration than in the other, so a record in a favored slot captures queries for other keys and produces that configuration's excess retrieval errors.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2307.03172"}],"parents":["C-0011","C-0006"],"predictions":["In a synthetic two-record probe with independently crossed payload and position exchanges, moving intact records changes which key's payload is returned while the favored slot stays the same, and the knapsack-minus-s0le difference in slot preference recurs on freshly drawn key pairs.","Under counterbalanced positions, the excess error rate of the worse configuration changes with record-to-query distance, and the error does not depend on key edit distance when position and payload are held fixed."],"falsified_by":"In the crossed probe the favored key stays the same when whole records are moved and the paired 95% interval of the between-configuration slot-preference difference is narrow and centred near zero, or under counterbalanced positions the excess error rate is flat in record-to-query distance within the paired interval.","source":"both"}
{"op":"add","id":"C-0055","kind":"hypothesis","title":"Payload copy corrupted after correct record","statement":"On Qwen3-8B 16K key-value retrieval, the worse compressed configuration selects the correct record and emits its record-identifying token but then corrupts the multi-token copy of the value, producing near-miss answers with a wrong suffix.","status":"hypothesized","evidence":[{"type":"log","ref":"context/LEDGER.md"}],"parents":["C-0011","C-0006"],"predictions":["In a synthetic probe with exchanged payloads, the excess failures follow the difficult payload across keys and positions, the generated answer contains the correct identifying token followed by an incorrect suffix, and the correct suffix token loses logit support relative to the strongest alternative when both configurations are given the same correct prefix.","In archived json_kv generations, the excess wrong answers of the worse configuration share a correct prefix with the gold payload and are closer in edit distance to the gold payload than to any other record's payload."],"falsified_by":"The worse configuration consistently emits the rival record's entire value with its first error at the record-identifying token and shows no conditional suffix logit deficit after a correct prefix, or its excess wrong answers are no closer to the gold payload than to other records' payloads.","source":"both"}
{"op":"add","id":"C-0056","kind":"hypothesis","title":"Retrieval contributes little at target budgets","statement":"At 5.155 and 5.762 GiB on Qwen3-8B 16K, json_kv's weighted contribution to the knapsack-minus-s0le eight-family macro difference is too small to explain a material share of the knapsack advantage, so retrieval-failure mechanisms do not explain the target-budget wins.","status":"hypothesized","evidence":[{"type":"log","ref":"context/LEDGER.md"}],"parents":["C-0011","C-0001"],"predictions":["At each of 5.155 and 5.762 GiB, the upper bound of the paired 95% interval of json_kv's weighted contribution to the knapsack-minus-s0le eight-family macro difference lies below a practical-importance threshold fixed in the preregistration before the archived outputs are read."],"falsified_by":"At either 5.155 or 5.762 GiB, the lower bound of the paired 95% interval of json_kv's weighted contribution to the knapsack-minus-s0le macro difference exceeds the preregistered practical-importance threshold.","source":"B"}
{"op":"update","id":"C-0037","status":"hypothesized","notes":"Iter-30 S3 synthesis: priors differ (candidate A low, candidate B low-to-medium). The registered falsifier needs agreement within 0.5% of budget for every archived configuration at both targets, unchanged eligibility, and preserved knapsack-versus-s0le memory ordering; a small discrepancy can still cross an eligibility boundary, and a reversed ordering with both arms eligible would show an accounting discrepancy with unknown effect on the score. Historical overspends (0.5% picker tolerance before Nov 23, a 0.020 GiB hybrid overspend at 4.548 GiB, all 128K picks) document eligibility problems, not reported-versus-recount discrepancies; the stage-1 memory model's R^2 of 0.99998 (G-0118) shows only internal consistency. The test is the running byte recount in E-0010, which has no analyzed result yet."}
{"op":"update","id":"C-0043","status":"hypothesized","notes":"Iter-30 S3 synthesis: the registered falsifier is unchanged, including that a tight upper bound on the between-configuration collision excess rules out collision even if neither position nor payload shows a stable preference. Counting rule for the crossed payload-by-position probe: for each independently drawn base record pair and arrangement, record whether querying either key yields the same record's complete payload, and compare that joint-event frequency between configurations with uncertainty over base pairs. Added prediction from candidate B: the collision error rate rises as key edit distance falls, tested in a synthetic similarity sweep with position and payload held fixed; whether archived json_kv keys vary in similarity is unchecked. Rivals with distinct predictions are C-0054 (position-dependent access) and C-0055 (payload-copy corruption). Prior selector attempts G-0065, G-0073 and G-0083 closed retrieval scores as selectors, not this mechanism."}
{"op":"update","id":"C-0044","status":"hypothesized","notes":"Iter-30 S3 synthesis: the crossed payload-by-position probe for C-0043 cannot test this claim because exchanging the payloads of two distinct keys creates no obsolete value; a test needs several updates to the same key, a rule identifying the current value, and a reversal of update order. Whether the archived json_kv prompts contain repeated keys is unknown; a zero-GPU grep of stored prompts decides whether obsolete-value errors are observable historically. Prior low (candidate B); one reviewer recommended parking until that grep confirms repeated keys exist."}
```

```refs-jsonl
{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts"}
```

```matrix-csv
arXiv:2307.03172,"Lost in the Middle: How Language Models Use Long Contexts","Multi-document QA and synthetic key-value retrieval with long contexts in uncompressed LLMs","Relevant information position varied while content held fixed","Retrieval accuracy depends on where relevant information sits in the context","Controlled experiments across positions and models","Not about compression; does not compare two compressed configurations of one model","Motivates position as a rival to key collision (C-0054); the compression-specific claim still needs a paired between-configuration test"
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0056
    key_solution: null
    why: "A free archive bound on json_kv's share of the target-budget gap decides whether any retrieval mechanism can explain the knapsack's wins at 5.155 and 5.762 GiB."
  - problem: C-0036
    key_hypothesis: null
    key_solution: null
    why: "The running archive re-score tells us whether the fresh six-task panel preserves the knapsack's archived advantage, which the prospective verdict depends on."
  - problem: C-0014
    key_hypothesis: C-0023
    key_solution: null
    why: "Paired variance sets the smallest advantage the prospective verdict can detect at both target budgets."
  - problem: C-0016
    key_hypothesis: C-0041
    key_solution: null
    why: "Whether compression gains come from items the 16-bit model gets wrong decides whether 16-bit-referenced metrics can ever rank the knapsack correctly."
  - problem: C-0015
    key_hypothesis: C-0032
    key_solution: null
    why: "If the calibration draw alone can flip the comparison, single-pick verdicts are unreliable."
  - problem: C-0020
    key_hypothesis: C-0025
    key_solution: null
    why: "It separates real class discrimination gains on TREC coarse question classification from a constant label preference."
  - problem: C-0021
    key_hypothesis: C-0027
    key_solution: null
    why: "Blinded entity adjudication decides whether the retrieval-augmented QA advantage is real or a scoring artifact."
  - problem: C-0035
    key_hypothesis: C-0034
    key_solution: null
    why: "Opposing key-bit and weight-bit pairs must exist before key precision can be tested as a predictor."
  - problem: C-0019
    key_hypothesis: null
    key_solution: null
    why: "Counting output failure types per task and budget is the descriptive base for every mechanism claim."
```

---

~~~brief
**What changed.** The json_kv retrieval failure (a synthetic task asking for the value stored under a key) now has four competing mechanisms: wrong record selected, favored context position, broken copying of the value, and returning an outdated value. There is also the possibility that retrieval barely matters at the two target memory budgets. Nothing was tested this iteration.
**Question.** Why does the knapsack baseline beat our search pick s0le on Qwen3-8B at a 16K-token context, at 5.155 and 5.762 gibibytes (GiB)? Specifically: is memory miscounted, and why does compression make the model return the wrong value?
**Result.** One model proposes a synthetic test that swaps values and positions independently, separating wrong record, position preference and copy corruption. The outdated-value idea needs its own test with repeated updates to one key. The other model notes that only TREC (question classification) and two summarization tasks, not json_kv, showed significant gains at the targets.
**Why we think so.** Reasoning only, plus one verified paper showing that retrieval accuracy depends on position in uncompressed models.
**What would prove it wrong.** Memory miscounting dies only if, at both target budgets, every archived configuration matches an independent byte recount within 0.5% of the budget, no configuration changes eligibility, and the two configurations keep their memory ordering. Retrieval stops mattering at the targets if json_kv's share of the gap is reliably below a threshold fixed in advance.
**Disagreements.** One model ranks the synthetic test highest for telling the mechanisms apart (cost unknown until one prompt is timed). The other prefers a free tally of archived errors, which a reviewer judged unable to separate wrong record from position.
**Next.** Free archive checks: json_kv's share of the gap, the running memory recount, an error tally and a repeated-key search. Then time one synthetic prompt on an L40S GPU (graphics processing unit).
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview
## Problem
We want one benchmark-free procedure that allocates weight precision, key/value cache precision and ThinK pruning under a hard memory limit. Its locked choices must beat both a sensitivity-based knapsack and a preset grid on fresh items. On Qwen3-8B with a 16K-token context, the archived knapsack beat our original search pick (s0le) on the eight-family macro score:
- by 0.87 points (paired 95% interval +0.11 to +1.60) at 5.155 gibibytes (GiB);
- by 1.06 points (+0.38 to +1.75) at 5.762 GiB.

It lost by 1.31 points at 4.548 GiB, where it gained 19 points on json_kv (a synthetic key–value retrieval task) but lost on qasper and code. C-0003 records that even the best of five archived independent configurations fell short by 1.01 and 0.92 points. Whether some other independent pool contains a winner (C-0011) is open.

The prospective verdict uses a "fresh six-task" panel: json_kv, three KILT question-answering tasks, banking77 and clinic150. Success requires positive lower bounds at both targets and no significant loss on the historical panel.

## What is established
Verified papers establish three things:
- HELMET categories correlate weakly (arXiv:2410.02694).
- LongBench covers distinct capabilities (arXiv:2308.14508).
- Moving relevant information within a long context changes retrieval accuracy in uncompressed models (arXiv:2307.03172).

No audited experiment has established a project mechanism. E-0001 (the fresh-item and baseline-output audit) ended inconclusive, because no 200-item HELMET grid verdict exists. Its preliminary fresh-cluster counts await formal audit:
- json_kv 373;
- KILT 753–792;
- banking77 2375 and clinic150 2392;
- zero for LongBench, msmarco and TREC (question classification).

At the targets, only TREC fine (+7.9 at 5.155 GiB), and TREC coarse, samsum and multi_news (at 5.762 GiB), survived taskwise Holm correction. This is an archived observation, not an audited experiment.

## Current hypotheses
All of the following are reasoning only.

**Why the knapsack wins at the targets**
- **C-0037 (memory miscounting).** Tested by the running archive byte recount and six-task re-score (E-0010).
- **C-0056 (retrieval contributes little at the targets).** Tested by a free bound on json_kv's share of the gap, against a threshold fixed in advance.
- **Retrieval mechanisms.** A synthetic two-record probe that swaps values and positions independently separates three of them:
  - C-0043: the compressed model confuses two keys and returns the same record for both;
  - C-0054: a favored context position captures the queries;
  - C-0055: the right record is found but its value is miscopied after the identifying token.

  C-0043 also predicts more errors for more similar keys, tested by a separate similarity sweep. C-0044 (returning an outdated value) needs a different test with repeated updates to one key; first check whether archived prompts contain any. These matter most for the 4.548 GiB trade unless C-0056 fails.

**Other live threads**
- **C-0038 / C-0046 (how common winners are in a uniform sample of feasible configurations).** Tested by scoring a uniform sample against the knapsack on fresh items (E-0013).
- **C-0039 (error in answer-separating directions).** Tested by a short probe of final-layer error energy (E-0011).
- **C-0042 (answer stability under answer-preserving shuffles).** Tested by a shuffle-agreement probe (E-0012).
- **C-0040 (module precision thresholds).** Tested by fitting hinge thresholds on benchmark-free calibration data (E-0009).
- **C-0041, C-0047, C-0048 (compression gains on items the 16-bit model gets wrong).** Tested by a free decomposition of exclusive wins by 16-bit correctness (E-0014).
- **Open question C-0036.** Does re-scoring the same archived outputs with six-task instead of eight-family weights keep the sign of the knapsack contrast at every budget? It is part of E-0010.
- **Further threads:** C-0031 (repeated queries narrowing archived intervals), C-0032 (calibration draw), C-0033 (seed near-ties), C-0034 (key precision, which must be restated as a derived quantity), and C-0024 to C-0026 (the TREC coarse mechanism).
- **C-0023 (variance-limited power).** Unresolved; an exploratory estimate puts the needed margin near 1.7 macro points.

## Tried and dropped
These failed or were closed:
- reweightings of prose fidelity (J);
- margin and spectral readings;
- synthetic retrieval scores used as selectors (KVR, AFR, EVR);
- 16-bit-referenced context-response scores;
- format-failure explanations;
- part swaps and hybrids with the knapsack (forbidden).

The archive winner test was not run because of its forecast cost of about 300 A100-hours. C-0045 (early stopping after a correct prefix) is parked until stored stop decisions are counted.

## Open questions and next step
1. **Free archive checks:**
   - json_kv's share of the target gap;
   - the memory recount;
   - a paired tally of error types;
   - a search for repeated keys;
   - whether archived key positions and similarities vary independently.
2. **Synthetic retrieval probe.** Time one prompt on an L40S GPU (graphics processing unit). Its cost is unknown until that timing exists.
3. **Literature and prior-attempt checks** before any preregistration.
~~~