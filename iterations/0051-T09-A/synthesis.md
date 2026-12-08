Fifteen months... no — finished reading; writing the final gate response now.

# E-0014 analysis, final version after review (thread T09: compression corrects FP16 reference errors)

## Summary
E-0014 is a zero-GPU-hour re-scoring of archived outputs. It compares two compression allocations of Qwen3-8B at 16K context: the knapsack allocation and the J-selected allocation `s0le`. For each, it splits the "exclusive wins" (questions that arm gets right and the other arm gets wrong) by whether the uncompressed 16-bit floating-point model (FP16) answered the question correctly. I read the raw files of the completed 10,000-replicate run before reading the exec report.

Applying the preregistered rules as written:
- **C-0041** (compression corrects FP16 errors) is **unresolved**.
- **C-0047** (the knapsack wins by preserving FP16-correct answers) **meets its falsifier on the primary frame**. It meets it only through zero-width intervals in cells with no disagreements, and it does not meet it in the same-hardware HELMET-50 frame.
- **C-0048** (symmetric flipping of close FP16 decisions) **cannot be tested**, because there are 0 eligible cells.

The results folder has no final Codex audit and no engine verdict. Following the review, I therefore record no `refuted` status. I park all three claims and escalate the missing audit to the PI. I am fairly confident the archive cannot settle this thread.

## Response to the review

The review raised three issues. It also corrected one fact that it did not list as an issue. My draft said the full-label TREC coarse scores had "no recorded hardware". In fact, `secondary_inventory.json` attributes the 175-item full-label TREC coarse files to **L40S** hardware, based on a script docstring. The general-purpose logit files have no hardware recorded and hold only scalar or gold-label log-probabilities. The final text below uses the corrected fact. The conclusion does not change: neither source meets the A100 requirement.

- **I1 (major), missing audit and verdict: accepted.** A preregistered falsifier on an unaudited run should not change the ledger to `refuted`. The ledger rules also reject `refuted` without an audited experiment. C-0047 is parked instead, and the note records the rule-as-written outcome so that a passing audit can apply it. The escalation asks the PI to recover or rerun the audit.
- **I2 (minor), sparse overlap with the FP16 reference: alternative.** The counter-proposal improves on my draft. On concordant binary items both arms score the same whatever FP16 answered, so the contrasts need FP16 answers only for the *discordant* HELMET-200 items. That is a few hundred prompts at most, much less than my ~6 GPU-h full replay. Adding a repeat subset also tests FP16 run-to-run stability, which known-answer test KA4 (a second same-hardware FP16 pass) left unassessed. I adopt this design as the revival route, with one change: drop the FP16-wrong-*fraction* contrast. It is unbounded whenever a bootstrap replicate has zero exclusive wins for an arm, so the revived test would decide on the bounded count and contribution contrasts. I do not queue the replay now, for three reasons:
  - the 50-item descriptive counts point away from enrichment;
  - most of the knapsack's advantage sits in graded tasks, where this split does not apply;
  - the 12-03 directives rank metric and method threads above diagnostics.
- **I3 (minor), no margin cell for C-0048: accepted.** C-0048's revival condition now requires A100 full-label scores on the original prompts and label map, a check that the top-scoring label matches the official FP16 answer, and counts of both strata in each margin bin before the equivalence test is run.

```response
- id: I1
  issue: "E-0014's completed rerun meets the C-0047 preservation falsifier, but the bundle has no final audit or engine verdict to authorize the status change."
  decision: accept
  reason: "No refuted status is written; C-0047 is parked with the rule-as-written outcome in its notes, and the PI is asked to recover or rerun the audit, after which the refutation can be applied."
- id: I2
  issue: "Sparse overlap with the FP16 reference leaves correction fractions unbounded and makes the preservation falsifier depend on which HELMET prompts are included."
  decision: alternative
  reason: "The discordant-only A100 FP16 replay with a repeat subset replaces my full HELMET-200 replay as the revival route (cheaper, same information), but the unbounded fraction contrast must be dropped for count and contribution contrasts, and the replay is not queued now because the 50-item counts point away from enrichment and the advantage sits mostly in graded tasks."
- id: I3
  issue: "No same-hardware margin cell qualified for the C-0048 symmetric-flipping analysis."
  decision: accept
  reason: "C-0048's revival condition now requires A100 full-label scores, a check that the top-scoring label matches the official FP16 answer, and per-bin counts of both strata before the equivalence test; the hardware fact is corrected to L40S for the TREC coarse full-label files."
```

---

## Analysis

### 1. Preregistered predictions, decision rule and engine call
- **C-0041 support.** In some eligible family other than TREC coarse, at both 5.155 and 5.762 GiB, three knapsack-minus-`s0le` contrasts must have simultaneous 95% lower bounds above 0 (Bonferroni over 32 tests):
  - the FP16-wrong *fraction* of exclusive wins;
  - the FP16-wrong *count*;
  - the FP16-wrong (correction) *contribution*.
- **C-0041 refutation.** Every eligible family must have a fraction upper bound ≤ 0 at some target budget, and the eligible families must include at least one HELMET and one LongBench family.
- **C-0041 "joint failed".** No family supports, at least one family is not fraction-excluded, and every family has a count or correction upper bound ≤ 0 at some budget.
- **C-0041 otherwise:** unresolved.
- **C-0047 support.** In one family at both budgets, the preservation (FP16-correct) contribution has a lower bound > 0 and the correction upper bound is ≤ 0.
- **C-0047 falsifier.** Every family has a preservation upper bound ≤ 0 at one or more budgets.
- **C-0048.** Every eligible margin cell's simultaneous 90% interval of correction rate minus spoil rate must lie within ±5 percentage points (pp). One interval lying wholly outside that band refutes the claim.
- **Engine call: none.** `verdict.json` is absent. `poc.md` shows "no data" for every metric, although `results/metrics.json` exists. [OBS:results_inbox/E-0014/poc.md]

### 2. What the raw data show
**Setup and checks**
- There is one archived run per arm on A100-80GB, analysed with 10,000 query-cluster bootstrap replicates. Between-seed spread cannot be estimated. [OBS:results_inbox/E-0014/attempts/attempt-2/results/full_r1/log.txt]
- **Primary-frame coverage is tiny.** No FP16 HELMET-200 run exists, so only HELMET-200 rows that hash-match the FP16 HELMET-50 run are usable:

| Task | Aligned items |
|---|---|
| kilt_nq | 7 |
| kilt_triviaqa | 12 |
| kilt_hotpotqa | 14 |
| kilt_popqa | 10 |
| banking77 | 5 |
| clinic150 | 2 |
| TREC coarse (descriptive only) | 33 |
| json_kv | 50 |
| LongBench `trec` | 200 |

  [OBS:…/full_r1/log.txt]
- **Known-answer tests.** KA1 (four-item scorer fixtures, including the reversal when arm names are swapped), KA2 (correction plus preservation equals the paired score difference in all 80 cells), KA3 (TREC coarse totals) and KA5 (synthetic margin fixture) all pass. KA4 (FP16 repeatability) is unassessed. [OBS:…/full_r1/sanity.json]

**Primary frame, knapsack minus `s0le`.** Brackets are simultaneous 95% bounds. [OBS:…/full_r1/results.json, log.txt]

| Family | Budget (GiB) | Knapsack exclusive wins (FP16-wrong) | `s0le` exclusive wins (FP16-wrong) | Correction contribution (pp) | Preservation contribution (pp) |
|---|---|---|---|---|---|
| Recall (json_kv) | 5.155 | 1 (0) | 0 | 0 [0, 0] | +2 [0, +10] |
| Recall | 5.762 | 0 | 0 | 0 [0, 0] | 0 [0, 0] |
| RAG (4 KILT tasks) | 5.155 | 1 (1) | 0 | +1.79 [0, +8.93] | 0 [0, 0] |
| RAG | 5.762 | 2 (0) | 2 (1) | −3.57 [−17.86, 0] | +2.38 [−7.14, +12.80] |
| ICL excl. TREC coarse | 5.155 | 0 | 0 | 0 [0, 0] | 0 [0, 0] |
| ICL excl. TREC coarse | 5.762 | 4 (2) | 1 (1) | +0.93 [−3.70, +5.56] | +1.85 [0, +6.48] |
| LongBench trec | 5.155 | 3 (1) | 6 (3) | −1.00 [−4.50, +2.00] | −0.50 [−4.50, +3.00] |
| LongBench trec | 5.762 | 2 (2) | 2 (1) | +0.50 [−2.00, +3.50] | −0.50 [−2.50, 0] |

Pooled over these binary items, the knapsack's net advantage is −1 item at 5.155 GiB and +3 items at 5.762 GiB. In this frame there is almost no advantage to decompose. [INFER]

**HELMET-50 sensitivity frame** (50 items per HELMET task, all arms on A100, pooled over non-TREC-coarse binary tasks): [OBS:…/full_r1/results.json]

| Budget | Knapsack exclusive wins (FP16-wrong share) | `s0le` exclusive wins (FP16-wrong share) | Net (items) |
|---|---|---|---|
| 5.155 | 17 (5, 0.29) | 17 (9, 0.53) | 0 |
| 5.762 | 18 (9, 0.50) | 8 (4, 0.50) | +10 |

C-0041 predicts a higher FP16-wrong share for the knapsack. The share is lower at 5.155 GiB and equal at 5.762 GiB. [INFER]

**TREC coarse** (descriptive only; owned by threads T01/T02). On 33 aligned primary items, the knapsack had 4 exclusive corrections at 5.155 GiB and 3 at 5.762 GiB, with no `s0le` exclusive wins at either budget. In the HELMET-50 frame at 5.762 GiB, 0.83 of the knapsack's exclusive wins are FP16-wrong. This agrees with C-0008 (the knapsack beats FP16 on TREC coarse, measured on L40S). [OBS:…/full_r1/results.json]

**Graded tasks.** Knapsack minus `s0le` in pp, split by FP16 credit (zero / partial / full). [OBS:…/full_r1/per_task.json]

| Task | 5.155 GiB difference | Split at 5.155 GiB | 5.762 GiB difference | Split at 5.762 GiB |
|---|---|---|---|---|
| qasper | +3.33 | zero −0.90 / partial +4.41 / full −0.18 | +1.53 | zero −0.47 / partial +1.21 / full +0.78 |
| samsum | +1.88 | all partial | +1.87 | all partial |
| LongBench triviaqa | +1.00 | zero +0.83 / partial −0.27 / full +0.44 | +1.67 | zero +1.00 / full +0.67 |
| repobench-p | +1.38 | mostly partial and full | +0.00 | — |

Most of the archived advantage sits in graded tasks, mainly on items where FP16 itself got partial credit. The correct/wrong split behind C-0041 and C-0047 does not apply there. [INFER]

### 3. Decision rule applied as written
- **C-0041: unresolved.** No family supports. The refutation row cannot be reached, because every fraction interval is undefined or (−∞, +∞). The joint-failed row is not met, because LongBench trec keeps count and correction upper bounds above 0 at both budgets.
- **C-0047: falsifier met on the primary frame.** The decisive upper bounds are all 0 pp: Recall at 5.762, RAG at 5.155, ICL at 5.155 and LongBench trec at 5.762 GiB. Under the locked rule, equality counts. The status is not applied, because the audit is missing (I1).
- **C-0048: no test.** There are 0 eligible margin cells. The only full-label FP16 scores are for TREC coarse (175 items), and they come from L40S files. [OBS:…/full_r1/secondary_inventory.json, log.txt]

**Where I think the rules are wrong** (stated separately and not applied):
- C-0047's falsifier fires through zero-width [0, 0] intervals in cells with no discordant items, which makes it vacuous there. It is not met in the HELMET-50 frame. A falsifier that required a nonzero official difference in the cell would have been sound. [INFER]
- C-0041's fraction contrast is structurally unbounded when exclusive wins are 0 to 8 per task. This is a defect in the design's power, not evidence either way. [INFER]

### 4. Deviations from the prereg
1. **No FP16 HELMET-200 run existed**, so the primary frame shrank to the hash-matched rows. This is the decisive deviation: it removed almost all statistical power on HELMET.
2. **A HELMET-50 sensitivity frame was added** and reported separately. In that frame C-0047's falsifier is not met.
3. **KA4 was not assessed.** FP16 nondeterminism would add noise rather than bias. [INFER]
4. **Provenance files were restored** byte-identical to commit b6866a6 after a crash (`FileNotFoundError`). `metrics.json` matches attempt 1.
5. **The executor's count of four families "not fraction-excluded"** treats undefined contrasts as unresolved; the strict count is 1. This does not change the outcome row.

**Exec report compared with the raw data:** the numbers agree. The report omits two things: the near-zero net advantage on binary items, and the fact that the advantage sits mainly in graded tasks on FP16-partial items. These are omissions, not contradictions.

### 5. Alternative explanations
| Explanation | Strength | Basis |
|---|---|---|
| Power and coverage | Strong | Small aligned sets and the Bonferroni correction explain every null. [INFER] |
| Variance | Strong | Single runs, and per-task counts change sign between frames and budgets. Example: LongBench trec has 3 vs 6 exclusive wins at 5.155 GiB and 2 vs 2 at 5.762 GiB. [OBS:…/full_r1/results.json] |
| RAG scoring artefacts | Moderate, untested | All 4 knapsack kilt_nq exclusive wins at 5.762 GiB in the HELMET-50 frame are FP16-wrong. This could come from alias or substring scoring (C-0028) rather than real correction. [SPEC] |
| Bug | Weak | KA1, KA2, KA3 and KA5 pass, and the attempts are bit-identical. |

## Open questions
- **Would FP16 answers for every discordant HELMET-200 item settle C-0041 and C-0047?** It would settle C-0047's fragility, and possibly C-0041 if the fraction contrast is dropped. The HELMET-50 direction makes support for C-0041 unlikely. Cost is unknown. The first step is a CPU count of the discordant HELMET-200 binary items, which is likely a few hundred prompts. [INFER]
- **C-0048** needs A100 full-label scores on the original prompts. The cost is about 2–4 GPU-h, and its value is argued by reasoning only.
- **The graded-task advantage on FP16-partial items** is the more relevant open question. It belongs with C-0016 (paired wins and losses against FP16 by task) and with the metric threads.

## Ranked shortlist
1. **Park C-0041 and C-0048.** The archive cannot decide them, the descriptive direction points away from C-0041, and the charter favours metric and method threads.
2. **Park C-0047, and apply `refuted` only after the audit passes.** The rule-as-written outcome is recorded in its notes.
3. **Revival design, if ever needed:** a discordant-only A100 FP16 replay with a repeat subset, using count and contribution contrasts only. For C-0048, an A100 full-label logit pass with a label-agreement check and per-bin counts.
4. **Hand C-0083** (the advantage sits in graded partial-credit items) to the metric threads.

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0082","kind":"observation","title":"Knapsack exclusive wins not enriched for FP16 errors","statement":"On the archived A100 Qwen3-8B 16K panel (50 items per HELMET binary task excluding TREC coarse, plus 200 LongBench trec items, single runs), the knapsack's exclusive wins over s0le were FP16-wrong in 5 of 17 cases versus 9 of 17 for s0le at 5.155 GiB and in 9 of 18 versus 4 of 8 at 5.762 GiB, so the knapsack's exclusive wins showed no higher FP16-wrong share than s0le's at either target budget.","status":"observed","evidence":[{"type":"experiment","ref":"E-0014"}],"parents":["C-0041"],"predictions":["With A100 FP16 outputs for every discordant HELMET-200 binary item, the pooled FP16-wrong share of knapsack exclusive wins minus that of s0le exclusive wins will stay at or below +0.10 at 5.155 GiB."],"falsified_by":"A pooled FP16-wrong share difference (knapsack minus s0le) above +0.10 at 5.155 GiB once A100 FP16 outputs exist for every discordant HELMET-200 binary item.","source":"A"}
{"op":"add","id":"C-0083","kind":"observation","title":"Archived advantage sits in graded partial-credit items","statement":"On the archived A100 Qwen3-8B 16K panel, the knapsack-minus-s0le difference on binary-scored non-TREC-coarse items was -1 item at 5.155 GiB and +3 items at 5.762 GiB in the FP16-aligned frame, while the graded LongBench tasks carried positive differences (qasper +3.33 and +1.53 pp, samsum +1.88 and +1.87 pp, triviaqa +1.00 and +1.67 pp), with qasper's gain at 5.155 GiB coming from items where FP16 itself had partial credit (+4.41 pp).","status":"observed","evidence":[{"type":"experiment","ref":"E-0014"}],"parents":["C-0041","C-0047"],"predictions":["A per-item analysis of qasper at 5.155 GiB will show the knapsack's gain concentrated on items with FP16 F1 strictly between 0 and 1."],"falsified_by":"The FP16-partial stratum contributing 1 pp or less of qasper's +3.33 pp knapsack-minus-s0le difference at 5.155 GiB when recomputed from stored outputs.","source":"A"}
{"op":"update","id":"C-0041","status":"parked","notes":"Iter-51 analysis of E-0014 (zero-GPU archive split of knapsack and s0le exclusive wins by FP16 correctness): the registered outcome is unresolved because no family supports, every FP16-wrong-fraction interval is undefined or unbounded (0 to 8 exclusive wins per task), and LongBench trec keeps count and correction upper bounds above zero. Descriptive HELMET-50 counts point away from enrichment (C-0082). E-0014 has no final audit or engine verdict. Revival route: A100 FP16 outputs for discordant HELMET-200 binary items only, with a repeat subset, deciding on count and contribution contrasts."}
{"op":"update","id":"C-0047","status":"parked","notes":"Iter-51: in the E-0014 primary frame (HELMET-200 rows hash-matched to the A100 FP16 HELMET-50 run plus 200 LongBench trec items), the registered falsifier is met as written: every eligible family has a preservation-contribution upper bound of 0 pp at one target budget (Recall 5.762, RAG 5.155, ICL 5.155, LongBench trec 5.762 GiB). Three of the four families meet it through zero-width intervals in cells with no discordant items, and the falsifier is not met in the HELMET-50 sensitivity frame. Not marked refuted because E-0014 has no final Codex audit or engine verdict; mark refuted if that audit passes."}
{"op":"update","id":"C-0048","status":"parked","notes":"Iter-51: untestable on the archive; E-0014 found 0 eligible margin cells because the only full-label FP16 scores are for TREC coarse (175 items) from L40S rename-probe files, and the general logit files hold only scalar or gold-label log-probabilities with no recorded hardware. Revival requires A100 full-label scores on the original prompts and label map, a check that the top-scoring label matches the official FP16 answer, and per-bin counts of both strata before the equivalence test."}
```

```graveyard-jsonl
{"claim_ids":["C-0041","C-0048"],"summary":"Diagnostic that the knapsack's target-budget advantage over s0le on Qwen3-8B 16K comes from items where the FP16 reference model is wrong (C-0041), and that compression flips close FP16 decisions symmetrically (C-0048).","reason":"The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label FP16 scores from A100 hardware, and the descriptive counts showed no higher FP16-wrong share among knapsack exclusive wins (5 of 17 vs 9 of 17 at 5.155 GiB, 9 of 18 vs 4 of 8 at 5.762 GiB).","revive_if":"A metric or method thread needs to know whether compressed configurations beat FP16 on non-TREC tasks, in which case run an A100 FP16 replay of the discordant HELMET-200 binary items with a repeat subset and decide on count and contribution contrasts (not the unbounded fraction), and, for C-0048, an A100 full-label logit pass that first verifies agreement with the official FP16 answers and counts both strata per margin bin."}
{"claim_ids":["C-0047"],"summary":"Hypothesis that the knapsack beats s0le at 5.155 and 5.762 GiB on Qwen3-8B 16K by breaking fewer FP16-correct answers rather than by correcting FP16 errors.","reason":"E-0014's registered falsifier was met on the primary archive frame, but only through zero-width intervals in cells with no discordant items, it was not met in the HELMET-50 sensitivity frame, and the run has no final audit, so the claim was parked rather than refuted.","revive_if":"The E-0014 audit passes (then mark C-0047 refuted per the locked rule), or an A100 FP16 replay of the discordant HELMET-200 binary items gives every family a preservation-contribution upper bound at or below 0 pp with nonzero discordance, or one family a positive lower bound at both budgets."}
```

No literature searches were run in this stage (pure analysis of archived results), so there are no refs, searches or matrix rows. No experiments of this thread are queued, so there are no queue operations.

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0041
    key_solution: null
    why: "Whether compression beats the FP16 reference decides whether FP16-closeness metrics can rank the knapsack correctly; the archive could not settle it, so this thread is parked."
```

~~~brief
**What changed.** The archive test of whether the knapsack wins by fixing the uncompressed model's own mistakes came back unresolved, the counts lean against it, and this thread is parked.
**Question.** When the knapsack allocation beats the fidelity-selected allocation s0le at 5.155 and 5.762 GiB on Qwen3-8B (16K context), are its extra correct answers on questions the uncompressed 16-bit (FP16) model got wrong ("correction") or right ("preservation")?
**Result.** Correction met neither its support rule nor its refutation rule: only 7 to 50 questions per HELMET task have FP16 answers from the same A100 hardware, so the intervals are unbounded. On 50 questions per task, the knapsack's exclusive wins were FP16-wrong 5 of 17 times versus 9 of 17 for s0le at 5.155 GiB, and 9 of 18 versus 4 of 8 at 5.762 GiB, so there is no enrichment. Preservation met its written falsifier, but only in cells where the two allocations never disagreed, and not on the larger 50-question set. Symmetric flipping of close FP16 decisions had no usable data. Most of the knapsack's advantage sits in graded LongBench tasks on partial-credit questions (qasper +3.3 points at 5.155 GiB).
**Why we think so.** A finished zero-GPU re-scoring that passes its known-answer checks, but with no audit or engine verdict yet. Nothing is marked refuted.
**What would prove it wrong.** FP16 answers for all disputed HELMET-200 questions showing a clearly higher FP16-wrong share among knapsack wins at both budgets.
**Disagreements.** None of substance. Both models want the audit before preservation is marked refuted.
**Next.** Recover or rerun the E-0014 audit (0 GPU-hours) and park this thread.
~~~

~~~research-md
# Compression corrects FP16 reference errors — research overview
## Problem
Every metric that scores a compressed configuration by its closeness to the uncompressed 16-bit (FP16) model ranks the knapsack allocation below our J-selected allocation s0le at 5.155 and 5.762 GiB. Yet the knapsack wins the benchmark there, by +0.87 and +1.06 macro points (C-0001, enlarged Qwen3-8B 16K verdict). One explanation (C-0041) is that compression sometimes fixes FP16's own mistakes, so closeness to FP16 would count real gains as damage. That would argue for reference-free search metrics. The alternative (C-0047) is that the knapsack simply breaks fewer FP16-correct answers. Closeness to FP16 would then stay the right target, and the blame would fall on how the metric weights errors.
## What is established
Nothing in this thread is backed by an audited experiment yet. E-0014 (a zero-GPU archive split of exclusive wins by FP16 correctness) finished and passed its known-answer checks, but its Codex audit and engine verdict are missing. Pending that audit, it shows the following:
- On HELMET binary tasks other than TREC coarse (50 questions each) plus 200 LongBench trec questions, the knapsack's exclusive wins over s0le are not more often FP16-wrong than s0le's. The counts are 5 of 17 versus 9 of 17 at 5.155 GiB, and 9 of 18 versus 4 of 8 at 5.762 GiB (C-0082).
- The knapsack's target-budget advantage lives mainly in graded LongBench tasks, on questions where FP16 itself had partial credit. For example, qasper gains +4.4 points from such questions at 5.155 GiB (C-0083).
- TREC coarse remains the one case where compression beats FP16: knapsack 0.789 against FP16 0.680, an archived L40S measurement (C-0008). Most of the knapsack's TREC coarse exclusive wins in E-0014 are FP16-wrong.
## Current hypotheses
All three are parked:
- **C-0041** (compression corrects FP16 errors outside TREC coarse). E-0014's outcome was unresolved because too few questions have same-hardware FP16 answers, and the counts lean against it.
- **C-0047** (the knapsack wins by preserving FP16-correct answers). Its written falsifier was met, but only in cells where the two allocations never disagreed, and not on the larger 50-question set. It becomes refuted if the E-0014 audit passes.
- **C-0048** (compression flips close FP16 decisions symmetrically). No full-label FP16 scores exist on A100; the only ones, for TREC coarse, are from L40S.
## Tried and dropped
- The archive split (E-0014) cannot separate correction from preservation, because only 7 to 50 questions per HELMET task have FP16 answers from the same GPU type, and its FP16-wrong-fraction contrast is unbounded with so few exclusive wins.
- C-0044 (obsolete value returned) and C-0045 (early stop after a correct prefix) were parked earlier.
## Open questions and next step
First, recover or rerun the E-0014 audit (0 GPU-hours) so that C-0047's outcome can be recorded properly.

If a metric thread later needs this answer, the cheapest decisive test is to replay FP16 on A100 only for the HELMET-200 binary questions where the two allocations disagree, add a repeat subset to check FP16 stability, and decide on count and contribution contrasts. That is a few hundred prompts; the exact count is a CPU job. For C-0048, the test needs A100 full-label scores with a label-agreement check.

We don't know yet whether the graded-task gains on partial-credit questions reflect better answers than FP16 or just less damage. The cheapest check is a per-item CPU re-read of the stored qasper and samsum outputs against FP16.
~~~

## Vote
- E-0014's registered outcomes are: C-0041 unresolved, C-0047's falsifier met only through degenerate cells, and C-0048 untestable. None can be written to the ledger as refuted without the missing audit.
- The counts lean against C-0041, and most of the advantage sits in graded tasks, so further binary-task diagnostics here have low information gain.
- The directives rank metric and method threads above diagnostics. Stopping this thread and passing C-0082 and C-0083 to the metric threads is the best use of effort.
- I escalate (non-blocking) so the PI can recover or rerun the E-0014 audit.

```vote
next: STOP
focus: [C-0041, C-0047, C-0048]
reason: "E-0014 (archive split of knapsack vs s0le exclusive wins by FP16 correctness) could not decide whether compression corrects FP16 errors, its counts lean against it, and the preservation refutation waits on a missing audit; park this diagnostic thread and free effort for search-metric and search-method threads."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: [C-0041, C-0047, C-0048]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: true
escalate_reason: "E-0014 finished (0 GPU-hours), but its results folder has no final Codex audit and no engine verdict, and its summary page still shows no data. Please recover or rerun the audit. If it passes, C-0047 (knapsack wins by preserving FP16-correct answers) should be marked refuted per its locked rule; note that this refutation rests on cells with no disagreements and does not hold on the larger 50-question set."
```