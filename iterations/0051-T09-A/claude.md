# E-0014 analysis (thread T09: compression corrects FP16 reference errors)

## Summary
E-0014 is a 0-GPU-hour re-scoring of archived outputs. For the knapsack allocation and the J-selected allocation `s0le`, it splits each one's "exclusive wins" (items one arm gets right and the other gets wrong) by whether the uncompressed FP16 model answered the item correctly. I read the raw `results.json`, `per_task.json`, `log.txt` and `sanity.json` from the completed 10,000-replicate run (SLURM 1711520, rc 0) before opening the exec report.

As preregistered:
- **C-0041** (compression corrects FP16 errors) is **unresolved**. No family supports it, and the falsifier cannot be reached because every fraction interval is undefined or unbounded.
- **C-0047** (the knapsack wins by preserving FP16-correct answers) **meets its registered falsifier in the primary frame**, but only through zero-width intervals in cells with almost no discordant items. It does **not** meet the falsifier in the same-hardware HELMET-50 sensitivity frame.
- **C-0048** (symmetric flipping of close FP16 decisions) **cannot be tested**: there are 0 eligible margin cells.

The descriptive counts do not point toward C-0041. At 5.155 GiB the knapsack's exclusive wins are *less* often FP16-wrong than `s0le`'s; at 5.762 GiB the shares are equal. Most of the archived knapsack advantage sits in graded LongBench tasks, where "FP16 correct/wrong" is not defined. I am fairly confident the archive cannot settle this thread. The registered next step (an A100 FP16 HELMET-200 replay of about 4–8 GPU-h) has low expected information gain, so I propose parking C-0041 and C-0048.

**Process gap:** `results_inbox/E-0014/` has no `verdict.json` and no `audit_codex.md`, and `poc.md` still says "not run yet". There is no engine call to compare against, and no Codex audit of the full run. Any status change below depends on that audit.

---

## Analysis

### 1. Preregistered predictions, decision rule and engine call
- **C-0041 support.** In some eligible non-TREC-coarse family, at both 5.155 and 5.762 GiB, the simultaneous 95% lower bounds (Bonferroni over 32 tests) must be above 0 for three knapsack-minus-`s0le` contrasts:
  - the FP16-wrong *fraction* of exclusive wins;
  - the FP16-wrong *count*;
  - the FP16-wrong *contribution*.
- **C-0041 refutation.** Every eligible family is "fraction-excluded", meaning its fraction upper bound is ≤ 0 at some target budget. The eligible families must include at least one HELMET and one LongBench family.
- **C-0041 "joint failed".** No family supports, at least one family is not fraction-excluded, and every family has a count or correction upper bound ≤ 0 at one or more budgets.
- **C-0041 otherwise:** unresolved.
- **C-0047 support.** In one family at both budgets, the FP16-correct ("preservation") contribution has a lower bound > 0 and the FP16-wrong contribution has an upper bound ≤ 0.
- **C-0047 falsifier.** Every family has a preservation upper bound ≤ 0 at one or more budgets.
- **C-0048.** Every eligible margin cell's 90% interval of correction rate minus spoil rate must lie within ±5 pp. If some cell lies wholly outside ±5 pp, C-0048 is refuted.
- **Engine call:** none. `verdict.json` is absent. The poc page shows "no data" for all five metrics, although `results/metrics.json` exists. [OBS:results_inbox/E-0014/poc.md]

### 2. What the raw data show
**Setup and checks**
- Archived single runs per arm on A100-80GB, 10,000 query-cluster bootstrap replicates. [OBS:results_inbox/E-0014/attempts/attempt-2/results/full_r1/log.txt]
- Eligible families: Recall (json_kv), RAG (four KILT tasks), ICL (TREC fine, banking77, clinic150) and LongBench "Few-shot" (LongBench `trec`). All other LongBench tasks are graded and so excluded. [OBS:…/full_r1/log.txt]
- **Primary-frame alignment is tiny.** These are HELMET-200 rows hash-matched to the FP16 HELMET-50 run: kilt_nq 7, kilt_triviaqa 12, kilt_hotpotqa 14, kilt_popqa 10, banking77 5, clinic150 2. Only json_kv has 50 aligned items, plus the 200 LongBench `trec` items. [OBS:…/full_r1/log.txt]
- **Known-answer tests.** KA1 (four-item fixtures), KA2 (correction + preservation = official paired difference), KA3 (TREC coarse totals) and KA5 (synthetic margin fixture) all pass. KA4 (a second same-hardware FP16 pass) is unassessed because no such pass exists. There were no rescore failures. [OBS:…/full_r1/sanity.json]

**Exclusive wins at the target budgets, primary frame** (E_K/E_S = knapsack/`s0le` exclusive wins; W = how many of those FP16 got wrong) [OBS:…/full_r1/results.json]

| Budget | Family | E_K (W_K) | E_S (W_S) |
|---|---|---|---|
| 5.155 | Recall (json_kv, 50 items) | 1 (0) | 0 (0) |
| 5.155 | RAG (43 items in total) | 1 (1) | 0 (0) |
| 5.155 | ICL (43 items) | 0 | 0 |
| 5.155 | LongBench trec (200 items) | 3 (1) | 6 (3) |
| 5.762 | Recall | 0 | 0 |
| 5.762 | RAG | 2 (0) | 2 (1) |
| 5.762 | ICL | 4 (2) | 1 (1) |
| 5.762 | LongBench trec | 2 (2) | 2 (1) |

Across all eligible binary items, the knapsack has a net −1 item at 5.155 and +3 items at 5.762. In this frame there is almost no knapsack advantage to decompose. [INFER]

**HELMET-50 sensitivity frame** (all three arms on A100, 50 items per HELMET task, plus LongBench trec), pooled over non-TREC-coarse binary tasks (I re-added the per-task counts from `results.json["h50"]`):

| Budget | Knapsack exclusive wins (FP16-wrong) | `s0le` exclusive wins (FP16-wrong) | Net (items) |
|---|---|---|---|
| 5.155 | 17 (5, share 0.29) | 17 (9, share 0.53) | 0 |
| 5.762 | 18 (9, share 0.50) | 8 (4, share 0.50) | +10 (+5 correction, +5 preservation) |

C-0041 predicts a higher FP16-wrong share for the knapsack. At 5.155 the share is lower, and at 5.762 it is equal. The 5.762 pattern (equal shares, more wins overall) matches the "comparable correction rates" alternative listed in the prereg. That alternative was registered as descriptive only. [OBS:…/full_r1/results.json] [INFER]

**TREC coarse** (descriptive only, owned by threads T01/T02): in the h50 frame at 5.762, 0.83 of the knapsack's exclusive wins are FP16-wrong. The correction contribution is +10 pp [0, +26] and preservation is 0 [−8, +6]. This agrees with C-0008 (the knapsack beats FP16 on TREC coarse). [OBS:…/full_r1/results.json]

**Graded tasks** (FP16 zero / partial / full credit, primary frame, knapsack minus `s0le` in pp) [OBS:…/full_r1/per_task.json]:

| Task | 5.155 official | Contribution by FP16 credit at 5.155 | 5.762 official | Contribution by FP16 credit at 5.762 |
|---|---|---|---|---|
| qasper | +3.33 | zero −0.90 / partial **+4.41** / full −0.18 | +1.53 | zero −0.47 / partial +1.21 / full +0.78 |
| samsum | +1.88 | all partial | +1.87 | all partial |
| LongBench triviaqa | +1.00 | zero **+0.83** / partial −0.27 / full +0.44 | +1.67 | zero **+1.00** / full +0.67 |
| repobench-p | +1.38 | mostly partial and full | +0.00 | — |

Most of the archived target-budget advantage on this panel sits in graded tasks, mainly on FP16-partial items. The correct/wrong split behind C-0041 and C-0047 does not apply there. The only weak hint in favour of C-0041 is LongBench triviaqa: its 14 FP16-zero items contribute positively at both budgets. That rests on a handful of items and has no interval. [INFER]

### 3. Decision rule applied as written
- **C-0041 → unresolved ("anything else" row).**
  - The support count is 0.
  - The refutation row is not met: no family has a bounded fraction upper bound ≤ 0, because every fraction interval is undefined or (−∞, +∞).
  - The joint-failed row is not met: LongBench trec has count and correction upper bounds above 0 at both budgets (+4 / +7 items and +2.0 / +3.5 pp).
  - No family–budget cell has all three lower bounds above 0, so the rule records no positive observation.
  - The registered next step is "S1 with the missing comparison named": an A100 FP16 HELMET-200 replay.
- **C-0047 → refuted (falsifier row), in the primary frame.**
  - Every family has a preservation upper bound ≤ 0 at one target budget: Recall at 5.762 [0, 0], RAG at 5.155 [0, 0], ICL at 5.155 [0, 0] and LongBench trec at 5.762 [−2.5, 0]. [OBS:…/full_r1/log.txt]
- **C-0048 → hypothesized ("anything else" row).** Both metrics are null with 0 eligible cells. The only FP16 full-label scores are for TREC coarse (175 items), and they come from logit files with no recorded hardware, so they fail the A100 requirement. [OBS:…/full_r1/secondary_inventory.json]

**Where I think the rules are wrong (stated separately; not applied):**
- **C-0047 falsifier.** It fires through zero-width [0, 0] intervals in cells with no discordant items. "The advantage does not come from preservation" is vacuous where there is no advantage. In the HELMET-50 frame (same hardware, more items), RAG and ICL keep preservation upper bounds above 0 at both budgets, and the falsifier is not met. The refutation is therefore fragile and depends on the frame. A falsifier that requires a nonzero official difference in the cell would have been correct. [INFER]
- **C-0041 fraction contrast.** It is structurally unbounded whenever a bootstrap replicate has zero exclusive wins for one arm. With 0–8 exclusive wins per task, the refutation row could not be reached on this archive by construction. This is a design-power defect, not evidence either way. [INFER]

### 4. Deviations from the prereg and their impact
1. **No FP16 HELMET-200 run exists**, so the primary frame shrank to the hash-matched rows (7–50 items per HELMET task). This is the decisive impact: it removed almost all statistical power on HELMET.
2. **A HELMET-50 sensitivity frame was added.** It is reported separately. It changes the C-0047 indicator (falsifier not met), which shows the primary-frame refutation is not robust.
3. **KA4 was not assessed.** Run-to-run FP16 nondeterminism cannot be excluded, but it would add noise, not bias. [INFER]
4. **Provenance files were restored after the engine restart**, verified byte-identical to commit b6866a6, and the smoke run was reused. No impact on the numbers: `metrics.json` is identical to attempt 1.
5. **`c41_n_families_not_fraction_excluded = 4`** counts unresolved families as not excluded (the strict count is 1). This choice does not change the outcome row. [OBS:…/full_r1/results.json]

**Exec report vs raw data:** the per-family numbers and intervals in the exec report match `log.txt`. The report is silent on two things: the near-zero net item difference in the primary binary frame, and the fact that the advantage sits in graded FP16-partial items. These are omissions, not contradictions.

### 5. Alternative explanations
- **Power and coverage, not mechanism (strong).** The small aligned item sets plus Bonferroni over 32 tests explain every null. [INFER]
- **Variance (strong).** Single archived runs; the per-task counts flip sign between budgets, e.g. kilt_nq goes from 3 vs 0 wins to 4 vs 1 in h50, and LongBench trec from 3 vs 6 to 2 vs 2. [OBS:…/full_r1/results.json]
- **Scoring artefacts in RAG (moderate).** In h50 at 5.762, all 4 of the knapsack's kilt_nq exclusive wins are FP16-wrong. That could reflect substring and alias scoring (C-0028) rather than true correction. It is untested. [SPEC]
- **Bug (weak).** KA1, KA2, KA3 and KA5 pass, and the attempt-1 and attempt-2 runs are bit-identical.

## Open questions
- **Would an FP16 HELMET-200 replay settle C-0041?** Probably not. In the descriptive h50 counts, the 5.155 FP16-wrong share runs the opposite way (0.29 vs 0.53), and at 5.762 the shares are equal (0.50 vs 0.50). Four times more items would mostly narrow the intervals around those values. A cheap pre-check before spending about 6 GPU-h: a CPU power simulation that resamples the h50 rows to 200 items per task. [INFER]
- **C-0048 needs full-label FP16 and arm scores on A100.** No such scores exist. A logit pass of about 2–4 GPU-h would be needed; there is reasoning only for its value.
- **The graded-task share of the advantage (FP16-partial items)** is the real open question about where the knapsack wins. It is closer to C-0016 (paired wins and losses against FP16 by task) than to this thread.

## Ranked shortlist
1. **Park C-0041 and C-0048.** The archive cannot decide them, and the descriptive direction is not encouraging. The charter priority is metric and method threads.
2. **Record C-0047 as refuted per the rule**, with the degenerate-interval caveat. The reviewer should weigh the h50 non-refutation; if the reviewer finds the caveat decisive, the fallback is to park it.
3. (Only if the PI wants the diagnostic) a CPU power simulation, then the FP16 HELMET-200 replay (about 6 A100 GPU-h).

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0080","kind":"observation","title":"Knapsack exclusive wins not enriched for FP16 errors","statement":"On the archived A100 Qwen3-8B 16K panel (50 items per HELMET binary task excluding TREC coarse, plus 200 LongBench trec items, single runs), the knapsack's exclusive wins over s0le were FP16-wrong in 5 of 17 cases versus 9 of 17 for s0le at 5.155 GiB and in 9 of 18 versus 4 of 8 at 5.762 GiB, so the knapsack's exclusive wins showed no higher FP16-wrong share than s0le's at either target budget.","status":"observed","evidence":[{"type":"experiment","ref":"E-0014"}],"parents":["C-0041"],"predictions":["With an A100 FP16 HELMET-200 pass, the pooled FP16-wrong share of knapsack exclusive wins minus that of s0le exclusive wins will stay at or below +0.10 at 5.155 GiB."],"falsified_by":"A pooled FP16-wrong share difference (knapsack minus s0le) above +0.10 at 5.155 GiB on 200 A100 items per HELMET binary task.","source":"A"}
{"op":"add","id":"C-0081","kind":"observation","title":"Archived advantage sits in graded partial-credit items","statement":"On the archived A100 Qwen3-8B 16K panel, the knapsack-minus-s0le difference on binary-scored non-TREC-coarse items was −1 item at 5.155 GiB and +3 items at 5.762 GiB in the FP16-aligned frame, while the graded LongBench tasks carried positive differences (qasper +3.33 and +1.53 pp, samsum +1.88 and +1.87 pp, triviaqa +1.00 and +1.67 pp), with qasper's gain at 5.155 GiB coming from items where FP16 itself had partial credit (+4.41 pp).","status":"observed","evidence":[{"type":"experiment","ref":"E-0014"}],"parents":["C-0041","C-0047"],"predictions":["A per-item analysis of qasper at 5.155 GiB will show the knapsack's gain concentrated on items with FP16 F1 strictly between 0 and 1."],"falsified_by":"The FP16-partial stratum contributing 1 pp or less of qasper's +3.33 pp knapsack-minus-s0le difference at 5.155 GiB when recomputed from stored outputs.","source":"A"}
{"op":"update","id":"C-0041","status":"parked","notes":"Iter-51 analysis of E-0014 (zero-GPU archive split of exclusive wins by FP16 correctness): registered outcome is unresolved because no family supports, every FP16-wrong-fraction interval is undefined or unbounded (0 to 8 exclusive wins per task), and LongBench trec keeps count and correction upper bounds above zero. Descriptive h50 counts point away from enrichment (C-0080). Parked rather than replayed because a 4-8 A100 GPU-h FP16 HELMET-200 replay is unlikely to resolve the Bonferroni-corrected fraction contrast."}
{"op":"update","id":"C-0047","status":"refuted","evidence":[{"type":"experiment","ref":"E-0014"}],"notes":"Iter-51: registered falsifier met in the E-0014 primary frame (each eligible family has a preservation-contribution upper bound at or below 0 pp at one target budget), but three of the four families meet it through zero-width [0,0] intervals in cells with no discordant items, and the falsifier is not met in the same-hardware HELMET-50 sensitivity frame. Status applies only if the E-0014 audit passes and the reviewer agrees; otherwise park."}
{"op":"update","id":"C-0048","status":"parked","notes":"Iter-51: untestable on the archive; E-0014 found 0 eligible margin cells because full-label FP16 scores exist only for TREC coarse (175 items) from logit files without A100 provenance. Needs a new A100 full-label logit pass for FP16, knapsack and s0le."}
```

```graveyard-jsonl
{"claim_ids":["C-0041","C-0048"],"summary":"Diagnostic that the knapsack's target-budget advantage over s0le on Qwen3-8B 16K comes from items where the FP16 reference model is wrong (C-0041), and that compression flips close FP16 decisions symmetrically (C-0048).","reason":"The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label FP16 scores on A100, and the descriptive counts showed no higher FP16-wrong share among knapsack exclusive wins (5/17 vs 9/17 at 5.155 GiB, 9/18 vs 4/8 at 5.762 GiB).","revive_if":"An A100 FP16 pass on HELMET-200 (or fresh six-task items) exists for another reason and a CPU power check shows the FP16-wrong fraction contrast can exclude zero at both 5.155 and 5.762 GiB, or a proposed metric's validity depends on whether compressed configurations beat FP16 on non-TREC tasks."}
```

No literature searches were run in this stage (pure analysis of archived results), so there are no refs, searches or matrix rows. No experiments are queued for this thread, so there are no queue operations.

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0041
    key_solution: null
    why: "Whether compression beats the FP16 reference decides if FP16-closeness metrics can ever rank the knapsack correctly; the archive could not settle it, so the thread is parked."
```

~~~brief
**What changed.** The archive test of whether the knapsack wins by "correcting" the uncompressed model's mistakes came back unresolved, and the descriptive counts lean against that idea.
**Question.** When the knapsack allocation beats the fidelity-selected allocation s0le at 5.155 and 5.762 GiB on Qwen3-8B 16K, are its extra correct answers mostly on questions the uncompressed 16-bit (FP16) model got wrong (correction), or on ones FP16 got right (preservation)?
**Result.** No task family met the preregistered support rule for "correction", and its falsifier could not be reached either. Too few questions have stored FP16 answers on the same GPU type (7 to 50 per HELMET task), so the intervals are unbounded. On 50 items per task, the knapsack's exclusive wins were FP16-wrong 5 of 17 times versus 9 of 17 for s0le at 5.155 GiB, and 9 of 18 versus 4 of 8 at 5.762 GiB. That is no enrichment. The "preservation" claim met its registered falsifier, but only through empty cells, and not in the larger same-hardware frame. The test of symmetric flipping near close FP16 decisions had no usable data. Most of the knapsack's archived advantage sits in graded LongBench tasks on partial-credit items (qasper +3.3 points at 5.155 GiB), where right/wrong splits do not apply.
**Why we think so.** A finished zero-GPU re-scoring of archived outputs with passing known-answer checks. The Codex audit file and the engine verdict are missing from the results folder.
**What would prove it wrong.** An FP16 run on all 200 HELMET items showing a clearly higher FP16-wrong share among knapsack wins at both budgets.
**Disagreements.** None yet (solo stage; the reviewer has not seen the raw data).
**Next.** Park this diagnostic thread (0 GPU-hours) and spend effort on the search-metric and search-method threads.
~~~

~~~research-md
# Compression corrects FP16 reference errors — research overview
## Problem
Every metric that scores a compressed configuration by its closeness to the uncompressed 16-bit (FP16) model ranks the knapsack allocation below our J-selected allocation s0le at 5.155 and 5.762 GiB. Yet the knapsack wins the benchmark there (by +0.87 and +1.06 macro points, C-0001). One explanation (C-0041) is that compression sometimes fixes FP16's own mistakes. Closeness to FP16 would then count real gains as damage, which would argue for reference-free search metrics. The alternative (C-0047) is that the knapsack simply breaks fewer FP16-correct answers. That would keep closeness to FP16 as the right target and point the blame at how the metric weights errors.
## What is established
- TREC coarse is the one known case where compression beats FP16: the knapsack scores 0.789 against FP16's 0.680 (C-0008, archived measurement). In E-0014 (archive split of exclusive wins by FP16 correctness), the knapsack's TREC coarse wins over s0le at 5.762 GiB were mostly FP16-wrong (share 0.83).
- E-0014, a completed zero-GPU re-scoring (Codex audit pending), shows that on other binary tasks the knapsack's exclusive wins are not more often FP16-wrong than s0le's: 5 of 17 vs 9 of 17 at 5.155 GiB, and 9 of 18 vs 4 of 8 at 5.762 GiB (C-0080). The bounds are too wide for a confirmatory call.
- In the same archive, the knapsack's target-budget advantage lives mainly in graded LongBench tasks, on items where FP16 itself had partial credit, e.g. qasper +4.4 points from such items at 5.155 GiB (C-0081).
## Current hypotheses
- C-0041 (compression corrects FP16 errors outside TREC coarse): parked. E-0014's outcome was unresolved, and the descriptive counts lean against it.
- C-0047 (the knapsack wins by preserving FP16-correct answers): its registered falsifier fired, but only through empty cells, and not in the larger same-hardware frame. It is proposed as refuted, pending the audit and the reviewer's agreement; otherwise parked.
- C-0048 (compression flips close FP16 decisions symmetrically): parked. There are no full-label FP16 scores on A100 to test it.
## Tried and dropped
- The archive split of exclusive wins (E-0014) cannot decide correction against preservation, because only 7 to 50 questions per HELMET task have FP16 answers on the same GPU type.
- C-0044 (obsolete value returned) and C-0045 (early stop after a correct prefix) were parked earlier.
## Open questions and next step
We don't know whether the knapsack's graded-task gains (partial-credit items) reflect better answers than FP16 or just less damage. The cheapest check is a per-item CPU re-read of stored qasper and samsum outputs against FP16. An FP16 HELMET-200 replay (about 6 A100 GPU-hours) is worth running only if another thread needs it, or if a CPU power check first shows it could settle C-0041. Until then, this diagnostic thread is parked in favour of the search-metric and search-method threads.
~~~

## Vote
- E-0014's registered outcome leaves C-0041 unresolved: there are too few aligned FP16 items, and the fraction contrast cannot be bounded.
- The descriptive counts lean against C-0041 (lower or equal FP16-wrong share for the knapsack at both targets). The registered replay (about 6 GPU-h) is therefore unlikely to change the picture.
- C-0047 meets its falsifier as written, but through degenerate cells. I am proposing refuted and flagging the fragility for the reviewer.
- C-0048 has no usable data.
- The charter and the 12-03 directives rank metric and method threads above diagnostics. The best use of this thread is to stop, and to let C-0080 and C-0081 inform the metric threads: an FP16-referenced metric may be wrong on graded partial-credit tasks rather than on corrected errors.
- I escalate (non-blocking) because the results folder has no audit or engine verdict.

```vote
next: STOP
focus: [C-0041, C-0047, C-0048]
reason: "E-0014 (archive split of knapsack vs s0le exclusive wins by FP16 correctness) could not decide whether compression corrects FP16 errors, and its descriptive counts lean against it; park this diagnostic thread and free effort for search-metric and search-method threads."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: [C-0041, C-0048]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: true
escalate_reason: "E-0014 finished (0 GPU-hours), but its results folder has no Codex audit file and no engine verdict, and its summary page still says 'not run yet'. Please check that the audit ran before any claim status changes are applied. Note also that C-0047's refutation rests on empty cells and does not hold in the larger same-hardware frame."
```