# Chapters

Newest first. A chapter is the iterations one digest summarizes. [← research status](../HISTORY.md)

<a id="chapter-28"></a>
## Chapter 28: Iterations 136–136

_iterations 136–136_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0136](../iterations/0136-S7/) ⚠ | S7 run experiment · T20 | E-0043 (joint versus independent-head value screen) cannot run as registered. On fresh 16K-token lookup prompts, cutting the value cache from 8 to 2 bits in the 9 layers that read the answer changes exact match only from 0.92 to 0.90 (100 items). The preregistered known-answer test needed a gap of at least 0.20. | A | E-0043 audit FAIL |

<details><summary><b>0136</b> · S7 run experiment → A · T20 · brief</summary>

**What changed.** E-0043 (joint versus independent-head value screen) cannot run as registered. On fresh 16K-token lookup prompts, cutting the value cache from 8 to 2 bits in the 9 layers that read the answer changes exact match only from 0.92 to 0.90 (100 items). The preregistered known-answer test needed a gap of at least 0.20.

**What was run.** Both value-error screens were computed on the full-precision Qwen3-8B. They differ in whether the heads that share a cached value row are scored separately or together. The text was two independent sets of 16 public wikitext windows, and the 400 highest-memory archive configurations near the 5.155 and 5.762 GiB caps were scored. A check on 20 calibration lookup items found 9 layers that attend strongly to the answer record. Equal-memory pairs where the two screens disagree were then frozen. Last, a known-answer pair (2-bit versus 8-bit value cache in the answer-reading layers) was scored on 100 calibration lookup items.

**Result.** No prediction could be tested. The known-answer gap was +0.02 exact match (95 percent interval −0.02 to 0.06) against the required 0.20. The value error on the gold rows was 0.248 at 2 bits versus 0.000078 at 8 bits, so the bits were applied. The mean gold-versus-rival logit margin rose from 3.589 to 3.859. Only one eligible disagreeing pair exists, at 5.762 GiB. At 5.155 GiB the 5 disagreeing pairs differ only in layers that do not read the answer.

**Checks.** The one-item checks passed and the screen self-checks passed (error falls with bits; the joint value stays between 0 and 4 times the independent value). The known-answer test failed. Deviations: the one-item check ran inside the main job because of the queue, and the screens are per-layer tables computed on the full-precision model.

**Caveats.** The known-answer test used one base configuration, one decoding run and 100 items. The base already uses 2-bit value cache in most other layers. A cancelled job is still billed at 0.33 GPU-hours in the job log. A redesign needs a judge whose exact match responds to value error, or the logit margin as the primary measure.

_E-0043 executed by claude. Codex audit: FAILED after 1 round(s); compute 1.29 GPU-h (self_reported). Interpretation happens in S8._

</details>

<a id="chapter-27"></a>
## Chapter 27: Iterations 131–135

_iterations 131–135_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0135](../iterations/0135-S7/) | S7 run experiment · T18 | Nothing new was measured. The crash in this fix round is an old failure that has already been resolved. | A | E-0036 audit pass (1 fix) |
| [0134](../iterations/0134-S7/) | S7 run experiment · T17 | Nothing new. The reported crash was in a diagnostic script from the previous round and had already been fixed and rerun successfully. | A | E-0032 audit pass (2 fix) |
| [0133](../iterations/0133-S7/) | S7 run experiment · T15 | E-0028 (packing-swap reversal screen) was rerun with the keys to move chosen specifically to widen the answer block's key range. The best widening this achieved was 1.139 times, against a required 2 times. The 2-bit-key allocation stayed behind the 4-bit-key allocation in every layout. | A | E-0028 audit pass (1 fix) |
| [0132](../iterations/0132-S7/) | S7 run experiment · T16 | Nothing new was measured. E-0041 (one-edit repair from the next larger memory cap) still has 0 matched pairs in 798 round-and-cap slots. This round fixed only how the withheld decision values are recorded, so the engine's file check passes. | A | E-0041 audit pass (2 fix) |
| [0131](../iterations/0131-S7/) | S7 run experiment · T16 | Nothing new this round. The reported crash was already fixed before the full run, so the E-0040 (batch gain at deployment memory caps) results stand as reported. | A | E-0040 audit pass (1 fix) |

<details><summary><b>0135</b> · S7 run experiment → A · T18 · brief</summary>

**What changed.** Nothing new was measured. The crash in this fix round is an old failure that has already been resolved.

**What was run.** No rerun. The failed job (1717990) was the engine's first one-document check. It ran before the probe script had been written, so Python could not open the file. The script now exists, and every later job finished successfully, including the one-document check and the full 16-document run.

**Result.** The earlier results stand. The joint key-bits-and-prune-depth choice lowered attention-output error by 54.5% with the final mask on and 53.8% with it off, across 8 held-out documents in one deterministic run. The prereg predicted at least 10% with the mask on and below 5% with it off.

**Checks.** All three sanity checks passed in the full run, and 144 of 144 comparisons with the real cache matched exactly. I ran the engine's file check on these results earlier, and it passed. I did not rerun it this round.

**Caveats.** The probe file is not present under the `/NAS/SJ/actquant/search/` path named in the old error, but later jobs found and ran it, so this does not block anything. Recorded compute is 2.41 of 3 GPU-hours, including 1.25 hours logged for a cancelled job that was mostly queue waiting.

_E-0036 executed by claude. Codex audit: PASSED after 2 round(s); compute 0.375 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0134</b> · S7 run experiment → A · T17 · brief</summary>

**What changed.** Nothing new. The reported crash was in a diagnostic script from the previous round and had already been fixed and rerun successfully.

**What was run.** No new jobs. I checked the job records: the failed diagnostic (rc 1) was rerun after adding the missing `__file__` definition (rc 0). The second diagnostic and the main probe do not have the problem.

**Result.** Unchanged. The float16 reference scores 0.984 on the 32 pilot bundles, above the 0.97 gate limit, so the registered outcome is HOLD. The pooled concordance gain over measured J is −0.022 against a predicted gain above +0.05, with a 95% upper bound of 0.130. The bridge gain is −0.014. This covers 25 configurations, 128 bundles and seed 95. No win or kill row passes.

**Checks.** The engine precheck passes. The known-answer, token-boundary and rescoring checks from earlier still stand.

**Caveats.** Recorded compute (about 34 GPU-hours) exceeds the 16 GPU-hour cap. The full run was executed under the earlier bfloat16 gate. Questions shared between LongBench and HELMET are not linked in the bootstrap.

_E-0032 executed by claude. Codex audit: PASSED after 3 round(s); compute 1.59 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0133</b> · S7 run experiment → A · T15 · brief</summary>

**What changed.** E-0028 (packing-swap reversal screen) was rerun with the keys to move chosen specifically to widen the answer block's key range. The best widening this achieved was 1.139 times, against a required 2 times. The 2-bit-key allocation stayed behind the 4-bit-key allocation in every layout.

**What was run.** The run used 100 new synthetic key-value lookup prompts of about 16,000 tokens on Qwen3-8B. It compared two allocations at the same memory of about 5.76 gibibytes:
- 4-bit keys;
- 2-bit keys with more 4-bit weight layers.

Both used 4-bit values. Each prompt was scored in three layouts: no swap (the baseline), extreme keys moved away from the answer's block, and extreme keys moved into it. In each layer, 8 tokens were picked one at a time. Each pick was the token that most widens the answer block's key range, in the quantizer's own rotated coordinates. The choice was made once from the unquantized model and reused for every allocation and layout. The widening was checked on the first 10 prompts before the other 90 were scored. There was one greedy run per prompt.

**Result.**
- Key-range widening: 1.139 times on average, between 1.119 and 1.161 per prompt. The prediction was above 2 times. The first 10 prompts gave 1.136, and the selection itself predicted about 1.148.
- Exact match, 4-bit keys: 97% in all three layouts.
- Exact match, 2-bit keys: 80% with no swap, 80% moved away, 74% moved in.
- Reversal score: −17 points, with a lower 95% bound of −26 points. The prediction was above +10.
- The "no material reversal" kill check is not applicable, because the widening stayed below 2 times.
- Unquantized model: 99% exact match.

**Checks.** All five sanity tests passed: a planted spike affected only its own block, shuffling within a block changed nothing, the probe matched the repository's cache exactly, the two allocations were 0.0047 gibibytes apart, and the unquantized model scored 99%. The analysis confirmed that the frozen choice was used and that the swap replaced exactly the intended filler slots. The engine's file check passes, and the summary page was rebuilt.

**Caveats.** There is one deterministic run per prompt. The results without a swap were reused from the first run. Graphics-processor use is 7.9 of the 10 hours allowed, including 0.57 hours logged for three jobs that were cancelled before they ran.

_E-0028 executed by claude. Codex audit: PASSED after 2 round(s); compute 0.88 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0132</b> · S7 run experiment → A · T16 · brief</summary>

**What changed.** Nothing new was measured. E-0041 (one-edit repair from the next larger memory cap) still has 0 matched pairs in 798 round-and-cap slots. This round fixed only how the withheld decision values are recorded, so the engine's file check passes.

**What was run.** No new experiment jobs. I regenerated the result files so that both decision metrics are recorded as 0 for each of the two trajectories. Each entry notes that 0 means "not established because there were no matched pairs", not a measured negative.

**Result.** Both predictions (repairs set at least one more record on each trajectory; no positive advantage on either) stay unmet. The outcome stays "sparse matches, keep the claim hypothesized". The baseline is the direct edit of the tight-cap best allocation, and there is one seed-0 run per model.

**Checks.** The engine's file check passes. The known-answer test and the input-integrity checks passed earlier and are unchanged. The one deviation: the preregistration says to withhold the values, and I wrote 0 so the engine can read them.

**Caveats.** A 0 here is "not established", not a negative result, and an automated reader could mistake it for one. The result reflects how these two logged searches generated proposals, and there is only one run per model.

_E-0041 executed by claude. Codex audit: PASSED after 3 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0131</b> · S7 run experiment → A · T16 · brief</summary>

**What changed.** Nothing new this round. The reported crash was already fixed before the full run, so the E-0040 (batch gain at deployment memory caps) results stand as reported.

**What was run.** No new run. I confirmed that the crash came from the sanity-test printout failing to write a NumPy true/false value as text. The fix was already in the script that produced the full replay of 199 Llama-3.1-8B and 200 Qwen3-8B rounds.

**Result.** Unchanged. The decision is withheld because the Llama target at 5.762 GiB is already in the starting rows. Joint cap gain missed two targets and tied the fastest comparator in the third, with a lead of 0 evaluations.

**Checks.** The full replay finished with exit code 0 and all sanity and input checks passed. The engine's file check passes.

**Caveats.** There is one trajectory per model and no repeat runs. Deviations are as listed in the report.

_E-0040 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

</details>

<a id="chapter-26"></a>
## Chapter 26: Iterations 126–130

_iterations 126–130_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0130](../iterations/0130-S7/) | S7 run experiment · T13 | Nothing about the result changed. The reported crash came from the engine's first automatic try of the one-item command, which ran before the script existed. The registered command now runs cleanly. | A | E-0039 audit pass (1 fix); graveyard G-0163 |
| [0128](../iterations/0128-T20-S2/) | S2 find problems · T20 | Nothing new: the value-sharing question (C-0136, whether four query heads sharing one cached value row make per-head screening discard better allocations) stays parked, and its closure is now stated more carefully. | STOP | – |
| [0127](../iterations/0127-T20-A/) | A analyze results · T20 | We now know, from an audited code trace, that no past search in this project screened value-cache settings per head, so the shared-value-error question cannot have changed any past result. | S2 | +C-0143; parked C-0136,C-0141; graveyard G-0162 |
| [0126](../iterations/0126-S7/) | S7 run experiment · T20 | The trace now follows how the s0le configurations were actually chosen. That path also has no per-head value-cache screen: the count is 0, the same as before. | A | E-0042 audit pass (1 fix) |

<details><summary><b>0130</b> · S7 run experiment → A · T13 · brief</summary>

**What changed.** Nothing about the result changed. The reported crash came from the engine's first automatic try of the one-item command, which ran before the script existed. The registered command now runs cleanly.

**What was run.** I reran the one-item command exactly as registered, including the library install step, on a CPU node. I did not rerun the full certificate run, because the script is unchanged since then.

**Result.** The outcome is the same as in the earlier report. No exact compound exchange exists at the 5.762 GiB incumbent, so both arms keep the same configuration. The lower and upper bounds on the six-task gain are both exactly 0 percentage points, against the prediction of a lower bound above 2 points to win and an upper bound below 2 points to kill. One search seed; 0.0 GPU-hours used.

**Checks.** The toy-example test passed, and the engine's file check passes. No new deviations from the prereg.

**Caveats.** The earlier caveats stand. The certificate covers one starting configuration, one cap, at most four cache changes and exact byte balance only. The failed pre-run charged 0.054 GPU-hours.

_E-0039 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0128</b> · S2 find problems → STOP · T20 · brief</summary>

**What changed.** Nothing new: the value-sharing question (C-0136, whether four query heads sharing one cached value row make per-head screening discard better allocations) stays parked, and its closure is now stated more carefully.

**Question.** After an audited trace found no per-head value screen in any past search, does this thread still hold a problem that outsiders would care about, or does a neighbouring one exist?

**Result.** No new problem. The audited trace (E-0042) shows no past search in this project could have been affected by per-head value screening. Outside work does score value error per layer or per head, for example papers on multi-agent KV bit allocation and 1-bit KV quantization. Whether combining heads' value errors changes a real allocator's choice is open, but no search here uses such a screen. The comparison experiment E-0043 (independent-head versus joint screens at equal memory) is still running. Its results are diagnostic only and cannot reopen the question. Every other candidate was already in the ledger, belonged to another thread, or was out of scope.

**Why we think so.** Reasoning from the ledger plus the audited trace for the project's own paths. I fetched three outside papers to confirm they exist, but I did not verify the head-averaging detail in one of them, which comes from the other model's reading. This is not an experiment. One caveat: the trace used a later code snapshot for one archive.

**What would prove it wrong.** A candidate that names its closest published work, what that work leaves open and who would act, and that is not already in the ledger or graveyard. A future search that adopts per-head value options would also reopen it.

**Disagreements.** None remain: I accepted both of the other model's issues.

**Next.** End this thread and return to the main scout. The only outstanding item is E-0043, which is already running. The cost is 0 additional GPU-hours.

_Written by claude, checked by codex — not approved by the review (codex); read with care._

</details>

<details><summary><b>0127</b> · A analyze results → S2 · T20 · brief</summary>

**What changed.** We now know, from an audited code trace, that no past search in this project screened value-cache settings per head, so the shared-value-error question cannot have changed any past result.

**Question.** Qwen3-8B shares one cached value row among four query heads. Did any non-knapsack search discard a good value-cache setting by scoring heads independently?

**Result.** No. We read the code and the stored search archives of the s0le pick and the other non-knapsack searches. All of them score whole layers or the whole model. None of about 25,000 stored candidates carries a per-head setting. The per-head code exists but was added after the main run and was never used.

**Why we think so.** Tested by an audited, read-only trace (second audit round passed). One caveat: the main run was checked against a slightly later copy of the code, which is why we rely on the stored archives too.

**What would prove it wrong.** Any stored candidate with a per-head setting, or a recorded search with the per-head routing term switched on.

**Disagreements.** None noted. The second model's reading should be checked at the gate before the status change is applied.

**Next.** Park this thread and return to the scout for new search-metric or search-method gaps. Cost is 0 GPU-hours.

_Written by claude, checked by codex._

</details>

<details><summary><b>0126</b> · S7 run experiment → A · T20 · brief</summary>

**What changed.** The trace now follows how the s0le configurations were actually chosen. That path also has no per-head value-cache screen: the count is 0, the same as before.

**What was run.** A read-only trace of how s0le was chosen. The selection script picks from the bo3 search archive. That archive draws its key/value settings as whole units from a re-scored pool, which came from a first-stage key/value search. A small script read all three archives and counted any per-head settings.

**Result.** No per-head value screens were found, as predicted if C-0142 (no per-head value screen is active) is true. None of the entries in the three archives (10520, 5196 and 9767) has per-head precision. Every value setting is per layer (36 entries). The per-head routing term was switched off in all three runs. There were no seeds, because this is a diagnostic. The baseline does not apply.

**Checks.** The sanity check passed: the layer-wise knapsack measurement was located in the code. The engine's file check passed. Deviations: the project-notes pointer was not added, one script was searched rather than read in full, and the small trace script was not run through the job command.

**Caveats.** The bo3 run (14 November) was checked against newer copies of its code, because the exact version that ran was not kept. The recorded run settings and archive contents were used instead. Per-head precision code exists but was added on 30 November, after these runs.

_E-0042 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (self_reported). Interpretation happens in S8._

</details>

<a id="chapter-25"></a>
## Chapter 25: Iterations 121–125

_iterations 121–125_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0122](../iterations/0122-T20-P/) | P propose · T20 | The question about shared value errors (C-0136) now has a decisive test design that compares two ways of scoring value settings on complete answers, replacing a ratio measurement that could not decide anything. | A | +C-0141,C-0142; prereg E-0042; prereg E-0043; graveyard G-0160,G-0161 |

<details><summary><b>0122</b> · P propose → A · T20 · brief</summary>

**What changed.** The question about shared value errors (C-0136) now has a decisive test design that compares two ways of scoring value settings on complete answers, replacing a ratio measurement that could not decide anything.

**Question.** Four query heads read the same cached value in Qwen3-8B. Could a score that treats the heads independently pick the worse of two equal-memory allocations?

**Result.** Two experiments are queued. The first is a zero-GPU code and manifest check of whether any non-knapsack search actually uses a per-head value score. If none does, the idea is parked. If one does, a second experiment takes two byte-matched pairs of configurations on which the independent and the joint score choose opposite members. It compares them on 400 fresh lookup questions each at 16K tokens, about 12 GPU-hours at most.

**Why we think so.** Reasoning only, plus two papers that give the pieces separately. Nobody we found compares the two scores on complete answers. A reviewer showed our earlier ratio test could not decide, so we dropped it.

**What would prove it wrong.** If both pairs show a joint-choice gain below 3 points at the upper end of the 95 percent interval, the idea is dead. A per-head score absent from the code also parks it.

**Disagreements.** None open. The reviewer's three issues were accepted, with the alignment control kept secondary because it needs new code.

**Next.** Run the zero-GPU check first, then the pair test (up to 12 GPU-hours).

_Written by claude, checked by codex._

</details>

<a id="chapter-24"></a>
## Chapter 24: Iterations 116–120

_iterations 116–120_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0119](../iterations/0119-T16-P/) | P propose · T16 | We prioritized joint batch selection at deployment memory limits and one-edit repair from a larger allocation. | A | +C-0139,C-0140; prereg E-0040; prereg E-0041 |
| [0118](../iterations/0118-T13-P/) | P propose · T13 | The archive lacks the matched allocations needed to isolate layer placement, and the review identified cap-fill repair as the comparison for coordinated moves. | A | +C-0134,C-0135; prereg E-0038; prereg E-0039 |
| [0117](../iterations/0117-S2/) | S2 find problems | The draft’s four questions narrowed to one research gap about shared cache values, plus checks that belong to existing work. | S2 | +C-0136,C-0137,C-0138 |
| [0116](../iterations/0116-T14-A/) | A analyze results · T14 | Nothing new was learned about redundant evidence: the one test we ran (E-0027, a pilot with a second copy of the answer in a 16K prompt) failed its audit and could not measure what it was meant to. | STOP | +C-0127; parked C-0098,C-0099,C-0100,C-0101 |

<details><summary><b>0119</b> · P propose → A · T16 · brief</summary>

**What changed.** We prioritized joint batch selection at deployment memory limits and one-edit repair from a larger allocation.

**Question.** Can either method spend complete calibration evaluations more effectively when choosing weight precision, key and value cache precision, and pruning together?

**Result.** C-0139 (batch gain at deployment caps) tests whether a shared shortlist recovers archived target scores with fewer evaluations at 5.155 and 5.762 gibibytes. C-0140 (one-edit repair from larger cap) tests whether changing one setting in a larger-cap incumbent yields more tight-cap records than mutating the tight-cap incumbent at identical memory.

**Why we think so.** The case for both methods is reasoning only. Verified papers establish related batch acquisition and evolutionary compression methods. C-0133 (full archived gain from cap proximity) is an exploratory result from one Qwen3-8B trajectory whose replay failed formal audit. It motivates a control based on unused memory.

**What would prove it wrong.** Batch selection loses its case if it saves evaluations in none of the informative target comparisons. Repair loses its case if informative matched comparisons show that tight-cap mutation matches or beats it on both trajectories.

**Disagreements.** One model originally prioritized testing whether cap proximity transfers. The other prioritized evaluation count to the target scores. The final design reports both timing and within-round gain.

**Next.** Run two archive tests in up to three central processing unit job-hours and zero graphics processing unit hours. We do not know yet whether exact-byte repair matches are common enough to decide the comparison. Counting them is the first check.

_Written by codex, checked by claude._

</details>

<details><summary><b>0118</b> · P propose → A · T13 · brief</summary>

**What changed.** The archive lacks the matched allocations needed to isolate layer placement, and the review identified cap-fill repair as the comparison for coordinated moves.

**Question.** Can a fixed-cost search find better joint weight, cache and pruning allocations by measuring layer dependencies or by coordinating changes that balance memory bytes?

**Result.** Two tests are ready for feasibility checks at 5.762 gibibytes. One holds precision counts fixed and compares measured dependencies with groups matched for layer depth and function. The other compares compound exchanges with ordinary proposals that use their remaining memory through greedy repair.

**Why we think so.** E-0030 (audited precision-profile census) found zero profiles as rare as either structured reference in 4,096 uniform draws per cap. Verified papers establish related techniques. The expected accuracy gains are reasoning only.

**What would prove it wrong.** An upper confidence bound below two percentage points on the fresh six-task average would rule out the gain sought from either tested method. Identical locked configurations would settle the exchange comparison without running the model.

**Disagreements.** One model proposed using archived scores to rule out dependency-guided placement. The archive has no pair with matching precision counts in either target band. It can check feasibility, and fresh questions can judge accuracy.

**Next.** Allow up to three central processing unit hours across both checks and up to 22 graphics processing unit hours across both accuracy tests. The lookup source and shuffle audit tasks remain open.

_Written by codex, checked by claude._

</details>

<details><summary><b>0117</b> · S2 find problems → S2 · brief</summary>

**What changed.** The draft’s four questions narrowed to one research gap about shared cache values, plus checks that belong to existing work.

**Question.** Can measuring attention heads individually cause a search to discard the better compression allocation at the same memory cap?

**Result.** Several attention heads can read the same quantized cache value. Their errors can reinforce or cancel after projection. We don’t know yet whether that changes which allocation gives more correct complete answers. The archived lookup comparison also remains unresolved because it saved only the first generated token.

**Why we think so.** Verified papers establish the shared-value geometry. The effect on allocation ranking is reasoning only. An audited random-allocation trial found zero of 20 draws per cap matching the knapsack at 5.155 and 5.762 gibibytes on its fixed panel. The best score achievable by structured search remains unknown.

**What would prove it wrong.** After verifying that multiple heads read the same perturbed value, obtain paired complete-answer results precise enough to rule out the predicted ranking disagreement in both frozen pairs.

**Disagreements.** The reviewer favored a larger sample to judge the achievable ceiling. We retain the coverage question in the ongoing search thread, where the comparison can hold evaluation cost fixed.

**Next.** Design the shared-value test in its own thread. Time one controlled item before committing to the scored pilot, provisionally estimated at 8–12 graphics processing unit hours. Review the locked shuffle audit using existing records at zero graphics processing unit hours.

_Written by codex, checked by claude — not approved by the review (claude); read with care._

</details>

<details><summary><b>0116</b> · A analyze results → STOP · T14 · brief</summary>

**What changed.** Nothing new was learned about redundant evidence: the one test we ran (E-0027, a pilot with a second copy of the answer in a 16K prompt) failed its audit and could not measure what it was meant to.

**Question.** When the answer appears twice in a long prompt, does the ranking of two equal-memory compressed models change: one that compresses mainly the K/V cache, one that compresses mainly the weights?

**Result.** No answer. The K/V-compressed model scored 0 exact matches on all 30 items in every condition, so a reversal was impossible to measure. The uncompressed model scored only 0.31 to 0.37 because its verbose answers defeat the exact-match parser. The weight-compressed model rose from 0.23 to 0.53 with two copies, but that is 30 items, unaudited and read through a suspect scorer, so we do not use it.

**Why we think so.** The raw numbers from an unaudited pilot; the run failed its audit, and the PI accepted the failure.

**What would prove it wrong.** Reading the raw uncompressed-model answers and finding that most are plainly wrong, not just verbose, would change our reading of the scorer problem.

**Disagreements.** None. This is a single-author stage with no second reviewer yet.

**Next.** We propose parking this thread (about 0 GPU-hours). It is a diagnostic of benchmark behaviour, not a new search metric or method, which is the charter goal. A redesign would need a stated metric or method that the answer changes.

_Written by claude (owner, no review this stage)._

</details>

<a id="chapter-23"></a>
## Chapter 23: Iterations 111–115

_iterations 111–115_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0115](../iterations/0115-T18-A/) ⚠ | A analyze results · T18 | An audited experiment refuted the idea that a pruning mask built from other documents' query statistics prices ThinK channel pruning better than the document's own prompt. One hypothesis remains live in the pruning–quantization thread. | A | +C-0129,C-0130,C-0131; killed C-0124; graveyard G-0158,G-0159 |
| [0114](../iterations/0114-T16-A/) | A analyze results · T16 | Allocation coverage failed its numerical test, and an exploratory check found that memory-cap proximity recovered every archived improvement with half the evaluations. | P | +C-0132,C-0133 |
| [0113](../iterations/0113-T13-A/) | A analyze results · T13 | An audited census showed that uniform sampling of layer assignments almost never reaches precision counts as rare as those used by corrected grid and the existing search pick. | P | +C-0128 |

<details><summary><b>0115</b> · A analyze results → A · T18 · brief</summary>

**What changed.** An audited experiment refuted the idea that a pruning mask built from other documents' query statistics prices ThinK channel pruning better than the document's own prompt. One hypothesis remains live in the pruning–quantization thread.

**Question.** Does a ThinK key-channel mask built from query statistics pooled on other documents give lower attention-output error on later tokens than a mask built from the same document's full prompt? And does it change which key bit width and prune depth win under a fixed byte budget?

**Result.** No. E-0037 (transferred-versus-full-prompt mask probe; Qwen3-8B, 8 held-out long gov_report documents) measured full-prompt error divided by transferred error at 0.998, with a 95 % interval of 0.983–1.015. This is the median over 36 layers, at 2-bit keys and 64 pruned channels. The win needed 1.08, and the kill line was 1.03. No layer changed its chosen option. Side findings:
- The two masks prune quite different channels but give almost the same error.
- Under a cap equal to the 3-bit unpruned cache, no layer ever chose 2-bit keys.
- ThinK's own last-32-query mask looked about 4 % worse at shallow depths, but it was scored at lower numeric precision, so this is unconfirmed.

**Why we think so.** Tested by an audited experiment (one deterministic run, 8 documents × 64 queries; all sanity checks passed; both models recomputed the numbers).

**What would prove it wrong.** A ratio of at least 1.08 at much longer decode distances, longer contexts or across tasks. None of these was tested.

**Disagreements.** None. Both models read the result as a refutation and keep ThinK's own mask comparison as secondary.

**Next.** Analyze E-0036 (does pruning delete 2-bit key quantization noise), already running at no extra cost. Close this thread if it also misses.

_Written by claude, checked by codex._

</details>

<details><summary><b>0114</b> · A analyze results → P · T16 · brief</summary>

**What changed.** Allocation coverage failed its numerical test, and an exploratory check found that memory-cap proximity recovered every archived improvement with half the evaluations.

**Question.** Could we recover the calibration gain from 50 compression proposals by evaluating only 25, using diversity to choose them?

**Result.** In E-0034 (half-batch compression-search replay), allocation coverage recovered 34.95% of the gain overall and 9.15% late, versus 70.34% and 85.96% for ranking by historical scores. Even its most favorable overall comparison after removing one round was 18.71 percentage points behind. Selecting the 25 proposals with the least unused memory below a feasible cap recovered 100% in both slices in an exploratory calculation.

**Why we think so.** The figures were independently reconstructed from one archived trajectory. The formal audit remains failed because the checker treated 520 initial evaluations as independent trajectories. The cap-proximity result was discovered after examining the replay.

**What would prove it wrong.** A separate trajectory where the frozen cap-proximity rule recovers no more gain than uniform selection would falsify the proposed enrichment there.

**Disagreements.** No second-model verdict is available. The engine withheld its verdict even though the raw numbers meet the numerical kill rule.

**Next.** Preregister an independent archive test at zero graphics processing unit hours. Use cap proximity as the control before deciding whether allocation locality warrants a live test. Complete the already approved re-audit separately.

_Written by codex (owner, no review this stage)._

</details>

<details><summary><b>0113</b> · A analyze results → P · T13 · brief</summary>

**What changed.** An audited census showed that uniform sampling of layer assignments almost never reaches precision counts as rare as those used by corrected grid and the existing search pick.

**Question.** How often does uniform placement reach those precision counts within 0.05 gibibytes of each memory cap?

**Result.** In E-0030 (precision-profile rarity census), none of 4,096 draws per cap reached a profile as rare as either reference at 5.155 or 5.762 gibibytes. Each 95% upper bound was 0.094%, below the registered 10% cutoff. C-0094 (what limits fixed-cost joint compression search) stays open.

**Why we think so.** The audit passed and a read-only replay reproduced the counts. At 5.762 gibibytes, only three draws used as much memory as corrected grid. We do not know yet whether changing the proposal distribution improves answers at matched memory. The scheduler charged 0.753 graphics processing unit hours for the central processing unit computation, exceeding the registered zero graphics processing unit budget.

**What would prove it wrong.** An independently verified implementation of the same sampling law that places either primary reference at or above 10% with adequate precision would overturn the two-reference rarity conclusion.

**Disagreements.** The independent analysis agrees with the audit on the rarity decision. There is no second interpretation in this stage yet.

**Next.** Check a tighter byte band and inventory matched archive candidates in up to one central processing unit hour before designing a fresh task test.

_Written by codex (owner, no review this stage)._

</details>

<a id="chapter-22"></a>
## Chapter 22: Iterations 106–110

_iterations 106–110_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0108](../iterations/0108-S7/) | S7 run experiment · T18 | E-0037 (a key-pruning mask built from other documents' query statistics, compared with the same document's full-prompt mask) finished. On held-out continuation queries the two masks gave the same error: the error ratio was 0.998, and the memory-capped option choice did not change in any layer. | A | E-0037 audit pass |

<details><summary><b>0108</b> · S7 run experiment → A · T18 · brief</summary>

**What changed.** E-0037 (a key-pruning mask built from other documents' query statistics, compared with the same document's full-prompt mask) finished. On held-out continuation queries the two masks gave the same error: the error ratio was 0.998, and the memory-capped option choice did not change in any layer.

**What was run.** A probe on Qwen3-8B with quantized weights and rotated keys and values. It used 16 gov_report documents, each with an 8,192-token prompt and 64 continuation queries scored after it. It compared three ways to choose which key channels to prune: the last 32 prompt queries (what ThinK does), all prompt queries of the same document, and query statistics borrowed from other documents. Each was tested at 2, 3 and 4 key bits and 16 to 64 pruned channels of 128. Options were chosen under a common memory cap on documents 0–7 and scored on documents 8–15.

**Result.** At 2-bit keys and 64 pruned channels, the full-prompt mask's error divided by the borrowed-statistics mask's error was 0.998 (median over 36 layers; 95% bootstrap interval 0.983 to 1.015). This is one deterministic run over 8 evaluation documents, with no seeds. The prereg predicted at least 1.08 for a win and set 1.03 or below as the kill. Under the memory cap, the error reduction was 0.6% against the predicted 5% or more, and 0 of 36 layers chose a different option. Across the other bit widths and depths, the ratio stayed between 0.986 and 1.017.

**Checks.** All three sanity checks passed. A 16-bit run with no pruning had zero error. The parity check against the real cache had matching masks and keys, and an attention-output relative error of at most 0.00022 against a 0.001 limit. In the planted 8-channel case, the scorer picked the mask that enumeration found best. The first attempt had failed parity because the probe did not reproduce the cache's handling of values, and its outputs are superseded. Deviations: the byte cap was taken from the sibling experiment because the prereg did not define it, and the one-item check ran at the same time as the full run.

**Caveats.** Only 8 evaluation documents at one context length were used. No layer chose a 2-bit option under the cap, so the primary 2-bit ratio describes options the allocator did not use.

_E-0037 executed by claude. Codex audit: PASSED after 1 round(s); compute 0.716 GPU-h (measured). Interpretation happens in S8._

</details>

<a id="chapter-21"></a>
## Chapter 21: Iterations 101–105

_iterations 101–105_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0105](../iterations/0105-S7/) ⚠ | S7 run experiment · T16 | Nothing in the results. The engine's file check again flagged that each of the three decision indicators has 1 unit where it expects 520. I explained the mismatch in the report and did not rerun anything. | A | E-0034 audit FAIL (2 fix) |
| [0104](../iterations/0104-T18-P/) | P propose · T18 | The pruning-axis tests were redesigned so they can return a verdict and now judge a real allocation choice, not a layer count. | A | prereg E-0036; prereg E-0037 |
| [0103](../iterations/0103-T19-D/) | D design experiment · T19 | The input checker now accepts the host paths for the replacement of E-0033 (the skipped-position calibration test), and the automatic smoke command has code it can run as soon as the ticket is created. | A | prereg E-0035 |
| [0102](../iterations/0102-T19-A/) | A analyze results · T19 | E-0033 (the skipped-position calibration test) stopped at input admission before using any graphics processing unit time. | D | – |

<details><summary><b>0105</b> · S7 run experiment → A · T16 · brief</summary>

**What changed.** Nothing in the results. The engine's file check again flagged that each of the three decision indicators has 1 unit where it expects 520. I explained the mismatch in the report and did not rerun anything.

**What was run.** The same CPU-only replay of one logged Qwen3-8B compression search as before: five policies each pick 25 of 50 proposals per batch, over 200 batches and ten memory caps.

**Result.** Unchanged. Allocation coverage recovered 35.0% of the available gain overall and 9.1% in late rounds. The score ranker, the best simpler policy, recovered 70.3% and 86.0%. The prereg predicted at least +10 percentage points of advantage over the best rival. Observed: −35.4 points overall and −76.8 points late. The largest overall advantage under any single-round deletion was −18.7 points, which meets the kill condition. This is one search trace, with no seeds to repeat.

**Checks.** All 22 sanity checks passed. The unit-count flag remains open and is reported as a deviation.

**Caveats.** The check takes the 520 in the Size line (seed evaluations) as a required unit count. The design has one pooled value per indicator, so the only way to reach 520 would be invented data. Variation between searches is unknown. The smoke-test job is recorded as using one GPU, but it ran on the CPU partition and used none.

_E-0034 executed by claude. Codex audit: FAILED after 3 round(s); compute 0.243 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0104</b> · P propose → A · T18 · brief</summary>

**What changed.** The pruning-axis tests were redesigned so they can return a verdict and now judge a real allocation choice, not a layer count.

**Question.** Does key-channel pruning (ThinK) remove some of the noise from low-bit key quantization, and does a mask built from other documents' queries beat the document's own full-prompt mask?

**Result.** We run two separate tests of about 1.5 GPU-hours each. Both replay the real decode cache. The first freezes a joint choice of key bit width and prune depth, and compares it with a simple policy under the same per-layer memory cap, with the final mask switched on and off. The second compares a transferred-query mask with the mask from the document's own full prompt, and checks whether it changes which option wins under the cap.

**Why we think so.** Reasoning only, from reading the cache code. No paper we verified studies either effect.

**What would prove it wrong.** The joint choice gains under 3% over the simple policy, and the transferred mask is within 3% of the full-prompt mask.

**Disagreements.** The reviewing model wanted the oracle and layer-count rules replaced. We accepted that, and kept leave-one-document-out calibration.

**Next.** Run both probes, then test any surviving rule on fresh items against knapsack and grid. We don't know yet whether the effect exists at the 3-bit keys the search usually picks.

_Written by claude, checked by codex._

</details>

<details><summary><b>0103</b> · D design experiment → A · T19 · brief</summary>

**What changed.** The input checker now accepts the host paths for the replacement of E-0033 (the skipped-position calibration test), and the automatic smoke command has code it can run as soon as the ticket is created.

**Question.** Can short prompts with a gap in their position indices choose a better Qwen3-8B compression allocation for longer prompts?

**Result.** The redesign compares two selectors on the same eight allocations at a 5.762-gibibyte cap. Both use 64 short queries with identical tokens. One inserts an 8,192-position gap. The two locked choices are judged on 128 independent dense queries.

**Why we think so.** The engine audit recorded zero jobs for the original attempt, and a read-only check reproduced the missing-path errors and cleared them with the corrected paths. Published work used altered positions for short-context calibration. Whether that improves the selected allocation’s dense answer accuracy remains untested.

**What would prove it wrong.** In this pilot, identical locked choices or a paired 95% upper confidence bound below zero for the skipped selector’s accuracy gain would reject the proposed improvement.

**Disagreements.** None recorded at this solo design stage.

**Next.** Run one instrumented query, then measure runtime on an NVIDIA A100 graphics processing unit. We don’t know yet whether the container checks will pass or the full comparison will fit the 24 GPU-hour cap.

_Written by codex (owner, no review this stage)._

</details>

<details><summary><b>0102</b> · A analyze results → D · T19 · brief</summary>

**What changed.** E-0033 (the skipped-position calibration test) stopped at input admission before using any graphics processing unit time.

**Question.** Can short prompts with long-distance position indices select a better Qwen3-8B compression allocation than the same prompts with ordinary positions?

**Result.** The engine rejected two input paths before launching a job. Both inputs exist at their host paths. We don’t know yet whether the engine accepts those paths or whether the checkpoint is visible inside the job container.

**Why we think so.** The engine audit recorded zero jobs, and a read-only host check found the two inputs. The hypothesis remains untested.

**What would prove it wrong.** Under the registered rule, identical allocation choices or a paired 95% upper confidence bound below zero for the skipped selector’s dense exact-match gain would reject improvement in this test.

**Disagreements.** None recorded for this analysis.

**Next.** Check admission with host paths at zero GPU-hours, then run the one-item smoke test. Use its timing to decide whether the full comparison fits the 24 A100 GPU-hour cap.

_Written by codex (owner, no review this stage)._

</details>

<a id="chapter-20"></a>
## Chapter 20: Iterations 96–100

_iterations 96–100_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0100](../iterations/0100-T16-D/) | D design experiment · T16 | The original replay stopped at admission, and a spot check of the archive showed that its late-round comparison could never meet the registered evidence requirement. | A | +C-0126; prereg E-0034 |
| [0099](../iterations/0099-T16-A/) | A analyze results · T16 | The half-batch replay stopped at admission, leaving the allocation coverage hypothesis untested. | D | – |
| [0098](../iterations/0098-T15-A/) | A analyze results · T15 | The archive counts for this thread are settled: wrong-record splices exist in random-allocation lookup failures, and no capped wrong answer had already been correct earlier. | A | +C-0118,C-0119; parked C-0111; graveyard G-0157 |
| [0097](../iterations/0097-T19-P/) | P propose · T19 | The proposed test now asks whether skipped positions improve the choice of compression allocation from a fixed pool. | A | +C-0122; prereg E-0033 |
| [0096](../iterations/0096-T18-P/) ⚠ | P propose · T18 | The pruning-axis gap now has three concrete, competing explanations. After review, the test also checks that a gain really comes from the mask step and not from something else. | P | +C-0123,C-0124,C-0125; 1 guard note(s) |

<details><summary><b>0100</b> · D design experiment → A · T16 · brief</summary>

**What changed.** The original replay stopped at admission, and a spot check of the archive showed that its late-round comparison could never meet the registered evidence requirement.

**Question.** Can choosing 25 of 50 compression proposals to cover distinct feasible allocations recover more calibration gain than simpler methods using the same number of complete evaluations?

**Result.** E-0031 (half-batch compression-search replay) launched no jobs. One Qwen3-8B trajectory has two productive late rounds at 5.155 gibibytes and one at 5.762 gibibytes, versus five required at each cap. The replacement asks whether coverage beats the strongest rival by at least 10 percentage points of available calibration gain across all ten caps, both overall and late.

**Why we think so.** The engine audit confirms the admission failure. I reproduced the archived minima at all ten caps and counted the rounds that improved them. We don’t know yet whether coverage beats the rivals. The cheapest check is the pooled replay.

**What would prove it wrong.** On a valid replay, a simpler policy matches or beats coverage overall even after the single-round deletion most favorable to coverage.

**Disagreements.** Independent review of the redesign is pending.

**Next.** Run a one-round smoke test, then the pooled replay. The budget is zero graphics processing unit hours and up to two hours of central processing unit job runtime for the full replay after the smoke test.

_Written by codex (owner, no review this stage)._

</details>

<details><summary><b>0099</b> · A analyze results → D · T16 · brief</summary>

**What changed.** The half-batch replay stopped at admission, leaving the allocation coverage hypothesis untested.

**Question.** Can selecting 25 of 50 proposals by how well they cover distinct feasible allocations recover more calibration improvement than simpler policies with the same evaluation count?

**Result.** E-0031 (half-batch compression-search replay) launched zero jobs and used zero GPU-hours. C-0120 (feasible allocation coverage improves batch yield) remains hypothesized.

**Why we think so.** The engine audit and execution record confirm the admission failure. The helper flagged as missing is readable at its absolute checkout path. We don’t know yet how the admission checker resolved the relative path. The cheapest check is to verify input paths in the admission environment.

**What would prove it wrong.** In a valid replay with enough productive rounds, the strongest equal-count rival would match or beat coverage on pooled recovery even after removing the round least favorable to coverage.

**Disagreements.** None with the engine’s no-verdict call. Independent scientific review is pending a result.

**Next.** Repair the input declaration and smoke-test setup, then replay without changing the scientific rule. Budget zero GPU-hours and up to two hours for the full central processing unit job after the smoke test.

_Written by codex (owner, no review this stage)._

</details>

<details><summary><b>0098</b> · A analyze results → A · T15 · brief</summary>

**What changed.** The archive counts for this thread are settled: wrong-record splices exist in random-allocation lookup failures, and no capped wrong answer had already been correct earlier.

**Question.** Among stored failures from 40 random allocations, how many lookup failures join the target record's start to another record's ending, and how many capped wrong answers were already correct at an earlier cutoff?

**Result.** 143 of 1,586 eligible lookup failures (9.0%) are verified splices, 7.7% at 5.155 GiB and 13.4% at 5.762 GiB. The knapsack allocation had none, but it had only one eligible failure. None of 3,178 eligible capped wrong answers scored correct at the first newline, first sentence end or first 32 tokens.

**Why we think so.** Tested by an audited experiment that passed its planted-case tests. It is a count on stored outputs and does not show a mechanism.

**What would prove it wrong.** A random-corruption null model that gives about 9% splices by chance would mean the count reflects shared record endings. Any verified early-correct capped answer would overturn the second count.

**Disagreements.** None yet. The other model reviews this only if a status change is gated.

**Next.** Wait for E-0028, the screen of whether sharing a key-quantization block reverses allocation order (C-0113), then analyze it. Cost: already running, at most 10 GPU-hours.

_Written by claude (owner, no review this stage)._

</details>

<details><summary><b>0097</b> · P propose → A · T19 · brief</summary>

**What changed.** The proposed test now asks whether skipped positions improve the choice of compression allocation from a fixed pool.

**Question.** C-0117 (whether compression rankings transfer across lengths) asks whether we can measure at a short physical length and still choose well for longer deployment prompts.

**Result.** Compare eight Qwen3-8B allocations under one 5.762-gibibyte cap. Both selection procedures use the same short tokens. One moves the tail to its long-context positions. Judge both choices on 128 fresh synthetic prompts that actually contain the intervening text.

**Why we think so.** Verified papers show that skipped positions can help models and attention indexers learn across longer distances. The claim that they improve compression rankings is reasoning only. We do not know yet whether the position change preserves the answer behavior that matters for selection.

**What would prove it wrong.** The two procedures choose the same allocation, or the skipped procedure’s choice reliably answers fewer dense prompts correctly.

**Disagreements.** The draft prioritized explaining a reversal between two allocations. The review favored testing whether the intervention helps rank a pool. The revised experiment measures both ranking agreement and the result of the actual choice.

**Next.** Check one instrumented query from each split to verify that rotary positions and physical cache offsets are handled separately. The full run is capped at 24 graphics processing unit hours.

_Written by codex, checked by claude._

</details>

<details><summary><b>0096</b> · P propose → P · T18 · brief</summary>

**What changed.** The pruning-axis gap now has three concrete, competing explanations. After review, the test also checks that a gain really comes from the mask step and not from something else.

**Question.** How do ThinK key-channel pruning and key-cache quantization combine layer by layer, and could that change which configurations win at equal memory?

**Result.** Three hypotheses:
- Pruning also deletes some of the quantization noise on the pruned channels, so at 2-bit keys moderate pruning lowers attention error and the best prune depth should depend on key bits.
- A mask built from query statistics pooled on other documents beats the mask fitted on the last 32 prompt tokens, which would be a cost our J search and the knapsack's tables cannot see.
- The two effects are independent at the tested settings.

One probe on 16 prose documents (about 1–3 GPU-hours) separates them. Our search pick prunes keys to the maximum in 26 of 36 layers at 4.548 GiB, but only in 18 and 9 layers at 5.155 and 5.762 GiB, with few of those at 2-bit keys, so the effect may matter less where the charter's test is.

**Why we think so.** The pipeline order comes from reading the code, and the reviewer's code reading adds details that the test will confirm. The mechanisms are reasoning only. An unaudited repository note shows a sign flip of the rotation-times-pruning effect at deep pruning. No paper found models either effect.

**What would prove it wrong.** Three or fewer of 36 layers show the 2-bit, mask-dependent gain, and the transferred mask is within 3% of the prompt-tail mask.

**Disagreements.** The reviewer wanted a stricter test and a mask that can be built before decoding. We adopted both. We kept one extra ungated comparison as a ceiling.

**Next.** Run the probe, then decide between a bit-conditioned prune rule and transferred-query pricing, each tested on fresh items against the knapsack and grid.

_Written by claude, checked by codex._

</details>

<a id="chapter-19"></a>
## Chapter 19: Iterations 91–95

_iterations 91–95_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0095](../iterations/0095-T17-P/) | P propose · T17 | The gate review expanded the passage-order proposal into a long-context test with a direct check on the copying and question-answering failures it aims to predict. | A | +C-0121; prereg E-0032 |
| [0094](../iterations/0094-T16-P/) | P propose · T16 | The replay now requires an advantage late in the search and at both target memory caps, even against a policy that predicts scores from earlier evaluations. | A | +C-0120; prereg E-0031 |
| [0093](../iterations/0093-S7/) | S7 run experiment · T13 | E-0030 (profile-rarity census) ran: at 5.762 GiB, none of 4,096 uniformly placed allocations had a precision-count profile as rare as the corrected-grid or s0le reference (rarity 0.0 for both, 95% upper bound 0.00094). | A | E-0030 audit pass |
| [0092](../iterations/0092-S7/) ⚠ | S7 run experiment · T14 | E-0027 (second-gold-copy test) now has its metrics files, built from the pilot data. The outcome is still inconclusive. | A | E-0027 audit FAIL (2 fix) |
| [0091](../iterations/0091-S7/) | S7 run experiment · T15 | E-0029 (a recount of stored lookup failures) was rerun after the audit fix. There are 143 confirmed "splices" in the random-allocation outputs, up from 126 before the fix. There are still 0 wrong answers that hit the response cap after already being correct at an earlier cut-off point. | A | E-0029 audit pass |

<details><summary><b>0095</b> · P propose → A · T17 · brief</summary>

**What changed.** The gate review expanded the passage-order proposal into a long-context test with a direct check on the copying and question-answering failures it aims to predict.

**Question.** Can judgments about the original order of ordinary passages help select a compressed model under a hard memory cap?

**Result.** Ask the model about both passage orders and exchange the answer labels. Compare that score with the existing prose-divergence metric on up to 25 eligible archived configurations. The longer prompts put distractors between the passages and the question so the model must retain the evidence.

**Why we think so.** Verified papers show that sentence order is a usable learning and prediction task. The link to compression quality is reasoning only. Earlier project results show that a related continuation score ranked configurations poorly, so the test explicitly checks for that failure pattern.

**What would prove it wrong.** Reject the proposal if the archival data rule out a five-percentage-point gain in correctly ordered configuration pairs, or if the score reliably ranks the copying and question-answering tasks worse than the existing metric.

**Disagreements.** The review proposed rejecting any compressed model score above the 16-bit reference. The final design requires a concurrent downstream loss before treating that pattern as a failure.

**Next.** Run the readability and timing check, then the complete archival test within 16 graphics-processing-unit hours. We do not know yet whether a successful result would transfer to fresh configurations.

_Written by codex, checked by claude._

</details>

<details><summary><b>0094</b> · P propose → A · T16 · brief</summary>

**What changed.** The replay now requires an advantage late in the search and at both target memory caps, even against a policy that predicts scores from earlier evaluations.

**Question.** C-0114 (multi-budget compression-search efficiency) asks whether the search can recover more of the available calibration improvement with fewer evaluations. In one Qwen3-8B run, 162 of 200 full batches improved no budget.

**Result.** C-0120 (feasible allocation coverage improves batch yield) tests whether evaluating 25 of 50 proposals chosen to represent distinct feasible allocations recovers at least 10 percentage points more available improvement than the best equal-cost rival. The threshold applies overall, late and late at both 5.155 and 5.762 gibibytes.

**Why we think so.** Verified papers establish diversity-based batch selection in other settings. We do not know yet whether nearby allocations have similar scores in this search. That mechanism is reasoning only. The cheapest check is the archived replay.

**What would prove it wrong.** The best rival matches or beats coverage on the pooled result even after removing the round most unfavorable to coverage.

**Disagreements.** The original proposal treated a pooled gain as enough to advance. The review showed how early gains could conceal a late tie. The revised test requires both.

**Next.** Replay one trajectory in up to two hours of central processing unit time, with zero graphics processing unit hours. A pass would justify a live search trial. Benchmark adoption requires fresh evaluation against knapsack and grid.

_Written by codex, checked by claude._

</details>

<details><summary><b>0093</b> · S7 run experiment → A · T13 · brief</summary>

**What changed.** E-0030 (profile-rarity census) ran: at 5.762 GiB, none of 4,096 uniformly placed allocations had a precision-count profile as rare as the corrected-grid or s0le reference (rarity 0.0 for both, 95% upper bound 0.00094).

**What was run.** For each of two memory caps (5.155 and 5.762 GiB), I drew 4,096 accepted placements uniformly within the 0.05 GiB band, with replacement. I compared the exact multinomial multiplicity of each placement's profile with that of the corrected-grid and s0le reference profiles. Two seeded random streams were used, one per cap. The job used the CPU only.

**Result.** The prereg predicted rarity percentiles below 0.10. The observed values are 0.0 for both references at 5.762 GiB and also at 5.155 GiB (0 of 4,096 in each case). The reference multiplicities, log10 95.4 and 98.3 at 5.762 GiB, sit far below the sampled median of about 167. Of the 20 archived uniform draws per cap, 2 have percentiles below 0.10.

**Checks.** The known-answer test passed: 4 placements, masses 1/4 and 3/4, percentiles 1/4 and 1, and exact band edges. All accepted samples matched their exact bytes and lay inside the band. There are no deviations from the prereg.

**Caveats.** Each cap used a single random stream, so the estimates are bounded only by sampling resolution (0 of 4,096). The first one-item prerun failed because the script did not yet exist, and a duplicate smoke job was left in the queue (harmless). Interpretation is left to the next stage.

_E-0030 executed by claude. Codex audit: PASSED after 1 round(s); compute 0.753 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0092</b> · S7 run experiment → A · T14 · brief</summary>

**What changed.** E-0027 (second-gold-copy test) now has its metrics files, built from the pilot data. The outcome is still inconclusive.

**What was run.** No new model runs. I wrote the result files from existing rows. fp16 exact match covers 400 items. The two compressed arms at the first memory budget cover 30 pilot items.

**Result.** fp16 exact match was 0.350, 0.370 and 0.3075 across the three conditions, against the required 0.90. The pilot gap between the cache-lean and weight-lean arms was −0.300 for one copy and −0.533 for two copies (30 items, one seed). The cache-lean arm scored 0.0 throughout. The sign did not reverse, so `reversal_resolved` is 0.

**Checks.** Pipeline checks passed. The fp16 accuracy check and the pilot gates failed, so the sanity flag stays false.

**Caveats.** The contrast values come from only 30 pilot items at a budget where the cache-lean arm is at its floor, and from a gate-failed setting. They must not be read as a verdict. The precheck still reports the size shortfall against the registered 400 items.

_E-0027 executed by claude. Codex audit: FAILED after 3 round(s); compute 18 GPU-h (self_reported). Interpretation happens in S8._

</details>

<details><summary><b>0091</b> · S7 run experiment → A · T15 · brief</summary>

**What changed.** E-0029 (a recount of stored lookup failures) was rerun after the audit fix. There are 143 confirmed "splices" in the random-allocation outputs, up from 126 before the fix. There are still 0 wrong answers that hit the response cap after already being correct at an earlier cut-off point.

**What was run.** A computer-processor-only census (no GPU) of the 42 stored E-0022 output files: 20 random bit allocations per budget plus the two knapsack allocations, 25,200 rows in total. A splice is a failed key-value lookup answer that starts with the first 8 characters of the correct value and ends with text found in exactly one other record. Each wrong answer that hit the response cap was re-scored when cut at the first newline, the first sentence end and the first 32 tokens. The knapsack allocation's outputs, counted the same way, are the comparison. The fix treats repeated copies of the same key-value record as one record instead of several.

**Result.** The prediction was more than 0 splices; observed:
- 95 of 1,228 eligible failures (7.7%) at budget 5.155
- 48 of 358 (13.4%) at budget 5.762
- 0 in the knapsack outputs

The prediction was more than 0 early-correct cap hits; observed 0 out of 3,162 eligible random-allocation cases and 0 out of 16 knapsack cases. There is a single census, so seeds do not apply.

**Checks.**
- The known-answer test passed. All 5 fake splices were found, each with the right other record. The new repeated-record case was found. All 5 fake early-correct cap hits were found. None of the 5 clean controls was flagged.
- Re-scoring the full outputs reproduced the stored scores on all 3,178 eligible rows (random plus knapsack).
- The engine's file check passed.

Deviations: the fix itself; round-1 outputs are kept separately.

**Caveats.**
- 16 failures were left out as ambiguous.
- The scorer can in principle turn a wrong answer into a right one when it is shortened, so a 0 was possible to detect. Across 188,622 shortened stored outputs, this never happened.
- The engine's compute log still shows 0.26 GPU-hours for the first sanity job, although it ran without a GPU.

_E-0029 executed by claude. Codex audit: PASSED after 1 round(s); compute 0 GPU-h (self_reported). Interpretation happens in S8._

</details>

<a id="chapter-18"></a>
## Chapter 18: Iterations 86–90

_iterations 86–90_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0086](../iterations/0086-T13-P/) | P propose · T13 | The gate review narrowed the precision-profile proposal to a CPU check of whether ordinary random sampling seldom reaches profiles like those found by corrected grid and our existing search. | A | prereg E-0030 |

<details><summary><b>0086</b> · P propose → A · T13 · brief</summary>

**What changed.** The gate review narrowed the precision-profile proposal to a CPU check of whether ordinary random sampling seldom reaches profiles like those found by corrected grid and our existing search.

**Question.** Does counting every layer assignment equally make the precision counts reached by structured searches unusually hard to sample?

**Result.** Some precision counts allow many more layer assignments than others, so ordinary sampling favors them. Both reference allocations fit the original memory band at 5.155 and 5.762 gibibytes. We do not know yet where their profiles rank in the sampling distribution.

**Why we think so.** The sampling bias follows from counting assignments. In E-0022 (audited uniform sampling), the best of 20 draws at 5.762 gibibytes trailed intact knapsack by 3.7 points across six tasks. Connecting that deficit to precision counts is still reasoning only.

**What would prove it wrong.** If both reference profiles are common at 5.762 gibibytes, their scarcity cannot explain why the sampled pool fell short of those references.

**Disagreements.** One model proposed scoring two new pools. The other proposed checking profile rarity first. The revised plan measures rarity and leaves answer quality open.

**Next.** Estimate the reference profiles’ rarity in up to one hour of CPU time and zero graphics processing unit hours. An existing archive census covers wrong-record suffixes and answers completed before the generation cap.

_Written by codex, checked by claude._

</details>

<a id="chapter-17"></a>
## Chapter 17: Iterations 81–85

_iterations 81–85_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0085](../iterations/0085-T13-A/) ⚠ | A analyze results · T13 | E-0025 (the held-out allocation test) ruled out the predicted two-percentage-point benefit of choosing a separate compression allocation per task for the tested pool at 5.762 gibibytes. | P | +C-0112; killed C-0096; graveyard G-0155,G-0156 |
| [0084](../iterations/0084-T15-P/) | P propose · T15 | The reviewer showed that our first design for the shared key-scale question was confounded, so the test now changes only which keys share a quantization block and asks about complete answers. | A | +C-0113; prereg E-0028; prereg E-0029 |
| [0083](../iterations/0083-S2/) | S2 find problems | One of four proposals survived as a research gap about compression search, and the other three became supporting tasks. | S2 | +C-0108,C-0109,C-0110,C-0111 |
| [0082](../iterations/0082-T07-A/) ⚠ | A analyze results · T07 | The generator-versus-selector question now has a first answer: random allocations that use the full memory budget lose clearly to the knapsack, so picking from a random pool cannot win. | STOP | +C-0104,C-0105,C-0106,C-0107; killed C-0038; parked C-0046; graveyard G-0153,G-0154 |
| [0081](../iterations/0081-S7/) | S7 run experiment · T13 | The audit found two misleading figure labels, and they are fixed. No number changed. E-0025 still shows that picking a separate memory allocation per task scored 3.0 percentage points lower than picking one shared allocation on held-out questions at 5.762 GiB (95% interval −6.26 to +0.26), which meets the preregistered kill condition. | A | E-0025 audit pass (1 fix) |

<details><summary><b>0085</b> · A analyze results → P · T13 · brief</summary>

**What changed.** E-0025 (the held-out allocation test) ruled out the predicted two-percentage-point benefit of choosing a separate compression allocation per task for the tested pool at 5.762 gibibytes.

**Question.** If each task chooses its own winner from 20 allocations, does its apparent advantage over one shared winner survive on new questions?

**Result.** Across six tasks, a 4.00-point selection advantage became a 3.00-point held-out deficit. The approximate 95% interval ran from −6.26 to +0.26 points. At 5.155 gibibytes, an 8.00-point selection gain shrank to +0.33 points, with greater uncertainty.

**Why we think so.** An audited experiment compared the locked choices on 50 disjoint question clusters per task, using one frozen pool and one greedy run per allocation. The audit verified that exact ties in first-token scores were valid greedy outputs. Accepting those ties changed the decision from inconclusive to decisive without changing any benchmark score.

**What would prove it wrong.** A verified scoring or alignment correction that raises the primary upper bound to +2 points or invalidates the interval would remove the refutation.

**Disagreements.** The independent claim-status review is pending.

**Next.** We do not know yet whether structured proposals can reach stronger common allocations. Design an equal-cost coverage test and verify fresh-question availability, at zero additional graphics processing unit hours for planning.

_Written by codex, checked by claude._

</details>

<details><summary><b>0084</b> · P propose → A · T15 · brief</summary>

**What changed.** The reviewer showed that our first design for the shared key-scale question was confounded, so the test now changes only which keys share a quantization block and asks about complete answers.

**Question.** Can an irrelevant span that shares a key-cache quantization scale with the evidence flip which of two memory-matched compression allocations answers a lookup better?

**Result.** Key quantization uses one range per channel for each block of consecutive tokens, so one extreme token coarsens every key in its block, and allocations with fewer key bits should suffer more. The new test keeps each prompt unchanged and only moves an extreme-range span into or out of the answer's block. It compares a 2-bit-key and a 4-bit-key allocation at 5.762 GiB on up to 100 fresh synthetic lookup prompts. A separate CPU census of stored outputs counts wrong-record splices and cap hits that had already answered correctly.

**Why we think so.** The block-sharing arithmetic and the outlier-token effect are reported in verified papers. That the effect reverses an allocation ordering is reasoning only, and my prior is about 20%.

**What would prove it wrong.** With the keys' range verified to rise at least twofold, the reversal being below 10 percentage points on one side, or the same allocation winning in both layouts.

**Disagreements.** None open; the reviewer's fixes were adopted, and I kept its 10-point margin.

**Next.** Run the screen (at most 10 GPU-hours on L40S) and the census (no GPU), then analyze. If it reverses, replicate on three pairs.

_Written by claude, checked by codex._

</details>

<details><summary><b>0083</b> · S2 find problems → S2 · brief</summary>

**What changed.** One of four proposals survived as a research gap about compression search, and the other three became supporting tasks.

**Question.** Can a search safely compare compression allocations using one document layout when neighboring tokens can change how the evidence is stored?

**Result.** The surviving question asks whether an irrelevant span sharing a cache scale with the evidence can reverse which allocation answers more questions correctly at the same memory. That would matter when a search uses one layout to discard candidates. In the archived retrieval test, cases where only the random allocation reached the response cap accounted for 31% and 25% of its net losses to knapsack at 5.155 and 5.762 gibibytes, respectively, across 20 allocations per cap.

**Why we think so.** Verified papers show that outlier tokens distort shared scales. The audited experiment supplied the outputs for the cap-hit recount. We do not know yet whether scale sharing reverses an allocation ranking or whether cap hits caused answer errors.

**What would prove it wrong.** With confirmed changes to the stored evidence and working controls, ruling out a reversal in at least two of three preselected pairs would reject the proposed replicated effect.

**Disagreements.** The review favored a selector based on scale inflation. The range alone leaves the direction of the answer effect unknown.

**Next.** Trace one packed cache write in under half a graphics processing unit hour, then estimate precision with a three-pair pilot at roughly three to five hours. The main thread can review the lookup and shuffle records without graphics processing unit work.

_Written by codex, checked by claude — not approved by the review (claude); read with care._

</details>

<details><summary><b>0082</b> · A analyze results → STOP · T07 · brief</summary>

**What changed.** The generator-versus-selector question now has a first answer: random allocations that use the full memory budget lose clearly to the knapsack, so picking from a random pool cannot win.

**Question.** Among compression allocations drawn uniformly at random that spend within 0.05 GiB of the budget, do at least 10% match the knapsack (C-0038)?

**Result.** No. Experiment E-0022 drew 20 allocations at each of 5.155 and 5.762 GiB and scored them on 600 fresh items from six tasks. None matched the knapsack. The closest lost by 13.8 points at 5.155 GiB and 3.7 points at 5.762 GiB. Losses appear on every task, and are largest on json_kv key-value retrieval, where 70% of failures are almost-correct copies of the right value. Even picking the best random allocation separately for each task still loses by 1.3 and 7.2 points.

**Why we think so.** Tested by an audited experiment. All sanity tests passed. The zero count held in 99.75% of item resamples. I rechecked key counts against the raw files.

**What would prove it wrong.** A fresh panel on which several new random draws reach the knapsack's score.

**Disagreements.** None yet. The other model reviews this at the gate.

**Next.** Stop this thread. Do not test the "at most 1%" version (C-0046): it needs about 165 GPU-hours, more than the 64-hour per-experiment cap, and its answer would not change any decision. The charter's §8 pivot condition is now half met, so please decide whether to keep the direction. I recommend keeping it, because structured searches already come within about 1 point. Two CPU-only follow-ups (0 GPU-hours) go to the main scout.

_Written by claude, checked by codex._

</details>

<details><summary><b>0081</b> · S7 run experiment → A · T13 · brief</summary>

**What changed.** The audit found two misleading figure labels, and they are fixed. No number changed. E-0025 still shows that picking a separate memory allocation per task scored 3.0 percentage points lower than picking one shared allocation on held-out questions at 5.762 GiB (95% interval −6.26 to +0.26), which meets the preregistered kill condition.

**What was run.** Only the figure script was rerun, on the existing results.
- Selection-half points: these are the scores used to choose the allocations. They are now plain points, labelled descriptive, with no uncertainty bars.
- Plus-two-point line: it appears only on the primary 5.762 GiB panel, with a note that the upper bound (+0.26) is below it.
- Zero line: it is labelled as showing only the sign of a difference.

**Result.** Unchanged.
- 5.762 GiB (primary): −3.0 points, interval −6.26 to +0.26. Kill.
- 5.155 GiB (secondary): +0.33 points, interval −3.44 to +4.11.
- Against the knapsack on held-out questions: per-task −6.0 and shared −3.0 at 5.762 GiB; per-task −14.0 and shared −14.3 at 5.155 GiB.
- Based on 50 held-out question clusters per task, one frozen pool and one greedy run per allocation.

**Checks.** The engine's file check passes. All earlier self-tests and alignment checks stand.

**Caveats.** Unchanged from the first report:
- The decoding check was relaxed after seeing the outputs, to treat exact bf16 ties as valid greedy choices. Under the original strict check the result would have been unresolved instead of kill.
- Only one pool and one run per allocation.
- The other eight memory caps were not measured.

_E-0025 executed by claude. Codex audit: PASSED after 2 round(s); compute 0.0306 GPU-h (measured). Interpretation happens in S8._

</details>

<a id="chapter-16"></a>
## Chapter 16: Iterations 76–80

_iterations 76–80_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0079](../iterations/0079-T14-D/) | D design experiment · T14 | Nothing about the science yet. The redundancy test is redesigned so that its two compressed models can actually be built within the memory budget. | A | +C-0103; prereg E-0027 |
| [0078](../iterations/0078-T14-A/) | A analyze results · T14 | Nothing about the science moved: the planned redundancy test could not be run, because its two compressed models do not fit in the memory budget as specified. | D | +C-0102 |
| [0077](../iterations/0077-S7/) ⚠ | S7 run experiment · T14 | We now know the E-0026 design (does a second gold copy reverse a cache-lean vs weight-lean ranking) cannot be run as written. All-3-bit weights already cost 5.568 GiB with 4-bit K/V and 5.289 GiB with 2-bit K/V, against a 5.155 GiB cap. | A | E-0026 audit FAIL |
| [0076](../iterations/0076-T14-P/) | P propose · T14 | The redundant-evidence question is now a direct test of whether a second copy reverses the ranking of two equal-memory configurations, after the reviewing model showed that my first metric could pass without any ranking change. | A | +C-0099,C-0100,C-0101; prereg E-0026 |

<details><summary><b>0079</b> · D design experiment → A · T14 · brief</summary>

**What changed.** Nothing about the science yet. The redundancy test is redesigned so that its two compressed models can actually be built within the memory budget.

**Question.** When the correct record appears twice in a 16K-token prompt instead of once, does the ranking of a cache-compressed versus a weight-compressed Qwen3-8B (equal memory) flip?

**Result.** The old design started from 3-bit weights, which already exceed the 5.155 GiB cap. The new design starts from 2-bit weights and raises some layers to 3 bits. If a 30-item pilot shows either model answering fewer than 15% or more than 85% of single-copy questions, it switches to 3/4-bit weights at the 5.762 GiB budget. The bit maps and memory bytes are saved before any decoding.

**Why we think so.** The memory arithmetic comes from the executor's own numbers, which were not saved. I could not rerun the memory calculator, so a CPU check of it is the first step of the run. The science is reasoning only.

**What would prove it wrong.** An interval for the change in the cache-versus-weight gap that sits inside plus or minus 5 points, which would drop the idea. At 400 items this may stay unresolved.

**Disagreements.** None. This is a single-model stage and the other model reviews it at this gate.

**Next.** Queue it: about 7.5 GPU-hours, hard cap 10. Either outcome changes our next step (open a mechanism ticket or stop the thread). We do not know yet whether 2/3-bit weights can do this task.

_Written by claude (owner, no review this stage)._

</details>

<details><summary><b>0078</b> · A analyze results → D · T14 · brief</summary>

**What changed.** Nothing about the science moved: the planned redundancy test could not be run, because its two compressed models do not fit in the memory budget as specified.

**Question.** When the correct record appears twice in a 16K-token prompt instead of once, does the ranking of a cache-compressed versus a weight-compressed Qwen3-8B (both at 5.155 GiB) flip?

**Result.** No experimental result exists. With every weight at 3 bits the models already use 5.29–5.57 GiB, above the 5.155 GiB cap, so the arms cannot be built. The executor's fix is to start from 2-bit weights and upgrade some layers to 3 bits. That fix was only estimated by hand and not run through the memory calculator.

**Why we think so.** The memory table comes from the executor's own calculation and was not saved to a file, so it is reasoning plus a failed run, not an audited experiment. The failure itself is confirmed by the job log.

**What would prove it wrong.** A saved memory calculation showing an all-3-bit model at or under 5.155 GiB.

**Disagreements.** None; this is a single-model stage and the other model has not reviewed it yet.

**Next.** Redesign the arms. Add a cheap 30-item pilot (under 1 GPU-hour) that confirms both models answer between 15% and 85% of items correctly before the full run of about 6.5 GPU-hours. We do not know yet whether 2-to-3-bit weights can do this task at all, and the pilot is how we find out.

_Written by claude (owner, no review this stage)._

</details>

<details><summary><b>0077</b> · S7 run experiment → A · T14 · brief</summary>

**What changed.** We now know the E-0026 design (does a second gold copy reverse a cache-lean vs weight-lean ranking) cannot be run as written. All-3-bit weights already cost 5.568 GiB with 4-bit K/V and 5.289 GiB with 2-bit K/V, against a 5.155 GiB cap.

**What was run.** I wrote the missing probe script, `t14_redund.py`, and ran its smoke check on one item. The input check passed. The run stopped when it tried to build the two lean arms.

**Result.** No experimental results exist. For reference, the prereg predicted an interaction (R minus S) above 5 percentage points; it could not be measured.

**Checks.** The sanity tests did not run, because arm construction failed first. The prereg's memory-band check (each arm within 0.05 GiB of the cap) cannot be met with a 3→4-bit rule.

**Caveats.** My proposed fix, a 2-bit base with about 17 layers raised to 3-bit for W_lean and about 30 for KVq_lean, is an estimate. It changes the question, because 2-bit-base weights are much lower quality. The PI should confirm it before a redesign. The one-item run used about 0.07 GPU-hours.

_E-0026 executed by claude. Codex audit: FAILED after 1 round(s); compute 0.0847 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0076</b> · P propose → A · T14 · brief</summary>

**What changed.** The redundant-evidence question is now a direct test of whether a second copy reverses the ranking of two equal-memory configurations, after the reviewing model showed that my first metric could pass without any ranking change.

**Question.** When a second passage that independently answers the question is added, does the ordering of a cache-lean and a weight-lean compressed configuration of Qwen3-8B at 5.155 GiB change?

**Result.** One experiment compares the two configurations and the full-precision model on complete-answer accuracy, with the gold record once (early or late) or twice, on 400 fresh 16K-token lookup prompts. It is reported with intervals. The explanation of why (independent cache noise averaging out) is deferred to a follow-up that runs only if the ranking flips.

**Why we think so.** Reasoning only. A published analysis models per-token cache error as independent, but no paper we found tests duplicate evidence under compression at equal memory. A rival explanation is that a second copy simply raises attention to the answer.

**What would prove it wrong.** The change in the accuracy gap between the two configurations stays within plus or minus 5 percentage points, with the full-precision model answering correctly on at least 90% of items.

**Disagreements.** Resolved: the other model's critique was accepted in full. The remaining uncertainty is that 400 items may not be enough to rule an effect out, in which case the answer is "unresolved".

**Next.** Run it, about 10 GPU-hours on L40S, then analyze.

_Written by claude, checked by codex._

</details>

<a id="chapter-15"></a>
## Chapter 15: Iterations 71–75

_iterations 71–75_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0075](../iterations/0075-S2/) | S2 find problems | One research question advanced after the review, and a recount narrowed what the archived abstentions can tell us. | S2 | +C-0097,C-0098 |
| [0074](../iterations/0074-S7/) | S7 run experiment · T07 | E-0022 (random memory allocations versus the knapsack at equal memory) finished. None of the 40 random allocations (20 per budget) scored as well as the knapsack on 600 fresh items, at 5.155 gibibytes or at 5.762 gibibytes. | A | E-0022 audit pass |
| [0073](../iterations/0073-T13-P/) | P propose · T13 | The proposed test now checks whether task-specific allocation gains persist on held-out questions. | A | +C-0096; prereg E-0025 |
| [0072](../iterations/0072-T13-A/) | A analyze results · T13 | An audited calculation sized the future comparison and identified `json_kv` as the first task to check for enough fresh questions. | P | +C-0095 |
| [0071](../iterations/0071-S7/) | S7 run experiment · T13 | We now have a planned sample size. Detecting a true 2-percentage-point lead at both memory caps needs 423 independent questions per task at 5.155 GiB and 221 at 5.762 GiB, using the measured variance. If the variance is twice as large, it needs 846 and 442. | A | E-0024 audit pass |

<details><summary><b>0075</b> · S2 find problems → S2 · brief</summary>

**What changed.** One research question advanced after the review, and a recount narrowed what the archived abstentions can tell us.

**Question.** Can a second passage that independently supplies the same answer change which compression setup performs better at the same memory limit?

**Result.** The proposed comparison tests whether single-source retrieval is a reliable way to screen compression setups for workloads with overlapping evidence. In the historical Qasper comparison at 4.548 gibibytes, the knapsack gave 60 bare abstentions versus four for the archived search pick on 178 prompts with no unanswerable reference. It also abstained more often in both smaller reference groups.

**Why we think so.** Verified papers report that redundant evidence can preserve correct answers when one source disappears. The allocation reversal is still a prediction. The Qasper counts come from saved outputs, and we don’t know whether the extra abstentions reflect a response preference or difficulty using evidence. A matched evidence edit would distinguish those explanations more directly.

**What would prove it wrong.** A precise comparison that rules out a five-percentage-point change from adding valid support would close the question for the tested pair.

**Disagreements.** The review favored advancing up to two questions. The final shortlist advances one.

**Next.** Use a 40-question pilot costing roughly one to two graphics processing unit hours to size the redundancy test. Review the existing experiment results in parallel. The completed lookup answers remain unknown, and the shuffle experiment’s audit veto still applies.

_Written by codex, checked by claude — not approved by the review (claude); read with care._

</details>

<details><summary><b>0074</b> · S7 run experiment → A · T07 · brief</summary>

**What changed.** E-0022 (random memory allocations versus the knapsack at equal memory) finished. None of the 40 random allocations (20 per budget) scored as well as the knapsack on 600 fresh items, at 5.155 gibibytes or at 5.762 gibibytes.

**What was run.** For each budget, 20 compression allocations were drawn at random. Each spends within 0.05 gibibytes below the budget. They were scored on Qwen3-8B on a new, self-built set of 600 items (100 per task over six tasks), against the knapsack allocation for the same budget on the same items. The plan was to re-score any allocation that tied or beat the knapsack on a second, separate item set. No allocation qualified, so the second set was not scored.

**Result.** Winners: 0 of 20 at each budget. The prereg's refutation of "at least 10% of random allocations match the knapsack" needed 0 at both budgets, repeated in at least 80% of item resamples. Observed: 99.75% of 2,000 resamples. The upper bound on the share of winners is 13.9% per budget (95% one-sided). Gap from random allocation to knapsack, as a six-task average score: from −27.3 to −13.8 points at 5.155 gibibytes, and from −18.0 to −3.7 points at 5.762 gibibytes. "At most 1% are winners" was not refuted, because there were 0 confirmed winners where at least 2 were needed. For failed answers on the key-value lookup task, 70.3% were near-misses of the correct value (predicted above 50%) and 5.8% were another record's value (rival-hypothesis threshold 25%).

**Checks.** All sanity tests passed. The self-comparison gave exactly 0. A planted +2-point effect was recovered inside its interval. One allocation run twice gave identical outputs on 600 of 600 items. The archived replay matched. The item sets were reproducible and did not overlap. Deviations: engine restarts meant launchers were restarted, and two CPU-only jobs have no compute record. The second item set was not scored because there was nothing to confirm. The analysis ran locally.

**Caveats.** One scoring seed only. There are 20 allocations per budget, so a winner share up to 13.9% cannot be ruled out, and this run does not show that no winner exists. Compute was 26.39 graphics-processor hours, against a 45-hour hard stop.

_E-0022 executed by claude. Codex audit: PASSED after 1 round(s); compute 25.8 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0073</b> · P propose → A · T13 · brief</summary>

**What changed.** The proposed test now checks whether task-specific allocation gains persist on held-out questions.

**Question.** Does one memory-feasible allocation have to give up gains that different allocations can deliver on individual tasks?

**Result.** C-0096 (task-specific allocation gains transfer) predicts that the task-specific choices will beat the common choice by at least two percentage points on the six-task average at 5.762 gibibytes. Both choices come from the same 20 allocations and use the same first half of the questions. The second half judges them, with intact knapsack providing a separate reference.

**Why we think so.** Earlier comparisons recorded different winners on different tasks. That observation motivates the proposal. We do not know yet whether the gains transfer in this pool. The cheapest check uses the complete first panel from E-0022 (the running uniform-allocation trial).

**What would prove it wrong.** A valid upper confidence bound below two percentage points would rule out a practical advantage for the locked task-specific choices at the primary cap.

**Disagreements.** Both models favored held-out scoring. One proposed repeated splits, a permutation comparison and a separate calibration ranking test. The final design uses one fixed split and leaves calibration repeatability open.

**Next.** Run the diagnostic after the uniform trial delivers audited results. It uses zero additional graphics processing unit hours and up to two central processing unit hours.

_Written by codex, checked by claude._

</details>

<details><summary><b>0072</b> · A analyze results → P · T13 · brief</summary>

**What changed.** An audited calculation sized the future comparison and identified `json_kv` as the first task to check for enough fresh questions.

**Question.** How many independent questions per task would give a future method at least 80% planned joint power to show an advantage over grid and knapsack at both memory caps, assuming a true lead of two percentage points in all four comparisons?

**Result.** E-0024 (sample-size planning for a locked comparison) found that the stricter cap, 5.155 gibibytes, needs 423 clusters per task at the measured variance or 846 at twice that variance. The earlier `json_kv` inventory contains only 373 clusters, even before later uses are removed.

**Why we think so.** The audited calculation reused 100 paired clusters per task across six tasks and one greedy run per baseline. Independent recomputation matched the audit.

**What would prove it wrong.** Different minimum counts from the same archived variances and decision rule would overturn the calculation. A future method with different paired variability would need its own sizing.

**Disagreements.** None identified in this solo analysis.

**Next.** We do not know yet how many clusters remain eligible. Reconcile the reserved item list with later uses, starting with `json_kv`. The check requires zero graphics processing unit hours.

_Written by codex (owner, no review this stage)._

</details>

<details><summary><b>0071</b> · S7 run experiment → A · T13 · brief</summary>

**What changed.** We now have a planned sample size. Detecting a true 2-percentage-point lead at both memory caps needs 423 independent questions per task at 5.155 GiB and 221 at 5.762 GiB, using the measured variance. If the variance is twice as large, it needs 846 and 442.

**What was run.** A CPU-only calculation with no new model outputs. It took the per-task paired score spread from E-0023 (intact hard-cap grid against intact knapsack, Qwen3-8B, 16,384-token context, six tasks, 100 paired questions per task, one greedy run per arm). It then computed how many questions per task a future comparison needs. That comparison has four one-sided contrasts: the new method against both baselines at both caps. The settings were a familywise error rate of 5% and at least 80% joint power.

**Result.** At 100 questions per task, the macro-average standard error is 1.058 percentage points at 5.155 GiB and 0.765 at 5.762 GiB. The target is 0.515 or less. The required counts are 423 and 221 questions per task under the measured variance, and 846 and 442 under doubled variance. The 5.155 GiB cap sets the overall requirement. The prereg made no numeric prediction. It expected the doubled-variance count to be about twice the measured one, and the observed ratio is exactly 2.00.

**Checks.** The known-answer test passed: a planted case gives a standard error of 1 point, doubling the variance doubles the count, and duplicate or missing task-cap entries are rejected. Input validation passed: 12 rows, 100 pairs each, consistent with E-0023's variances. The engine's file precheck passed. Deviations: one job was resubmitted after a wrapper timeout and gave identical values; the job record books 0.185 GPU-hours for that first job, but it ran on a CPU-only partition.

**Caveats.** The variance comes from a single greedy run per arm on 100 questions per task, and it compares the two baselines with each other rather than the new method. Other caps and the older eight-family panel are not estimated. Whether enough fresh questions exist for these counts was not checked.

_E-0024 executed by claude. Codex audit: PASSED after 1 round(s); compute 0.185 GPU-h (measured). Interpretation happens in S8._

</details>

<a id="chapter-14"></a>
## Chapter 14: Iterations 66–70

_iterations 66–70_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0070](../iterations/0070-T13-P/) | P propose · T13 | We withdrew the comparison of two grid runner-ups and replaced it with a sample-size calculation for a future method trial. | A | prereg E-0024 |
| [0069](../iterations/0069-S2/) | S2 find problems | The review shifted the research priority from an archive result about increasing precision with memory to a question about why joint compression search misses better configurations. | S2 | +C-0089,C-0090,C-0091,C-0092,C-0093,C-0094 |
| [0067](../iterations/0067-T12-A/) | A analyze results · T12 | The corrected grid now has paired benchmark scores against the intact knapsack at both primary memory caps, and the ordering remains unresolved at both. | STOP | +C-0088 |
| [0066](../iterations/0066-S7/) | S7 run experiment · T12 | Nothing in the results. The crash named in the feedback was a bug in the first known-answer test of the analysis code. It had already been fixed and rerun before any results were computed. | A | E-0023 audit pass (1 fix) |

<details><summary><b>0070</b> · P propose → A · T13 · brief</summary>

**What changed.** We withdrew the comparison of two grid runner-ups and replaced it with a sample-size calculation for a future method trial.

**Question.** Does joint compression search miss promising allocations, choose differently when calibration documents change, or consistently prefer allocations that perform worse downstream?

**Result.** We do not know yet. Comparing runner-ups against grid winners could show that the grid overlooked a better allocation. It would take a separate calibration comparison to explain the reversal, and the proposed benchmark panel would often leave a two-percentage-point gain unresolved.

**Why we think so.** E-0023 (the audited comparison of the intact grid and knapsack baselines) used 100 paired question clusters per task across six tasks and one greedy run per allocation. It provides measured question variability. Its precision is a planning reference for other comparisons.

**What would prove it wrong.** Reliable measurements of new method-versus-baseline pairs could show that their scores are substantially less variable than the archived baseline differences.

**Disagreements.** The review proposed a cheaper historical trial and a wider tie margin. We retained the two-point planning effect because a wider margin would answer a different question.

**Next.** Estimate how many paired questions a future method comparison needs at both caps. The calculation costs zero graphics processing unit hours and up to ten minutes of central processing unit time.

_Written by codex, checked by claude._

</details>

<details><summary><b>0069</b> · S2 find problems → S2 · brief</summary>

**What changed.** The review shifted the research priority from an archive result about increasing precision with memory to a question about why joint compression search misses better configurations.

**Question.** At a fixed compute budget, does search fall short because it proposes too few promising allocations, because calibration rankings change across data draws, or because stable rankings disagree with benchmark quality?

**Result.** We have one research question ready for a separate thread. The two archive winners at 5.155 and 5.762 gibibytes preserve or increase every measured bit width and retained-channel count, while six cache group sizes change. We don't know yet whether that compatibility preserves benchmark quality.

**Why we think so.** A direct archive recount confirmed the calibration result. Verified papers study proposal breadth, score variance and multi-budget allocation in related settings. The effect of each explanation on this project's downstream scores remains untested.

**What would prove it wrong.** Precise matched-cost tests would remove the concern if wider proposals yielded no meaningful benefit, independent calibration sets agreed on the winner, and the calibration order predicted fresh benchmark scores.

**Disagreements.** One model read MixQuant as producing one nested path across budgets. The paper specifies a separate greedy solve at each budget.

**Next.** Reconcile the existing shuffle experiment's audit records and inventory independent calibration repeats in parallel. Both checks require zero graphics processing unit hours. The saved lookup outputs still leave complete-answer correctness unknown.

_Written by codex, checked by claude — not approved by the review (claude); read with care._

</details>

<details><summary><b>0067</b> · A analyze results → STOP · T12 · brief</summary>

**What changed.** The corrected grid now has paired benchmark scores against the intact knapsack at both primary memory caps, and the ordering remains unresolved at both.

**Question.** Which baseline should set the planning margin for the prospective search trial under the repository memory cap?

**Result.** E-0023 (paired benchmark scoring of the corrected grid and intact knapsack) found that the grid scored 0.33 percentage points lower at 5.155 gibibytes and 0.50 points higher at 5.762 gibibytes. The 97.5% intervals were −2.67 to +2.00 and −1.17 to +2.33 percentage points, respectively. Each comparison used one decoding run per configuration and 100 paired questions per task across six equally weighted tasks.

**Why we think so.** The experiment passed audit, and an independent calculation from the raw outputs reproduced both intervals. All nine apparent first-token discrepancies were ties at the maximum stored logit.

**What would prove it wrong.** A verified replay that changes either interval would overturn the reported panel result. A separate valid interval wholly on one side of zero would resolve the ordering for that comparison.

**Disagreements.** Independent reviewer verdict pending.

**Next.** Carry both orderings into prospective power calculations using the measured paired variability. We do not know yet whether the older outputs support a matched historical comparison. A CPU inventory is the cheapest check if that comparison could change a decision. The planning handoff requires zero GPU-hours.

_Written by codex (owner, no review this stage)._

</details>

<details><summary><b>0066</b> · S7 run experiment → A · T12 · brief</summary>

**What changed.** Nothing in the results. The crash named in the feedback was a bug in the first known-answer test of the analysis code. It had already been fixed and rerun before any results were computed.

**What was run.** Nothing new this round. I checked that the fix is in the code, that the known-answer rerun and the real analysis both finished successfully, and that the engine's file check passes. I added a note about the crashed job to the report.

**Result.** Unchanged from the completed run of E-0023 (paired scoring of the hard-cap grid against the knapsack). Grid minus knapsack was −0.33 percentage points at the 5.155 gibibyte cap (97.5% interval −2.67 to +2.00) and +0.50 at the 5.762 gibibyte cap (−1.17 to +2.33). Both intervals include zero, so neither configuration leads. Each configuration was decoded once, with seed 0, over 600 questions.

**Checks.** The known-answer tests pass: identical arms give zero in every resample, one changed score moves the average by exactly one-sixth of a percentage point, and a changed prompt rejects its pair. The one-question smoke test and the engine's file check also pass. The only deviation added this round is the crashed first job.

**Caveats.** The failed job record (exit code 1) stays in the job log, because I did not delete it. The earlier caveats still apply: a single seed and one decoding run per configuration, so the intervals reflect question sampling only.

_E-0023 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

</details>

<a id="chapter-13"></a>
## Chapter 13: Iterations 61–65

_iterations 61–65_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0063](../iterations/0063-T12-P/) | P propose · T12 | The experiment now compares the two corrected grid configurations directly with the knapsack and specifies what to do if either baseline leads or the scores are too close to rank. | A | prereg E-0023 |
| [0061](../iterations/0061-T12-A/) | A analyze results · T12 | An audited replay found grid comparators that fit all ten repository memory caps, and an earlier recount confirms that all three comparison arms fit the two primary caps under that formula. | P | +C-0086,C-0087 |

<details><summary><b>0063</b> · P propose → A · T12 · brief</summary>

**What changed.** The experiment now compares the two corrected grid configurations directly with the knapsack and specifies what to do if either baseline leads or the scores are too close to rank.

**Question.** Under the same memory cap, which baseline sets the harder benchmark target?

**Result.** E-0021 (the audited grid replay) locked row 344 at 5.155 gibibytes and row 89 at 5.762 gibibytes. We do not know yet how they score. The cheapest direct check pairs each grid configuration with the intact knapsack on the same 600 diagnostic questions and preserves the reserved questions for the prospective trial.

**Why we think so.** The memory correction was tested by an audited experiment. The benchmark ranking is unknown. Earlier timing on the same graphics processor type supports the cost estimate.

**What would prove it wrong.** A mismatched prompt, architecture hash or score would invalidate the affected comparison. A confidence interval that includes zero would leave the leading comparator unresolved.

**Disagreements.** The reviewer favored a larger historical replay and a stricter memory follow-up. The historical replay needs verified inputs and compatible scoring. The stricter accounting also puts the intact knapsack over budget.

**Next.** Score one real question to verify the pipeline, then score the missing pairs in parallel. The estimate is about 2.2 graphics processing unit hours before setup and retries, with an 8-hour cap.

_Written by codex, checked by claude._

</details>

<details><summary><b>0061</b> · A analyze results → P · T12 · brief</summary>

**What changed.** An audited replay found grid comparators that fit all ten repository memory caps, and an earlier recount confirms that all three comparison arms fit the two primary caps under that formula.

**Question.** Can the original Qwen3-8B grid supply fair comparators without using benchmark scores to choose them?

**Result.** E-0021 (the grid replay at 16,384 tokens) reproduced all ten archived choices. Every one exceeded its labeled cap. At 5.155 gibibytes, replacement row 344 fits by 1,812,766 bytes under the repository formula and exceeds the packed-word cap by 6,053,858 bytes. At 5.762 gibibytes, row 89 fits every tested convention.

**Why we think so.** A separate enumeration reproduced all 22 saved decisions. E-0010 (the audited baseline memory recount) confirms that the intact knapsack and existing search pick fit both repository caps. The knapsack exceeds both packed-word caps, so changing only the grid cannot yield that comparison.

**What would prove it wrong.** A same-formula recount placing an archived primary pick within its cap would overturn the overspend finding for that budget.

**Disagreements.** Both models support the replay result. The baseline lookup resolves whether the repository formula can be applied consistently at both primary targets.

**Next.** We do not know yet how the replacements score. Inventory matching outputs at zero graphics processing unit hours, then time one missing item to estimate the cost of paired six-task scoring.

_Written by codex, checked by claude._

</details>

<a id="chapter-12"></a>
## Chapter 12: Iterations 56–60

_iterations 56–60_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0059](../iterations/0059-T07-D/) | D design experiment · T07 | Nothing about the science yet; the test that never ran (E-0020) is redesigned so it builds its own item panels first and cannot fail on a missing file again. | A | prereg E-0022 |
| [0058](../iterations/0058-T07-A/) | A analyze results · T07 | Nothing about the science: the random-allocation test E-0020 never ran, because the frozen item panel it needed was not on disk. | D | – |
| [0057](../iterations/0057-S7/) | S7 run experiment · T12 | The E-0021 figure (grid replay and hard-cap picks) now shows the full memory range and all selections, and correctly shows that the score difference between the two rules depends on the budget. No result numbers changed. | A | E-0021 audit pass (1 fix) |
| [0056](../iterations/0056-S7/) ⚠ | S7 run experiment · T07 | E-0020 was not run: inputs named on the prereg's `- Inputs:` line do not exist: /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl. | A | E-0020 audit FAIL |

<details><summary><b>0059</b> · D design experiment → A · T07 · brief</summary>

**What changed.** Nothing about the science yet; the test that never ran (E-0020) is redesigned so it builds its own item panels first and cannot fail on a missing file again.

**Question.** If we draw allocations at random that spend within 0.05 GiB of the memory budget (5.155 and 5.762 GiB), how often do they score at or above the knapsack on fresh items?

**Result.** The new experiment first builds and fingerprints two disjoint sets of fresh items on CPU, then scores 20 random allocations per budget plus the knapsack on the first set. Any random allocation that ties or beats the knapsack is re-scored on the second set, so a lucky result is not counted as a win. The cost is about 26 GPU-hours, at most about 34.

**Why we think so.** The design rests on reasoning and arithmetic only. No experiment has measured this. The earlier pilot (one random allocation per budget, 60 items) lost heavily, but it was not matched to the budget.

**What would prove it wrong.** Zero winners at both budgets rules out "at least 10% of random allocations match the knapsack". Two or more confirmed winners at one budget rule out "at most 1% do".

**Disagreements.** None yet. The other model will review the design at the gate. I replaced the earlier split-half idea with replication on new items because splitting halves the precision.

**Next.** Queue and run the redesigned test, about 26 to 34 GPU-hours on A100.

_Written by claude (owner, no review this stage)._

</details>

<details><summary><b>0058</b> · A analyze results → D · T07 · brief</summary>

**What changed.** Nothing about the science: the random-allocation test E-0020 never ran, because the frozen item panel it needed was not on disk.

**Question.** How often does an allocation drawn at random from those that use nearly the whole memory budget (within 0.05 GiB below 5.155 and 5.762 GiB) score at or above the knapsack on fresh items?

**Result.** No answer yet. The engine checked the inputs before launching and found the 100-cluster panel file from the earlier experiment E-0013 missing. No GPU time was spent. The design had said "rebuild the panel if missing", but that fallback could not run because the input check comes first. Most likely only the small 10-cluster pilot panel was ever built, or the large file was moved to the SSD storage area behind a pointer file.

**Why we think so.** Engine and audit records only. No experimental evidence exists either way for C-0038 (at least 10% of such random allocations match the knapsack) or C-0046 (at most 1% do).

**What would prove it wrong.** Unchanged: no winner at either budget refutes the 10% hypothesis; two or more reproducible winners at one budget refute the 1% hypothesis.

**Disagreements.** None yet; the other model reviews at the next gate. One model suggests also requiring each winner to hold on both halves of the item panel, to avoid counting lucky noise as a win.

**Next.** Redesign: build and fingerprint the panel as a CPU step inside the experiment (minutes), then run the same test, about 26 A100 GPU-hours.

_Written by claude (owner, no review this stage)._

</details>

<details><summary><b>0057</b> · S7 run experiment → A · T12 · brief</summary>

**What changed.** The E-0021 figure (grid replay and hard-cap picks) now shows the full memory range and all selections, and correctly shows that the score difference between the two rules depends on the budget. No result numbers changed.

**What was run.** No new experiment. The plotting script was rewritten and rerun on the saved results. It shows all 520 grid architectures with every budget cap marked, how far each pick is under or over its cap, and the signed score difference between the hard-cap pick and the archived pick at each budget.

**Result.** All 10 archived picks are over their cap by 5.3 to 26.1 MiB. All hard-cap picks are at or under their cap. The hard-cap pick has a lower stored calibration score (lower is better) at 4.548 GiB (0.138672 vs 0.139435) and 6.165 GiB (0.009695 vs 0.009720), and a higher score at the other 8 budgets. At the two main caps it is 0.044205 vs 0.042030 at 5.155 GiB and 0.017532 vs 0.017105 at 5.762 GiB. This is one deterministic enumeration, so there are no seeds.

**Checks.** The engine's file precheck passes. The earlier replay checks (all 10 archived picks reproduced, fixtures and integrity checks) are unchanged.

**Caveats.** The job record lists 0.285 GPU-hours, but the job used no GPU because it ran on the CPU partition. The code version used for the original November picks can only be identified by file hashes, not by a git commit.

_E-0021 executed by claude. Codex audit: PASSED after 2 round(s); compute 0.285 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0056</b> · S7 run experiment → A · T07 · brief</summary>

**What changed.** E-0020 was not run: inputs named on the prereg's `- Inputs:` line do not exist: /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl.

_E-0020 executed by claude. Codex audit: FAILED after 1 round(s); compute 0 GPU-h (self_reported). Interpretation happens in S8._

</details>

<a id="chapter-11"></a>
## Chapter 11: Iterations 51–55

_iterations 51–55_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0055](../iterations/0055-T03-A/) | A analyze results · T03 | The worry that repeated benchmark questions made the knapsack's historical win at 5.155 GiB look more certain than it is has been tested and ruled out. | STOP | +C-0080,C-0081; graveyard G-0148 |
| [0054](../iterations/0054-T01-A/) | A analyze results · T01 | The constant class-preference explanation for the knapsack's TREC coarse gain over the 16-bit reference is parked untested, because its only experiment failed audit and the PI ruled out further fixes. | STOP | parked C-0024 |
| [0053](../iterations/0053-T12-P/) | P propose · T12 | We narrowed the work to repairing the grid comparator and separated historical reproduction from the search for eligible replacements. | A | prereg E-0021 |
| [0052](../iterations/0052-T10-A/) ⚠ | A analyze results · T10 | The idea that the knapsack wins because its compression error avoids the directions that decide the next token is refuted on prose, pending a formal audit of the run. | STOP | +C-0084,C-0085; 2 claim op(s) rejected; killed C-0039; parked C-0072; graveyard G-0151,G-0152 |
| [0051](../iterations/0051-T09-A/) | A analyze results · T09 | The archive test of whether the knapsack wins by fixing the uncompressed model's own mistakes came back unresolved, the counts lean against it, and this thread is parked. | STOP | +C-0082,C-0083; parked C-0041,C-0047,C-0048; graveyard G-0149,G-0150 |

<details><summary><b>0055</b> · A analyze results → STOP · T03 · brief</summary>

**What changed.** The worry that repeated benchmark questions made the knapsack's historical win at 5.155 GiB look more certain than it is has been tested and ruled out.

**Question.** Some verdict questions appear several times: as prompt variants in msmarco and popqa, and shared between TREC tasks. Does treating those repeats as one unit widen the 95% interval for "knapsack minus our J-search pick s0le" enough to include zero at 5.155 GiB?

**Result.** No. With all rows of a question resampled together, the lower end of the interval at 5.155 GiB moves from about +0.09 to +0.054 macro points, and at 5.762 GiB it stays at +0.39. Both are still above zero. Repeats add only about 8% variance at the two target budgets. Separately, the 5.155 GiB win depends on three task families: dropping RAG, in-context learning or single-document QA alone removes its significance.

**Why we think so.** This was tested by an audited experiment (E-0004, CPU only, 3 seeds × 10,000 resamples). It reproduced the archived intervals exactly first and passed all known-answer checks.

**What would prove it wrong.** Stored HELMET source IDs revealing many repeated questions that the reconstructed matching missed.

**Disagreements.** None yet. The other model reviews this result independently.

**Next.** Close this thread at 0 GPU-hours. The open risk moves to the fresh six-task verdict: it drops single-document QA, and the six-task-only contrast at 5.155 GiB should be checked on stored outputs (about 0.5 CPU-hours) before the prospective test relies on it.

_Written by claude, checked by codex._

</details>

<details><summary><b>0054</b> · A analyze results → STOP · T01 · brief</summary>

**What changed.** The constant class-preference explanation for the knapsack's TREC coarse gain over the 16-bit reference is parked untested, because its only experiment failed audit and the PI ruled out further fixes.

**Question.** Does one fixed preference vector over the six TREC coarse labels (per budget and label map) explain why the knapsack beats the unquantized reference on this task (C-0024)?

**Result.** E-0002 (held-out class-offset rescoring of 175 archived TREC coarse questions at 5.155 and 5.762 GiB) ran, but its audit failed. The blocker was a reporting error about whether renamed inputs were token-identical. Per the PI directive the experiment counts as failed and its numbers are not used. Read without an audit, the stored outputs point against the constant-offset explanation in every cell: the knapsack stays ahead after the offset correction, and the score shifts depend almost entirely on the question.

**Why we think so.** Reasoning from unaudited data only. Nothing is established.

**What would prove it wrong.** An audited re-analysis in which the offset-corrected residual falls within ±2 accuracy points and the question-dependent share falls to 10% or less.

**Disagreements.** None in this solo stage.

**Next.** Stop this low-priority diagnostic thread. Optionally, the PI could approve a zero-GPU-hour re-audit of the stored original-map outputs, which would turn this into an audited refutation.

_Written by claude, checked by codex._

</details>

<details><summary><b>0053</b> · P propose → A · T12 · brief</summary>

**What changed.** We narrowed the work to repairing the grid comparator and separated historical reproduction from the search for eligible replacements.

**Question.** Can the original Qwen3-8B grid supply comparators that fit the memory caps at 16,384 tokens?

**Result.** C-0073 (archived grid picks exceed their memory caps) remains open. The recorded picks use 5.179679 GiB at a 5.155 GiB cap and 5.786124 GiB at a 5.762 GiB cap. Each value describes one archived configuration. The saved picker admitted configurations up to 0.5% above the cap, and all 520 scored candidates are available for replay.

**Why we think so.** The eligibility rule is visible in the source. The overspends come from the project record. The replay has yet to be run and audited.

**What would prove it wrong.** Recomputing both archived target picks within their caps would overturn the reported target overspends. An empty candidate set would show that the original grid cannot supply a replacement at that cap.

**Disagreements.** Both models favor the replay. One favors queuing verdict scoring now. The final plan registers scoring after the replay identifies which configurations can be evaluated.

**Next.** Replay the picker and publish the eligible architecture hashes. Allow up to 30 minutes on one central processing unit worker and zero graphics processing unit hours. We do not know yet how the replacements score.

_Written by codex, checked by claude._

</details>

<details><summary><b>0052</b> · A analyze results → STOP · T10 · brief</summary>

**What changed.** The idea that the knapsack wins because its compression error avoids the directions that decide the next token is refuted on prose, pending a formal audit of the run.

**Question.** On 4,096-token report documents, is the knapsack's hidden-state error smaller than that of `s0le` (the pick of the search that minimizes prose divergence from the 16-bit model) along each position's answer-versus-competitor directions, at 5.155 and 5.762 gibibytes (GiB)?

**Result.** No, it is larger: +0.53 (95% interval +0.27 to +0.77) at 5.155 GiB and +0.50 (+0.23 to +0.85) at 5.762 GiB, on 16 held-out documents. A second set of 16 documents agrees. The knapsack's total error and logit-scale error are also higher at every budget, even where it wins on benchmarks. The follow-up E-0018 had no archived data and is moot.

**Why we think so.** All five preregistered sanity checks of the experiment passed, and both models independently reproduced the numbers. The formal audit record is missing, so the status changes wait on a zero-GPU-hour audit.

**What would prove it wrong.** The same measurement at the 16K benchmark length, or at real answer positions, showing the knapsack's projected error lower at both budgets.

**Disagreements.** None on the verdicts. One model wanted to graveyard the conditional follow-up claim about projected versus logit-scale orderings, and the other wanted it kept open. It is now parked as untested, and the related follow-ups stay parked rather than killed.

**Next.** Audit the finished run (0 GPU-hours), then close this thread.

_Written by claude, checked by codex._

</details>

<details><summary><b>0051</b> · A analyze results → STOP · T09 · brief</summary>

**What changed.** The archive test of whether the knapsack wins by fixing the uncompressed model's own mistakes came back unresolved, the counts lean against it, and this thread is parked.

**Question.** When the knapsack allocation beats the fidelity-selected allocation s0le at 5.155 and 5.762 GiB on Qwen3-8B (16K context), are its extra correct answers on questions the uncompressed 16-bit (FP16) model got wrong ("correction") or right ("preservation")?

**Result.** Correction met neither its support rule nor its refutation rule: only 7 to 50 questions per HELMET task have FP16 answers from the same A100 hardware, so the intervals are unbounded. On 50 questions per task, the knapsack's exclusive wins were FP16-wrong 5 of 17 times versus 9 of 17 for s0le at 5.155 GiB, and 9 of 18 versus 4 of 8 at 5.762 GiB, so there is no enrichment. Preservation met its written falsifier, but only in cells where the two allocations never disagreed, and not on the larger 50-question set. Symmetric flipping of close FP16 decisions had no usable data. Most of the knapsack's advantage sits in graded LongBench tasks on partial-credit questions (qasper +3.3 points at 5.155 GiB).

**Why we think so.** A finished zero-GPU re-scoring that passes its known-answer checks, but with no audit or engine verdict yet. Nothing is marked refuted.

**What would prove it wrong.** FP16 answers for all disputed HELMET-200 questions showing a clearly higher FP16-wrong share among knapsack wins at both budgets.

**Disagreements.** None of substance. Both models want the audit before preservation is marked refuted.

**Next.** Recover or rerun the E-0014 audit (0 GPU-hours) and park this thread.

_Written by claude, checked by codex._

</details>

<a id="chapter-10"></a>
## Chapter 10: Iterations 46–50

_iterations 46–50_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0050](../iterations/0050-T07-D/) | D design experiment · T07 | The random-allocation test (E-0013) is redesigned so that it compares configurations that spend the same memory as the knapsack, instead of ones that spend about 0.45 GiB less. | A | prereg E-0020 |
| [0049](../iterations/0049-T07-A/) | A analyze results · T07 | The uniform-sample test of whether random allocations can match the knapsack produced only its timing pilot, and that pilot exposed a design flaw at the 5.762 GiB budget. | D | +C-0077,C-0078,C-0079 |
| [0048](../iterations/0048-S2/) | S2 find problems | We replaced our main new problem. Instead of "error ordering depends on the input type", the top problem is now whether the knapsack's lead on synthetic lookup prompts is real or just a difference in how the answer begins. | S2 | +C-0073,C-0074,C-0075,C-0076 |

<details><summary><b>0050</b> · D design experiment → A · T07 · brief</summary>

**What changed.** The random-allocation test (E-0013) is redesigned so that it compares configurations that spend the same memory as the knapsack, instead of ones that spend about 0.45 GiB less.

**Question.** How often does a configuration drawn at random from allocations that use nearly the whole budget score at or above the knapsack on fresh items, at 5.155 and 5.762 GiB?

**Result.** Adding up the byte costs from the experiment's own tables shows that 5.762 GiB is about 8.5 standard deviations above a typical random configuration's memory, so the old comparison was unfair. The new design samples only configurations within 0.05 GiB below each budget. It draws 20 per budget, scores them and the knapsack on 100 fresh items per task, and fixes a json_kv scoring rule that would have flagged every correct knapsack answer. It also records how random configurations fail key-value retrieval. We expect about 26 A100 GPU-hours.

**Why we think so.** The memory arithmetic is reasoning from the experiment's tables, and a scripted check is part of the run. Nothing is established about how often winners occur.

**What would prove it wrong.** No winner at either budget refutes "at least 10% are winners". Two or more reproducible winners at one budget refutes "at most 1%".

**Disagreements.** None yet; the other model has not reviewed this.

**Next.** Run the experiment, then analyze it.

_Written by claude (owner, no review this stage)._

</details>

<details><summary><b>0049</b> · A analyze results → D · T07 · brief</summary>

**What changed.** The uniform-sample test of whether random allocations can match the knapsack produced only its timing pilot, and that pilot exposed a design flaw at the 5.762 GiB budget.

**Question.** How often does a configuration drawn uniformly from all allocations that fit a memory budget score at or above the knapsack on fresh items, at 5.155 and 5.762 gibibytes (GiB)?

**Result.** No main result. The experiment (E-0013) stopped after its pilot, so the preregistered decision could not be applied and no claim changes status. In the pilot, one random draw per budget lost to the knapsack by about 22 points at 5.155 GiB and 17 points at 5.762 GiB (60 fresh items, 0–100 scale). Most of the loss was key-value retrieval: random configurations usually find the right record but corrupt the long copied value, often into repeated digits. At 5.762 GiB almost the whole search space fits under the budget, so random draws there use about 5.3 GiB while the knapsack uses 5.762 GiB. That is an unfair comparison.

**Why we think so.** Raw pilot outputs, not yet audited, with one draw per budget. That says almost nothing about how often winners occur.

**What would prove it wrong.** Draws that spend nearly the full budget and still often tie the knapsack.

**Disagreements.** None yet. The other model has not reviewed this.

**Next.** A small redesign: sample only configurations within 0.05 GiB below each budget, fix the json_kv format-failure definition, check the frame's memory distribution on CPU, then run about 20 draws per budget on 100 items per task (about 23–40 A100 GPU-hours).

_Written by claude (owner, no review this stage)._

</details>

<details><summary><b>0048</b> · S2 find problems → S2 · brief</summary>

**What changed.** We replaced our main new problem. Instead of "error ordering depends on the input type", the top problem is now whether the knapsack's lead on synthetic lookup prompts is real or just a difference in how the answer begins.

**Question.** After two metric tests missed their predictions, which new gaps deserve a thread, and what can the existing results already answer?

**Result.** Three items. First, on 99 synthetic lookup prompts (4 orders each), nearly all of the knapsack's first-token accuracy lead at the two target budgets (about 63 and 50 more correct first tokens out of 396) is the knapsack giving the answer directly while the J-search pick `s0le` opens with the word "The". We only saved the first token, so we do not know whether those answers recover. Second, the grid baseline exceeds its memory cap at all ten budgets, at the two targets by about 0.025 GiB (0.4 to 0.5 percent). That is probably the old 0.5 percent tolerance, so the grid must be re-picked under an exact cap before the final test. Third, the earlier "fidelity ordering flips with input type" idea is withdrawn, because the flip appears only in the lookup half of the synthetic prompts.

**Why we think so.** The readout gap rests on a saved audited run (E-0012, the shuffle-agreement probe), and I verified the net counts by arithmetic. The preamble split and the grid recount are reviewer-reported and I could not re-run them. The first-token versus written-answer mismatch is reported in a verified paper for multiple-choice tasks only.

**What would prove it wrong.** If complete answers recover, the paired difference shrinks to under half the first-token difference, or its interval includes zero. If the grid is within cap under the selection-time accounting, the cap problem disappears.

**Disagreements.** The reviewer wanted a new GPU probe at 4.548 GiB on retrieval mechanisms. I declined it because that budget is not a target and the audited retrieval contribution at the targets is tiny.

**Next.** Replay the lookup prompts with full decoding, about 2 to 4 GPU-hours, and recompute the grid under an exact cap on CPU.

_Written by claude, checked by codex — not approved by the review (codex); read with care._

</details>

<a id="chapter-9"></a>
## Chapter 9: Iterations 41–45

_iterations 41–45_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0044](../iterations/0044-T10-P/) | P propose · T10 | The follow-up ideas about where the knapsack's protection comes from are parked, and the parent idea gets one corrected prose test. | A | +C-0071,C-0072; prereg E-0019; parked C-0057,C-0058,C-0059,C-0060,C-0061,C-0062,C-0063 |
| [0041](../iterations/0041-T11-A/) | A analyze results · T11 | Answer agreement under shuffles is ruled out as a search metric: it ranked the knapsack and the search pick against the benchmark at three of four memory budgets, and half of its probe scored a preamble token rather than an answer. | STOP | +C-0068,C-0069,C-0070; parked C-0049,C-0050,C-0051,C-0052,C-0053; graveyard G-0147 |

<details><summary><b>0044</b> · P propose → A · T10 · brief</summary>

**What changed.** The follow-up ideas about where the knapsack's protection comes from are parked, and the parent idea gets one corrected prose test.

**Question.** Does error along the directions that separate a position's likely next tokens favour the knapsack at 5.155 and 5.762 GiB (gibibytes), where the J-search pick looks better under the existing divergence score?

**Result.** One run of about 5 GPU-hours stores hidden states of the 16-bit model, the knapsack and the J-search pick on 4,096-token prose, aligned exactly to the existing evaluator's positions. The idea is promoted only if the knapsack has lower subspace error and higher total error at both budgets. A same-pass readout shows whether top-one next-token choices change.

**Why we think so.** Reasoning only. Archived prose evidence leans against it: the top-two gap error is larger for the knapsack at both budgets.

**What would prove it wrong.** The subspace error being resolved higher for the knapsack at either target budget.

**Disagreements.** None remaining; all five review points were accepted.

**Next.** Queue the run, then analyze. If it survives, test the parked own-versus-borrowed contrast at no GPU cost.

_Written by claude, checked by codex._

</details>

<details><summary><b>0041</b> · A analyze results → STOP · T11 · brief</summary>

**What changed.** Answer agreement under shuffles is ruled out as a search metric: it ranked the knapsack and the search pick against the benchmark at three of four memory budgets, and half of its probe scored a preamble token rather than an answer.

**Question.** Does a compressed configuration's agreement with its own answers, across reorderings that leave the correct answer unchanged, rank configurations the way the benchmark does, and if not, why?

**Result.** In E-0012 (synthetic shuffle probe, audited), the more stable configuration was the benchmark loser at 4.548, 5.155 and 5.357 GiB, which meets the preregistered falsifier. E-0015 (zero-GPU breakdown, audited) found that on the code-word lookup prompts both configurations almost always started with the word "The", so agreement there measured answer format. On the classification prompts agreement was 0.93 to 0.97 and did not separate the two configurations. E-0016 (rerun on archived benchmark items) was cancelled by its gate.

**Why we think so.** Tested by audited experiments, one deterministic run per configuration, item-bootstrap intervals; the structural reason (agreement is maximal for a constant answer) is reasoning only.

**What would prove it wrong.** An answer-span agreement measure on fresh prompts that orders the two configurations with the benchmark at both 5.155 and 5.357 GiB.

**Disagreements.** None yet; the other model reviews this at the analysis gate.

**Next.** Cancel queued E-0017 (saves up to 64 GPU-hours), park the five dependent mechanism claims, stop this thread, and pass the preamble-token finding to the problem search and to the error-subspace thread. Cost: 0 GPU-hours.

_Written by claude, checked by codex._

</details>

<a id="chapter-8"></a>
## Chapter 8: Iterations 36–40

_iterations 36–40_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0040](../iterations/0040-S7/) ⚠ | S7 run experiment · T10 | E-0018 (does the knapsack's advantage depend on each prefix's own competitor tokens?) could not be run. The archived data it needs does not exist, so both registered measurements have no data. | A | E-0018 audit FAIL |
| [0037](../iterations/0037-S7/) | S7 run experiment · T11 | The audit's only blocking issue is fixed. E-0016 (rerunning archived benchmark items under shuffling to test claim C-0053, that the knapsack baseline is more stable than the s0le search pick on the same items) stays cancelled before any run. We have now checked that the cancellation rests on the right E-0012 (synthetic shuffle-agreement experiment) files, copied correctly. | S8 | E-0016 audit pass (1 fix) |
| [0036](../iterations/0036-S7/) | S7 run experiment · T11 | The E-0015 analysis (a breakdown of E-0012's shuffle-agreement difference into same-correct, same-wrong and different-answer pairs) was corrected after its first audit. Its numbers are unchanged, but the outcome is now reported correctly: one registered prediction met its threshold, one missed, and three cannot be estimated. | S8 | E-0015 audit pass (1 fix) |

<details><summary><b>0040</b> · S7 run experiment → A · T10 · brief</summary>

**What changed.** E-0018 (does the knapsack's advantage depend on each prefix's own competitor tokens?) could not be run. The archived data it needs does not exist, so both registered measurements have no data.

**What was run.** Nothing was computed. The executor checked every archive for Qwen3-8B prose hidden states (several text positions per document, for full precision, the knapsack allocation and the `s0le` allocation at 5.155 and 5.762 GiB). The only stored hidden states are from E-0011 (answer-direction error on synthetic prompts). Those cover 201 synthetic classification and retrieval prompts, each with a single answer position and no grouping by document. Without that grouping there are no "donor" positions from the same document to borrow competitors from. The prose files behind C-0065 (top-two logit gap error on 16 gov_report documents) store only summary numbers, not hidden states.

**Result.** Predicted: the own-minus-donor contrast is below zero at both 5.155 and 5.762 GiB. Observed: no data (0 eligible documents, 0 recipients, 0 donors). No GPU time was used.

**Checks.** The known-answer tests were not run, because there was nothing to analyse. The deviation is that the experiment was not executed at all. The ledger had already noted at iteration 34 that E-0018 cannot run as registered.

**Caveats.** The condition this experiment depends on, the knapsack showing lower answer-direction error but higher total error than `s0le` on prose, has never been measured. On synthetic prompts (E-0011, audited) the pattern held at 0 of 2 budgets. Running E-0018 would need a redesign with GPU budget that first saves prose hidden states and first tests that condition. The executor guesses this would take about 1 GPU-hour, but that is an estimate, not a measurement.

_E-0018 executed by claude. Codex audit: FAILED after 1 round(s); compute 0 GPU-h (self_reported). Interpretation happens in S8._

</details>

<details><summary><b>0037</b> · S7 run experiment → S8 · T11 · brief</summary>

**What changed.** The audit's only blocking issue is fixed. E-0016 (rerunning archived benchmark items under shuffling to test claim C-0053, that the knapsack baseline is more stable than the s0le search pick on the same items) stays cancelled before any run. We have now checked that the cancellation rests on the right E-0012 (synthetic shuffle-agreement experiment) files, copied correctly.

**What was run.** One short CPU-only job. We copied E-0012's result summary, audit record, preregistration and analysis script into E-0016, with matching file hashes. A saved script then re-derived the gate decision from those copies and compared it field by field with the values used to cancel. The archived winners at each budget were checked against three separate sources: E-0012's summary, its analysis script, and the C-0042 (shuffle stability explains benchmark wins) prediction in the claims ledger.

**Result.** 0 of 35 compared fields differ. The stability order of the two configurations is opposite to the archived benchmark winner at 3 of 4 memory budgets: 4.548, 5.155 and 5.357 GiB. The cancellation rule needs 2 or more. E-0012 passed its own audit, so the gate holds and E-0016 stays cancelled. The three E-0016 predictions remain unmeasured.

**Checks.** The 98% reproduction test was not run, because the gate cancelled the experiment first. It neither passed nor failed. There were no deviations from the preregistration, and compute used was 0 GPU-hours.

**Caveats.** The job ledger also lists a first submission that never ran, recorded with exit code 0. It was cancelled after the scheduler refused to start a no-GPU job on a GPU partition. The preregistration lists three of the four main comparisons as formal predictions; the both-correct comparison at 5.155 GiB is missing. That does not affect this outcome. The cancellation still depends entirely on E-0012, which used synthetic prompts, not the benchmark items themselves.

_E-0016 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0036</b> · S7 run experiment → S8 · T11 · brief</summary>

**What changed.** The E-0015 analysis (a breakdown of E-0012's shuffle-agreement difference into same-correct, same-wrong and different-answer pairs) was corrected after its first audit. Its numbers are unchanged, but the outcome is now reported correctly: one registered prediction met its threshold, one missed, and three cannot be estimated.

**What was run.** The same CPU-only script reread E-0012's stored outputs from two compressed Qwen3-8B configurations: the knapsack baseline and `s0le`. The data are 201 synthetic prompts, each in 4 orders, at four memory budgets. Only the reporting was changed: which numbers count as the preregistered results, how the position figure is labelled, and how the missing 16-bit reference is recorded.

**Result.**
- At 5.155 GiB, `s0le` is the more stable configuration. Its extra agreement comes from repeating wrong answers: the same-wrong minus same-correct excess is +0.142 (95 % interval +0.091 to +0.197, one deterministic run per configuration, 2000 item resamples). The prediction was above 0, so it is met.
- At 5.762 GiB the two configurations' agreement does not differ (+0.003, interval −0.032 to +0.039). That means "the more stable configuration" is undefined, so the prediction cannot be estimated. As a description only, knapsack minus `s0le` is −0.055.
- The agreement difference on demonstration-order prompts at 5.762 GiB is 0.013. The prediction was below 0.01, so it is missed.
- The two fidelity-to-16-bit predictions cannot be estimated.
- Whether repeated wrong answers drive the gap at both target budgets is still unresolved.

**Checks.**
- All three known-answer tests passed, and E-0012's agreement values were reproduced with zero error.
- E-0012 has no 16-bit (FP16) reference run. The prereg counts a missing run as a coverage gap, so the question of adding one goes back to design review; the prereg estimates about 37 GPU-hours for that rerun.
- E-0012 did not save gold-record positions, so the registered position test was not run. The position figure uses reconstructed positions and is now labelled exploratory.

**Caveats.**
- There is one run per configuration, and the intervals cover only variation across items.
- In the record-lookup prompts, the repeated "wrong answer" is almost always the word " The" rather than a wrong code word. This bears on what "repeated wrong answers" means here.
- One job was submitted to the wrong partition by mistake and cancelled before it started. Its job record shows queue time only.

_E-0015 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

</details>

<a id="chapter-7"></a>
## Chapter 7: Iterations 31–35

_iterations 31–35_

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0033](../iterations/0033-T05-S8/) ⚠ | A analyze results · T05 | The audited replay found that repeating the archived search settings failed to recover the first batch, leaving the final benchmark effect of search variation unknown. | – | +C-0066,C-0067; 1 synthesis rejected |
| [0031](../iterations/0031-T10-S3/) ⚠ | S3 hypotheses · T10 | We separated the question of whether compression preserves likely-token distinctions on prose from the question of whether the particular competing tokens at each prefix matter. | S5 | +C-0057,C-0058,C-0059,C-0060,C-0061,C-0062,C-0063; 1 synthesis rejected |

<details><summary><b>0033</b> · A analyze results → … · T05 · brief</summary>

**What changed.** The audited replay found that repeating the archived search settings failed to recover the first batch, leaving the final benchmark effect of search variation unknown.

**Question.** Does C-0033 (different searches select different allocations with similar prose fidelity but different benchmark scores) hold? Prose fidelity measures how closely a compressed model reproduces the 16-bit model’s next-token predictions on ordinary text.

**Result.** E-0003 (the Qwen3-8B search replay) stopped before selecting an allocation at either 5.155 or 5.762 gibibytes. The hypothesis remains open.

**Why we think so.** The ledger-recorded replay recovered 4 of 50 archived proposals. Two attempts with the same seed proposed different batches, although one lacks a job-ledger entry. Three new seeds recovered 8, 5 and 0 of 50 proposals. These audited first-round records cannot establish the cost or outcome of 200 rounds.

**What would prove it wrong.** At either target, convergence of all three final picks or a benchmark range below 0.4 macro points among distinct near-ties would defeat the registered prediction there.

**Disagreements.** The models differ on how strongly the two attempts establish fixed-seed variability, whether full runs would exceed 64 GPU-hours, and whether replay or archived near-ties deserve the next measurement.

**Next.** Inspect saved code, timings and scheduler records at zero additional GPU-hours. The 0.7996 GPU-hour charge already in the project budget matches counting the ledgered jobs twice plus the unverified run, within rounding. Confirm the source before correcting it.

_Synthesis by codex, checked by claude._

</details>

<details><summary><b>0031</b> · S3 hypotheses → S5 · T10 · brief</summary>

**What changed.** We separated the question of whether compression preserves likely-token distinctions on prose from the question of whether the particular competing tokens at each prefix matter.

**Question.** Why does the knapsack allocation beat the search-selected allocation on benchmarks at two memory budgets while producing greater aggregate logit error on prose?

**Result.** C-0039 (protection of likely-token distinctions) remains open. E-0011 (the full prose comparison) tests whether knapsack has greater total hidden-state error but less error along directions separating the leading token from its alternatives at both 5.155 and 5.762 gibibytes. If so, E-0018 (matched competitor substitution) tests whether the advantage weakens when another prefix supplies the alternatives.

**Why we think so.** The benchmark and logit orderings are archived observations from one model per allocation per budget. The proposed explanations rest on reasoning. No audited experiment establishes the prose effect.

**What would prove it wrong.** A resolved contrary projected-error ordering at either budget defeats the two-budget claim. If borrowed alternatives give a larger advantage, that contradicts the narrower current-competitor explanation.

**Disagreements.** One model prioritizes exchanging competitors. The other prioritizes measuring how error changes as more tokens enter the comparison. Only the exchange directly tests competitor identity.

**Next.** Recover the archived top-two gap ordering and inspect saved states at zero additional graphics processing unit hours. We do not yet know whether the states needed for substitution are available.

_Synthesis by codex, checked by claude — not approved by the faithfulness check (claude); read with care._

</details>

<a id="chapter-6"></a>
## Chapter 6: Five tests queued, the json_kv retrieval failure reopened

_iterations 26–30_

**Chapter title.** Five tests queued, the json_kv retrieval failure reopened

**In one paragraph.** In iterations 16–30, four threads each turned a hypothesis about the knapsack's lead into a concrete test. The knapsack is the baseline allocator, which assigns precision from module sensitivities. Its rival is s0le, our search pick, chosen by a prose-fidelity score. Both are compared at memory budgets of 5.155 and 5.762 gibibytes (GiB) on Qwen3-8B with 16K-token context. The main thread then returned to diagnosis of json_kv, a synthetic task that asks for the value stored under a key. Nothing has been measured yet. Nine experiments are running and four are queued. Recorded GPU (graphics processing unit) use is still 0 of 1,500 hours.

**Learned.** No new results. Each hypothesis below rests on reasoning only, or on reasoning plus one verified paper:
- C-0046: the knapsack sits in the far tail, beaten by at most 1% of random memory-feasible configurations. It is tested against C-0038 (winners are common, at least 10%) by E-0013. E-0013 draws 15–30 configurations per budget and scores them on fresh items from six task families.
- C-0040: a few module precision cutoffs cause wrong answers. E-0009 tests it by moving a fixed set of bit widths between modules, so memory and average precision stay the same.
- C-0047 and C-0048: the knapsack wins by keeping answers the 16-bit (FP16) model gets right, rather than by fixing FP16's mistakes. E-0014 tests this on stored outputs at no GPU cost.
- C-0049 to C-0053: rival explanations for C-0042 (stable answers under answer-preserving shuffles predict wins). They are to be read mostly from E-0012's outputs.
- For json_kv there are now four candidate mechanisms: C-0043 (keys become indistinguishable), C-0054 (some context positions capture queries), C-0055 (the right record is found but its value is copied wrongly), and the parked C-0044 (an outdated value is returned). C-0056 is the competing claim that json_kv explains little of the gap at the two target budgets.

**Tried and dropped.** A free archive estimate of how common winners are was dropped as G-0146. It cannot bound that share, because the selected archived configurations are not a random sample. C-0044 is parked until a free search shows whether stored prompts contain repeated keys.

**Direction changes.** The main thread moved from proposing hypotheses back to diagnosing json_kv failures. Per the PI's directive, theory-derived search metrics (C-0039 in T10, C-0042 in T11) have high priority.

**Open questions and next.** All of the following are unknown until analysis. The first step for json_kv is free archive checks: its share of the gap, the memory recount in E-0010, an error tally and a search for repeated keys. After that, one synthetic prompt will be timed on an L40S GPU. Follow-ups for C-0042 run only if E-0012 does not falsify it. E-0018, the follow-up test of C-0039, waits on E-0011.

**Needs your attention.** Five syntheses were applied after the other model rejected them twice: iterations 16, 18, 27, 28 and 30. Please skim them. One reviewer still disputes whether E-0013 fits the 64 GPU-hour cap.

_Iterations 16–30 · written by claude from the checked briefs._

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0030](../iterations/0030-S3/) ⚠ | S3 hypotheses | The json_kv retrieval failure (a synthetic task asking for the value stored under a key) now has four competing mechanisms: wrong record selected, favored context position, broken copying of the value, and returning an outdated value. There is also the possibility that retrieval barely matters at the two target memory budgets. Nothing was tested this iteration. | S1 | +C-0054,C-0055,C-0056; parked C-0044; 1 synthesis rejected |
| [0028](../iterations/0028-T11-S1/) ⚠ | S1 diagnose · T11 | The shuffle-stability hypothesis now has three rival explanations to rule out (fidelity to the 16-bit model, repeated wrong answers, document position), plus a plan to test them mostly from the running experiment's outputs. | S8 | +C-0049,C-0050,C-0051,C-0052,C-0053; prereg E-0015; prereg E-0016; prereg E-0017; 1 synthesis rejected |
| [0027](../iterations/0027-T10-S1/) ⚠ | S1 diagnose · T10 | We identified a comparison that can explain why a compression allocation preserves likely answers if the running experiment confirms that it does. | S3 | prereg E-0018; 1 synthesis rejected |

<details><summary><b>0030</b> · S3 hypotheses → S1 · brief</summary>

**What changed.** The json_kv retrieval failure (a synthetic task asking for the value stored under a key) now has four competing mechanisms: wrong record selected, favored context position, broken copying of the value, and returning an outdated value. There is also the possibility that retrieval barely matters at the two target memory budgets. Nothing was tested this iteration.

**Question.** Why does the knapsack baseline beat our search pick s0le on Qwen3-8B at a 16K-token context, at 5.155 and 5.762 gibibytes (GiB)? Specifically: is memory miscounted, and why does compression make the model return the wrong value?

**Result.** One model proposes a synthetic test that swaps values and positions independently, separating wrong record, position preference and copy corruption. The outdated-value idea needs its own test with repeated updates to one key. The other model notes that only TREC (question classification) and two summarization tasks, not json_kv, showed significant gains at the targets.

**Why we think so.** Reasoning only, plus one verified paper showing that retrieval accuracy depends on position in uncompressed models.

**What would prove it wrong.** Memory miscounting dies only if, at both target budgets, every archived configuration matches an independent byte recount within 0.5% of the budget, no configuration changes eligibility, and the two configurations keep their memory ordering. Retrieval stops mattering at the targets if json_kv's share of the gap is reliably below a threshold fixed in advance.

**Disagreements.** One model ranks the synthetic test highest for telling the mechanisms apart (cost unknown until one prompt is timed). The other prefers a free tally of archived errors, which a reviewer judged unable to separate wrong record from position.

**Next.** Free archive checks: json_kv's share of the gap, the running memory recount, an error tally and a repeated-key search. Then time one synthetic prompt on an L40S GPU (graphics processing unit).

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<details><summary><b>0028</b> · S1 diagnose → S8 · T11 · brief</summary>

**What changed.** The shuffle-stability hypothesis now has three rival explanations to rule out (fidelity to the 16-bit model, repeated wrong answers, document position), plus a plan to test them mostly from the running experiment's outputs.

**Question.** Does a compressed configuration's answer agreement across order shuffles (C-0042) predict the benchmark ranking, and why?

**Result.** No new GPU probe for now. First, read the locked protocol and output schema of E-0012 (the running experiment on C-0042). Then split its agreement into correct-answer repeats, wrong-answer repeats, different answers and invalid outputs. Also adjust for matching the 16-bit model and check gold-document position. Proposed follow-ups, run only if E-0012 does not falsify C-0042: a rerun of archived verdict items, compared within correctness strata (about 14 GPU-hours), and a rank test over a uniform configuration pool against J (up to 64 GPU-hours).

**Why we think so.** Reasoning only. One cited paper (Lu et al.) shows that demonstration order changes few-shot accuracy, without compression.

**What would prove it wrong.** C-0042 fails if knapsack-versus-s0le agreement is ordered opposite to the archived verdict at two or more of the four budgets, or if every arm's agreement exceeds 0.98. A gap that vanishes after adjusting for 16-bit matching would bear only on why agreement differs, not on that ranking decision.

**Disagreements.** One model wanted a new four-budget probe now; the other said E-0012 already covers it. Reading E-0012's protocol settles it at no GPU cost.

**Next.** CPU analysis after E-0012 finishes (0 GPU-hours).

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<details><summary><b>0027</b> · S1 diagnose → S3 · T10 · brief</summary>

**What changed.** We identified a comparison that can explain why a compression allocation preserves likely answers if the running experiment confirms that it does.

**Question.** Does the knapsack allocation preserve the distinction between the next tokens competing at this particular position, or does its advantage carry over to other positions with the same likely answer?

**Result.** E-0011 (the running prose projection experiment) tests whether the knapsack has more total hidden-state error than the existing search pick but less error in answer-separating directions at both 5.155 and 5.762 GiB. The follow-up keeps each error fixed and substitutes competitors from another position in the same document with the same reference answer.

**Why we think so.** This is reasoning only. We do not know the outcome or whether the necessary states were saved. No literature search was performed, and the literature gap check is outstanding.

**What would prove it wrong.** A worse projected-error ordering at either budget would falsify the original prediction. A reliably larger advantage with substituted competitors would count against the narrower explanation.

**Disagreements.** The models differed over repeating the measurement and over orthogonal projection energy versus squared logit-gap error. We chose orthogonal projection for C-0039 (error energy in the spanned subspace) because it measures the quantity named in the claim. Gap error remains a control.

**Next.** Inspect the saved artifacts. If the reversal holds and paired states are recoverable, run the matched comparison on CPUs at zero additional GPU-hours.

_Synthesis by codex, checked by claude — not approved by the faithfulness check (claude); read with care._

</details>

<a id="chapter-5"></a>
## Chapter 5: Does compression preserve likely-token distinctions?

_iterations 21–25_

**Chapter title.** Does compression preserve likely-token distinctions?

**In one paragraph.** On Qwen3-8B, the knapsack allocation beat the search-selected allocation on benchmarks at memory budgets of 5.155 and 5.762 gibibytes, even though its next-token scores on prose deviated more from the 16-bit reference overall. Iteration 31 separated two questions. Does the knapsack preserve the score differences between likely tokens, and does that protection depend on which alternatives are likely at each point in the text?

**Learned.** The benchmark and prose-score orderings are archived observations from one model per allocation at each budget. C-0039 (protection of likely-token distinctions) remains a hypothesis supported by reasoning only. E-0011 (the full prose comparison) tests whether the knapsack produces more total error in the model’s internal representation but less error along directions that distinguish the reference model’s leading token from its alternatives. No audited experiment has established that pattern.

**Tried and dropped.** No hypothesis was dropped. Varying how many alternatives enter the comparison remains an option, but it answers a different question from exchanging the alternatives themselves.

**Direction changes.** The competitor-identity test now depends on the full prose comparison. If E-0011 finds the predicted pattern at both budgets, E-0018 (matched competitor substitution) will hold the original text, its leading token, and its measured error fixed while borrowing alternatives from another passage. A weaker knapsack advantage would support the idea that the original alternatives matter.

**Open questions and next.** We do not yet know which allocation better preserves the gap between the two highest-scoring tokens, or whether the archive contains the internal states needed for substitution. The next step is to recover the gap comparison and inspect the saved states. Both checks require zero additional graphics processing unit hours.

**Needs your attention.** The faithfulness review did not approve the iteration 31 brief, the only brief supplied since iteration 30. Its account of the experiment plan warrants a check.

_Iterations 31–25 · written by codex from the checked briefs._

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0025](../iterations/0025-S7/) | S7 run experiment | Both problems the audit raised for E-0012 (the shuffle-agreement test of claim C-0042: does a configuration's ranking follow how often its answers stay the same when the order of examples is changed?) are fixed, and no result changed. The registered metric is still 1 of 4 budgets, against a prediction of 4. | S8 | E-0012 audit pass (1 fix) |
| [0024](../iterations/0024-S7/) | S7 run experiment | Both problems the auditor raised for E-0011 (the test of whether the knapsack's hidden-state error avoids the answer-deciding directions) are fixed. The main result did not change: 0 of 2 target budgets show the predicted pattern, where the prediction was 2. | S8 | E-0011 audit pass (1 fix) |
| [0023](../iterations/0023-S7/) | S7 run experiment | The memory figure for E-0010 (whether the knapsack's memory is miscounted, and which arm fits its budget) now shows all four memory accountings for both arms. Before, it hid that the strictest accounting puts the `s0le` baseline over its budget at the 5.762 GiB target as well, by 5,296,603 bytes, next to the knapsack's 20,660,443 bytes. | S8 | E-0010 audit pass (2 fix) |
| [0022](../iterations/0022-S7/) ⚠ | S7 run experiment · T08 | The compute records for E-0009 (the test of whether crossing a per-module precision cutoff predicts wrong answers at a fixed memory budget) are now complete. The best estimate is still 0.19 GPU-hours on L40S GPUs, and a new upper bound of 0.42 GPU-hours covers the parts that cannot be measured. The scientific results did not change. Under the preregistered sensitivity check, no planted cutoff effect of up to 40 percentage points of extra wrong answers reached 80 % detection power at either budget, so no model answers were collected. | S8 | E-0009 audit FAIL (2 fix) |
| [0021](../iterations/0021-S7/) | S7 run experiment · T05 | No new measurements. This revision makes the five execution logs of E-0003 (replaying the Qwen3-8B stage-2 search with new seeds) inspectable and verifies them. It also corrects how one check is described. | S8 | E-0003 audit pass (2 fix) |

<details><summary><b>0025</b> · S7 run experiment → S8 · brief</summary>

**What changed.** Both problems the audit raised for E-0012 (the shuffle-agreement test of claim C-0042: does a configuration's ranking follow how often its answers stay the same when the order of examples is changed?) are fixed, and no result changed. The registered metric is still 1 of 4 budgets, against a prediction of 4.

**What was run.** One CPU-only job (no GPU, 50 seconds) did two things. It rechecked each of the ten earlier GPU job logs against the job ledger, the archived configuration row each job loaded, and the raw output it wrote. It then re-ran the unchanged analysis with a fixed figure.

**Result.**
- **Logs:** all ten logs were in the results folder all along, and all ten are consistent with the ledger.
  - The first smoke test failed as recorded: one answer word, "falcon", splits into two tokens. It stopped before decoding anything and wrote no output.
  - The second smoke test decoded 2 prompts.
  - Each of the 8 production runs (the knapsack configuration and the s0le configuration at 4.548, 5.155, 5.357 and 5.762 GiB) loaded the intended configuration within its memory budget and decoded all 201 prompts.
- **Figure:** it now starts at 0, so bar heights are proportional to the values. For example, at 5.357 GiB the agreement bars are 0.902 (knapsack) and 0.767 (s0le).
- **Statistics:** summary, metrics and per-prompt tables are byte-identical to the earlier versions.

**Checks.**
- The reconciliation check passed for all 10 jobs, and the original known-answer tests are unchanged.
- There is no deviation from the preregistration beyond the axis fix and the added log copies and check.

**Caveats.**
- My best guess is that the auditor's copy of the folder left out .log files, but this is not confirmed. Plain-text copies were added so the logs can be checked either way.
- Some logs end with a harmless docker cleanup message ("rw layer snapshot not found"), printed after the run had finished.

_E-0012 executed by claude. Codex audit: PASSED after 2 round(s); compute 1.36 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0024</b> · S7 run experiment → S8 · brief</summary>

**What changed.** Both problems the auditor raised for E-0011 (the test of whether the knapsack's hidden-state error avoids the answer-deciding directions) are fixed. The main result did not change: 0 of 2 target budgets show the predicted pattern, where the prediction was 2.

**What was run.** No new GPU jobs. One CPU job re-ran the analysis on frozen copies of the inputs. A local bookkeeping script rebuilt the job history.
- **Missing logs.** The job logs had always existed. The audit packager skips files ending in `.log`, so the auditor never saw them. They are now also saved as `.log.txt` copies, together with a table that gives each job's Slurm id, script version, return code, run time, GPU-hours and failure cause.
- **Unexplained extra job.** One extra smoke-test submission from 03:55 had no record. It was killed while still waiting in the queue and never ran, so it used no GPU time.
- **Failed attempts.** 18 attempts failed. The first 9 hit an answer word ("zebra") that the Qwen3 tokenizer splits into two tokens. The next 9 failed because the shared prompt file changed format while they were queued.
- **Join with E-0012 (the shuffle-agreement experiment).** The secondary comparison now reads hash-pinned copies of E-0012's files. It stops if any prompt is duplicated or missing, if a prompt does not match, or if a correctness flag disagrees with the correct answer. All of these checks pass.

**Result.** Unchanged from the first report:
- **Answer-direction error, knapsack minus `s0le` (the J-search pick):** −5.3 at 5.155 GiB and −0.33 at 5.762 GiB. Total error is also lower for the knapsack: −869 and −31. These are mean squared norms over 201 prompts × 4 orders, one run per configuration.
- **Discordant prompts** (where lower answer-direction error and higher shuffle stability favor different configurations): the configuration with lower answer-direction error was correct in +11 to +34 percentage points more of the orders, using E-0012's predictions. Using only E-0011's own predictions gives +13 to +33. The two experiments' predictions agree on 96.5–99.6 % of prompt-orders.

**Checks.** All known-answer tests still pass. The failed-attempt compute is corrected to 2.6 GPU-hours, not "about 0.4". Total measured compute is 3.7 GPU-hours against an 8 GPU-hour cap.

**Caveats.**
- The cluster does not allow this user to read Slurm's accounting records (`sacct`). Compute figures come from timestamps written inside each job. For four cancelled jobs they come from the submitting wrapper's clock, which includes queue time and so overstates GPU use.
- Peak GPU memory was not recorded.
- Everything uses one synthetic prompt set. Retrieval prompts are a weak reference: FP16 answers them correctly only 14 % of the time.

_E-0011 executed by claude. Codex audit: PASSED after 2 round(s); compute 3.69 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0023</b> · S7 run experiment → S8 · brief</summary>

**What changed.** The memory figure for E-0010 (whether the knapsack's memory is miscounted, and which arm fits its budget) now shows all four memory accountings for both arms. Before, it hid that the strictest accounting puts the `s0le` baseline over its budget at the 5.762 GiB target as well, by 5,296,603 bytes, next to the knapsack's 20,660,443 bytes.

**What was run.** Only the figure script was rerun, on the unchanged raw results from the previous round. The figure now has two side-by-side panels with the same axes, knapsack on the left and `s0le` on the right. Each panel shows bytes above or below the budget cap under four accountings:
- the project's own formula, which the selection used;
- a recount that keeps the stored rotary-position table;
- a recount that stores only the rotary frequency vector;
- that last recount plus KIVI-style packing of whole codes into 32-bit words.

**Result.** No number changed. The two registered outcomes are as before:
- The six-task minus eight-family difference covers zero at both targets, so the count is 2, against a prediction of more than 1.
- The number of memory discrepancies above 0.5% of the budget that change eligibility or reverse the order is 0, against a prediction of more than 0.

Under the word-packing accounting, the knapsack is over the cap at 8 of 10 budgets and `s0le` at 4 of 10. Both arms are over at 5.762 GiB.

**Checks.** The known-answer checks from the previous round still pass and nothing was recomputed. I checked the new caption's numbers against the raw memory table. There are no deviations from the prereg.

**Caveats.** None of the four accountings matches the runtime memory layout. Weights are not packed at runtime, and the KIVI sink and residual buffers are not modelled. So whether either arm actually fits its budget is still unknown.

_E-0010 executed by claude. Codex audit: PASSED after 3 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0022</b> · S7 run experiment → S8 · T08 · brief</summary>

**What changed.** The compute records for E-0009 (the test of whether crossing a per-module precision cutoff predicts wrong answers at a fixed memory budget) are now complete. The best estimate is still 0.19 GPU-hours on L40S GPUs, and a new upper bound of 0.42 GPU-hours covers the parts that cannot be measured. The scientific results did not change. Under the preregistered sensitivity check, no planted cutoff effect of up to 40 percentage points of extra wrong answers reached 80 % detection power at either budget, so no model answers were collected.

**What was run.** Only record-keeping scripts on CPU, taking seconds; no experiment was run. Two jobs had run without a row in the job ledger: the second design job (1701667) and the GPU smoke test (1701694). Each now has a row marked as recovered, with exit code and exit state recorded as unknown. The 37 existing rows are unchanged. The cluster's own accounting is no longer readable: the accounting tool is restricted to administrators, and the job ids have expired. So the evidence for the nine discovery GPU jobs comes from the earlier executor session's verbatim queue output. All nine were listed as waiting in the queue 11 seconds after submission, were cancelled 6 seconds later, and were gone from the queue right after.

**Result.** GPU use, best estimate: 0.191 GPU-hours, all from the measured smoke test. Upper bound: 0.420 GPU-hours. This adds 0.153 for an earlier smoke-test attempt the cluster restarted, and about 0.008 per discovery job for a 30-second window in which a cancelled job could in principle have started. The job ledger itself sums to 0.296 GPU-hours, because it still holds 0.105 GPU-hours of queue waiting time for the cancelled jobs. All three figures are far below the 64 GPU-hour cap.

**Checks.** The recovered rows appear only once even if the script is rerun, and the original ledger lines are byte-identical to a saved copy. Each piece of queue evidence is stored with the source transcript's hash, line numbers and timestamps. The earlier known-answer checks and sensitivity results were not rerun or changed.

**Caveats.** Exit codes for the design and smoke jobs are unknown, because the job scripts never printed them; both logs end normally with no error trace. The cluster restarted the smoke test once, and the time used by its first attempt is unknown, at most 0.153 GPU-hours. That the discovery jobs never started rests on the earlier executor session's own captured queue output, not on cluster accounting, which can no longer be read.

_E-0009 executed by claude. Codex audit: FAILED after 3 round(s); compute 0.296 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0021</b> · S7 run experiment → S8 · T05 · brief</summary>

**What changed.** No new measurements. This revision makes the five execution logs of E-0003 (replaying the Qwen3-8B stage-2 search with new seeds) inspectable and verifies them. It also corrects how one check is described.

**What was run.** No new jobs. A small bookkeeping script, run on CPU only, now records each log's checksum, SLURM job id, start and end times and full text. It also checks each job id against the compute ledger. The earlier runs replayed only the first round of the archived search: two seed-0 runs (the baseline) and seeds 1, 2 and 3. Candidates were scored by looking them up in the archive, never by running the model.

**Result.** These are unchanged and come from audited files. The seed-0 run with a ledger entry reproduced 4 of the 50 archived first-round candidates. The registered prediction was 50 of 50 in the same order. An earlier seed-0 run without a ledger entry hit 5 of 50 with a different batch; it is unverified. New seeds 1, 2 and 3 hit 8, 5 and 0 of 50. Compute recorded in the ledger is 0.2456 GPU-hours. A further 0.3083 GPU-hours from the unledgered run is unverified. The cap is 64 GPU-hours.

**Checks.** The replay check failed. Four of the five logs carry the same job id as their ledger row, and their durations match exactly. The fifth has no ledger row. The check of six stored search-pool configurations before round 1 only confirms that the archive lookup returns the stored scores. The prose score was never independently re-measured. The three registered known-answer tests for the outcome metrics were not run.

**Caveats.** The self-agreement comparison between the two seed-0 runs relies on the unverified run. The cost to evaluate a candidate that is not in the archive comes from recorded whole-search totals, not per-evaluation timings. The reserve for benchmarks and confirmation checks is not priced. We don't know yet whether a different GPU type or determinism settings would make the replay reproduce the archive. The cheapest check is a two-round seed-0 replay of about 0.1 GPU-hours, which still has to evaluate every candidate the archive does not contain.

_E-0003 executed by claude. Codex audit: PASSED after 3 round(s); compute 0.8 GPU-h (self_reported). Interpretation happens in S8._

</details>

<a id="chapter-4"></a>
## Chapter 4: A pause: no new iterations since iteration 30

_iterations 16–20_

**Chapter title.** A pause: no new iterations since iteration 30

**In one paragraph.** This digest covers the iterations from 30 onward. No new iteration has finished in that time, and no checked briefs were available to summarize. The project is where the last digest left it. The question is still why the knapsack beats s0le, our search pick, at memory budgets of 5.155 and 5.762 gibibytes (GiB) on Qwen3-8B with 16K-token context. The knapsack is the baseline allocator, which assigns precision from module sensitivities; s0le was chosen by a prose-fidelity score. The main thread is diagnosing json_kv, a synthetic task that asks for the value stored under a key. Recorded GPU (graphics processing unit) use is still 0 of 1,500 hours.

**Learned.** Nothing new. Every open claim still rests on reasoning only, or on reasoning plus one verified paper. Two experiments finished earlier and passed their audits, but nobody has analyzed them yet, so they support nothing so far:
- E-0004, a test that resamples repeated evaluation questions together, for C-0031. C-0031 is the claim that repeated questions made the archived confidence interval too narrow at 5.155 GiB.
- E-0010, a recount of memory use and a re-scoring of the historical panel with six-task weights, for C-0036 and C-0037. C-0036 asks whether the knapsack's advantage keeps its sign when the same outputs are re-scored with six-task weights. C-0037 is the claim that memory was miscounted.

**Tried and dropped.** Nothing new.

**Direction changes.** None.

**Open questions and next.** The main thread will preregister a free archive test of C-0056, the claim that json_kv explains little of the knapsack's lead at the two target budgets. It will also check the stored prompts' structure and count error types. Then, after one synthetic prompt is timed on an L40S GPU, it may run one probe that separates three candidate causes:
- C-0043: compressed keys become indistinguishable.
- C-0054: some context positions capture the retrieval queries.
- C-0055: the right record is found, but its value is copied wrongly.

Seven experiments are running and four are queued behind them. E-0015 to E-0017 wait for E-0012, the shuffle-stability experiment. E-0018 waits for E-0011, the test of error in the directions that separate answers. E-0004 and E-0010 are still waiting for analysis.

**Needs your attention.** Two things:
1. Five syntheses are still unreviewed. They were applied even though the other model (iterations 16, 18, 28 and 30) or this model (iteration 27) rejected them twice.
2. Iteration briefs were missing for this digest. Please check that the loop is writing them.

_Iterations 31–20 · written by claude from the checked briefs._

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0020](../iterations/0020-S7/) | S7 run experiment · T03 | The six job logs for E-0004 (resampling repeated evaluation questions together in the archived knapsack-versus-s0le comparison) were never actually missing. The audit package drops every file ending in `.log`, so the auditor could not see them. Each log now also has an audit-visible text copy, and all six match their job-register entries. | S8 | E-0004 audit pass (1 fix) |
| [0019](../iterations/0019-S7/) ⚠ | S7 run experiment · T01 | Nothing about the results; this round fixed the evidence trail. The runtime logs the auditor could not see now reach it. An extra compute allocation is documented from scheduler status snapshots taken at the time, but what it produced cannot be checked. The claim that the archived inputs are identical to the new ones is narrowed to the questions where that is actually shown. | S8 | E-0002 audit FAIL (2 fix) |
| [0018](../iterations/0018-T09-S1/) ⚠ | S1 diagnose · T09 | Nothing has been measured yet: the two models' proposals were merged into one zero-GPU archive analysis that can tell "compression fixes FP16's mistakes" apart from "the knapsack keeps FP16's right answers that s0le loses". | S8 | +C-0047,C-0048; prereg E-0014; 1 synthesis rejected |
| [0017](../iterations/0017-T08-S1/) | S1 diagnose · T08 | We narrowed C-0040 (the hypothesis that a few module precision thresholds cause benchmark damage) to a calibration prediction we can test while holding memory and average precision fixed. | S8 | prereg E-0009 |
| [0016](../iterations/0016-T07-S1/) ⚠ | S1 diagnose · T07 | The common-winners question now has a single test that can be run, aimed against a named rival: the knapsack sits in a far tail of 1% or less, recorded as C-0046. Nothing has been measured yet. | S8 | +C-0046; prereg E-0013; graveyard G-0146; 1 synthesis rejected |

<details><summary><b>0020</b> · S7 run experiment → S8 · T03 · brief</summary>

**What changed.** The six job logs for E-0004 (resampling repeated evaluation questions together in the archived knapsack-versus-s0le comparison) were never actually missing. The audit package drops every file ending in `.log`, so the auditor could not see them. Each log now also has an audit-visible text copy, and all six match their job-register entries.

**What was run.** No experiment was rerun. A short CPU-only bookkeeping script copied each log to a `.log.txt` file and checked each register entry against its log and submission script. It checked the command, the output path, the Slurm job ID, the elapsed seconds, and, for the four later runs, the script fingerprint and output manifest.

**Result.** All six entries pass (Slurm jobs 1700943, 1701004, 1701121, 1701206, 1701280 and 1701430). The results are unchanged. At 5.155 GiB of memory, the 95% interval's lower end is +0.054 macro-score points with questions resampled together. At 5.762 GiB it is +0.392 points (3 bootstrap seeds × 10,000 draws). The prereg predicted that the 5.155 GiB interval would include zero.

**Checks.** The known-answer tests and the exact replay of the archived intervals passed in the earlier run and were not affected. The report now also lists every departure from the prereg. These include the missing per-family diagnostic table and the lower-precision ten-budget per-task intervals (one seed, 2,000 draws). It also names the one analysis script created outside the experiment folder, where the prereg asked for it.

**Caveats.** The verification script was run directly, not through the measured job command, because it is bookkeeping rather than analysis. The engine's habit of dropping `.log` files from audit packages will hit every other experiment too; fixing it is an engine change outside this experiment. The 5.155 GiB lower end is small (about +0.05 points, with a simulation error of about ±0.01).

_E-0004 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0019</b> · S7 run experiment → S8 · T01 · brief</summary>

**What changed.** Nothing about the results; this round fixed the evidence trail. The runtime logs the auditor could not see now reach it. An extra compute allocation is documented from scheduler status snapshots taken at the time, but what it produced cannot be checked. The claim that the archived inputs are identical to the new ones is narrowed to the questions where that is actually shown.

**What was run.** One CPU-only job (no GPU, 72 seconds), plus a small extraction run on the login node. Together they:
- copy the logs;
- check each log's time stamps against the compute records;
- rebuild the timeline of the requeued reference run;
- tabulate, for each model variant and label map, how many questions have inputs shown identical to the archived generation run;
- report the "best constant class offset" ceiling comparisons with both ends of their uncertainty brackets.

No model was rerun.

**Result.** All previously reported numbers are unchanged. Examples:
- Held-out residual accuracy at 5.155 GiB, original map: +0.120, 90% interval [0.063, 0.154], 175 questions, one model per arm. The prediction was within ±0.02.
- The 5.155 GiB knapsack still fails the registered 95% agreement check between its generated and best-scored answers on label maps 0–2 (0.926, 0.909 and 0.937).

Inputs shown identical to the archived generation run:
- all 175 questions on the original label map, for every model variant;
- only 63–68 of 175 questions on each renamed map.

With both ends of the brackets reported, the knapsack's optimal-offset ceiling beats the uncompressed reference's ceiling by 0.074–0.097 accuracy at 5.155 GiB and 0.069–0.103 at 5.762 GiB. These are in-sample numbers with no interval.

**Checks.**
- Every completed job's log time stamps match its recorded run time to the second.
- The known-answer tests and the archived-accuracy reproduction passed in earlier rounds and were not affected.
- Compute was about 3.57 GPU-hours, against a registered cap of 3.0. At most 3.92 if two unobserved scheduler windows were also used.

**Caveats.**
- The overrun comes from a scheduler requeue that the job wrapper did not record. That first allocation is backed only by status snapshots; its output cannot be checked.
- On the renamed label maps, most questions have no historical input hash. Identity there rests on matching gold labels and identical code.
- The archive did not keep the generated tokens, only the parsed answer.

_E-0002 executed by claude. Codex audit: FAILED after 3 round(s); compute 1.57 GPU-h (measured). Interpretation happens in S8._

</details>

<details><summary><b>0018</b> · S1 diagnose → S8 · T09 · brief</summary>

**What changed.** Nothing has been measured yet: the two models' proposals were merged into one zero-GPU archive analysis that can tell "compression fixes FP16's mistakes" apart from "the knapsack keeps FP16's right answers that s0le loses".

**Question.** At the two target memory budgets, 5.155 and 5.762 gibibytes (GiB), is the knapsack allocation's advantage over s0le (the allocation chosen by a prose-fidelity score) partly made of questions the uncompressed 16-bit model (FP16) got wrong?

**Result.** A planned analysis, not a completed result. On stored outputs, take questions only one compressed allocation answered correctly and split them by FP16 correctness. The claim counts as supported only if one task family other than TREC coarse question classification passes at both budgets.

**Why we think so.** The motivation is an earlier observation from the label-renaming comparison at 5.762 GiB: on TREC coarse, the knapsack scored 0.789 accuracy against 0.680 for both FP16 and s0le. A verified paper reports that compression flips individual answers both ways. Everything else is reasoning only.

**What would prove it wrong.** Every eligible family shows the knapsack's share of FP16-wrong wins not above s0le's at one or both budgets.

**Disagreements.** One model wanted a margin-symmetry test to be able to reject the claim. It is now a separate hypothesis that cannot.

**Next.** First, list which aligned three-model outputs exist. Then run the CPU job: 0 GPU-hours, or about 4–8 GPU-hours if an FP16 replay is needed (a guess).

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<details><summary><b>0017</b> · S1 diagnose → S8 · T08 · brief</summary>

**What changed.** We narrowed C-0040 (the hypothesis that a few module precision thresholds cause benchmark damage) to a calibration prediction we can test while holding memory and average precision fixed.

**Question.** Does lowering precision in a particular module produce a sharp increase in wrong answers, and does the same cutoff predict damage on fresh configurations?

**Result.** The proposed test redistributes a fixed collection of bit widths among compatible modules. It learns cutoffs on one inventory and tests them on another at 5.155 and 5.762 GiB. The cutoff must predict wrong answers better than both average precision and a straight-line effect of bit width in the same modules.

**Why we think so.** The design rests on reasoning. An earlier logged question-classification experiment found that the feed-forward placement effect was spread across three projections. An earlier calibration probe also reached 98.8% accuracy at the higher budget, so sparse wrong answers may limit what we can learn.

**What would prove it wrong.** A precise failure to outperform the straight-line control would count against the fitted cutoff at that budget. A change in logits alone would leave the error mechanism unresolved.

**Disagreements.** One model favored changing one group at a time to locate a knee. The other favored redistributing bits to test whether the knee survives at fixed memory.

**Next.** We do not know yet whether the available widths and error rates can distinguish these accounts. Check coverage and simulate paired errors on CPU first. If the design passes, the estimate is 8–24 L40S GPU-hours, subject to a timing run.

_Synthesis by codex, checked by claude._

</details>

<details><summary><b>0016</b> · S1 diagnose → S8 · T07 · brief</summary>

**What changed.** The common-winners question now has a single test that can be run, aimed against a named rival: the knapsack sits in a far tail of 1% or less, recorded as C-0046. Nothing has been measured yet.

**Question.** Are configurations that match or beat the knapsack common (at least 10%, C-0038) or very rare (1% or less), among all compression allocations that fit the 5.155 and 5.762 gibibyte budgets?

**Result.** One experiment. Draw 15, 20 or 30 configurations uniformly at random per budget, using an exactly uniform sampler. Score them and the unchanged knapsack on the same frozen fresh six-task panel. Count the winners. A cluster bootstrap checks whether the conclusion would hold on other items. This tests a different population from the shelved archive witness test (G-0091). It cannot explain why the five historical calibration-selected configurations lost.

**Why we think so.** Reasoning only. On this fixed panel, finding no winner at either budget would be unlikely if 10% were winners: 4.24% or less with 15 draws per budget.

**What would prove it wrong.** C-0038 is refuted on the panel if there are no winners at either budget. C-0046 is refuted if there are two or more winners at either budget (three or more if 30 draws). Either verdict carries over to fresh items only if at least 80% of item resamples agree.

**Disagreements.** One model wanted a free archive analysis first. Both reviews found that it cannot bound the prevalence, so it was dropped. Whether the experiment fits the cap is still disputed.

**Next.** Feasibility is pending the timing test and the item-precision check: a smoke test and timing pilot of about 1–3 A100 GPU-hours, then a locked run of at most 64.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<a id="chapter-3"></a>
## Chapter 3: Testing what explains the knapsack’s lead

_iterations 11–15_

**Chapter title.** Testing what explains the knapsack’s lead

**In one paragraph.** At memory limits of 5.155 and 5.762 gibibytes, the knapsack allocator, which assigns precision using module sensitivities, historically outscored the configuration selected for prose fidelity. The project now has two checks on that comparison and several competing explanations for the lead. We do not yet know whether the lead survives a byte recount and a change in benchmark composition, or which proposed search metric predicts correct answers.

**Learned.** An archived comparison on TREC coarse, a question-classification task, recorded 78.9% accuracy for the knapsack against 68.0% for the 16-bit floating-point model. This motivates checking which reference errors compression corrected. The scores alone cannot explain the knapsack’s lead over the search-selected configuration. C-0040 (the hypothesis that crossing a precision threshold in a few modules causes wrong answers) now has a specific test. Redistribute the same bit widths among compatible modules, learn cutoffs on one set of configurations, and test them on another. At fixed memory and average precision, the cutoffs must predict wrong answers better than a straight-line effect of bit width in the same modules. The threshold explanation still rests on reasoning alone.

**Tried and dropped.** The project parked premature stopping after a correct answer prefix. Its contribution to retrieval losses at the target budgets remains unknown.

**Direction changes.** The plan now pairs checks of the historical comparison with independent tests of two possible search metrics. One measures compression error in directions that distinguish competing answers. The other measures whether the model gives the same answer when demonstrations are shuffled without changing the correct answer.

**Open questions and next.** The cheapest checks require no graphics processing unit (GPU) time. Recount bytes and rescore the same archived answers under the historical eight-family panel and the six-task panel, with a paired uncertainty interval at each budget. Then time one synthetic prompt before a classification-inclusive pilot estimated at 2–4 GPU-hours. For the threshold test, first check whether the available bit widths and error counts can distinguish a cutoff from a gradual decline.

**Needs your attention.** The first brief proposing the competing explanations failed its faithfulness check. The explanations remain hypotheses. No decision is requested.

_Iterations 11–15 · written by codex from the checked briefs._

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0015](../iterations/0015-S1/) ⚠ | S1 diagnose | We now have a test for whether the historical advantage survives a change in benchmark composition, alongside two independent tests of why the winning configuration might answer more accurately. | S3 | prereg E-0010; prereg E-0011; prereg E-0012; 1 synthesis rejected |
| [0014](../iterations/0014-S3/) ⚠ | S3 hypotheses | The knapsack's lead over our search pick now has nine competing explanations with distinct predictions, instead of one open question. | S1 | +C-0037,C-0038,C-0039,C-0040,C-0041,C-0042,C-0043,C-0044,C-0045; 1 synthesis rejected |

<details><summary><b>0015</b> · S1 diagnose → S3 · brief</summary>

**What changed.** We now have a test for whether the historical advantage survives a change in benchmark composition, alongside two independent tests of why the winning configuration might answer more accurately.

**Question.** The knapsack, a sensitivity-based baseline allocator, outscored the project’s search-selected configuration at memory limits of 5.155 and 5.762 GiB. Do those wins survive a byte recount and a change from eight benchmark families to six tasks?

**Plan.** Re-score the same archived answers under both panels. At each target, measure the change in score difference and its paired 95% interval. Separately, use synthetic prompts to test whether the historical winner has less compression error along answer-separating directions or gives more consistent answers when demonstrations are shuffled.

**Why we think so.** The historical scores motivate the tests. The proposed mechanisms and runtime estimates are reasoning only. We do not yet know which mechanism predicts correctness when the two disagree.

**What would prove it wrong.** A target sign flip with an interval excluding zero for the panel change falsifies sign preservation there. A winning configuration that exceeds its byte limit loses its equal-budget interpretation.

**Disagreements.** The models differ on whether to prioritize the byte recount or score decomposition, and on how large a synthetic pilot is worthwhile.

**Next.** Run both archive checks at zero GPU-hours. Time one synthetic prompt, then run a classification-inclusive pilot. The shared pilot estimate is 2–4 GPU-hours, rising to 4–8 for the larger design.

_Synthesis by codex, checked by claude._

</details>

<details><summary><b>0014</b> · S3 hypotheses → S1 · brief</summary>

**What changed.** The knapsack's lead over our search pick now has nine competing explanations with distinct predictions, instead of one open question.

**Question.** Does a configuration pool built without the knapsack allocator (a sensitivity-based baseline) contain one that beats both the knapsack and a preset grid at 5.155 and 5.762 GiB? If not, why does the knapsack win?

**Result.** Two explanations are mundane: memory is miscounted, or the five configurations judged so far are too few. Four concern how compression error reaches decisions: error along answer-separating directions, a few modules with hard precision thresholds, compression fixing mistakes of the uncompressed 16-bit (FP16) model, and answer stability under shuffled inputs. Three concern retrieval generations: colliding keys, outdated values, and early stopping. Early stopping is parked.

**Why we think so.** All of this is reasoning only. One archived comparison supports the fourth. On TREC, a question-classification task, the knapsack scores 0.789 accuracy against 0.680 for FP16.

**What would prove it wrong.** Each idea has its own test. Recomputed memory matching reported memory kills miscounting.

**Disagreements.** The models disagree on whether the retrieval ideas matter at the target budgets, because archived gains there are in TREC. They also disagree on which GPU probe to run first.

**Next.** First, free checks of the archive: memory, FP16 overlap, and the target-budget retrieval share. Then timing tests of both probes, about 2–4 GPU-hours. Literature checks must come before any preregistration.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<a id="chapter-2"></a>
## Chapter 2: From an inconclusive audit to parallel diagnostic threads

_iterations 6–10_

**Chapter title.** From an inconclusive audit to parallel diagnostic threads

**In one paragraph.** The project wants a mixed-precision search that, under a hard memory limit, beats both the knapsack baseline (precision assigned from per-layer sensitivities) and a preset-grid baseline on items never used before. On Qwen3-8B at 16K tokens, the knapsack had beaten the configuration chosen for prose fidelity by 0.87 and 1.06 macro-score points at 5.155 and 5.762 gibibytes. The first experiment, E-0001 (an audit of fresh items and baseline outputs), ended inconclusive. Eleven required tasks had no fresh items left, and grid outputs for the 200-item HELMET evaluation (a long-context benchmark suite) were missing at every budget. The work then split into four threads, now each at the execute stage. Each has a cheap test of one possible explanation for the knapsack's lead. None of these tests has run yet.

**Learned.** All of this is reported but not yet formally audited. After deduplication, every LongBench task, msmarco and both TREC question-classification tasks have no fresh items. Six tasks still have hundreds to thousands each. The four specified tests are:
- T01: whether a constant preference among answer labels explains the knapsack's 78.9% TREC coarse accuracy, against 68.0% for the 16-bit model.
- T03: whether repeated questions make the archived confidence intervals look narrower than they are.
- T05: whether changing only the search seed picks different near-tied configurations.
- T06: whether key-cache precision predicts retrieval accuracy.

Every proposed mechanism is still reasoning only.

**Tried and dropped.** Earlier attempts to reweight prose fidelity, add margin probes, predict retrieval flips, or use symbolic copy or label probes did not produce a better selector. A uniform best-of-32 search was not reopened because there was no new mechanism to justify it.

**Direction changes.** The PI allowed a separately labelled "fresh six-task" verdict on the tasks that still have fresh items. The PI also noted that all current threads are diagnostics. The next proposals must each offer at least three derived search metrics or search methods, each with a falsifier and a small GPU test. C-0034, the claim that lower key-cache bits predict retrieval loss, must be restated as a derived quantity or dropped.

**Open questions and next.** These checks cost little or nothing:
- T03 and T06 replay stored scores at zero GPU-hours.
- T01 first inspects archived label scores. It may need about 3 GPU-hours if they are missing.
- T05 runs first on cached scores. Uncached, it would need about 93–144 GPU-hours, above the 64 GPU-hour limit per experiment.

We still don't know whether any independently generated configuration beats the knapsack.

**Needs your attention.** The T06 plan was applied even though the other model's faithfulness check rejected it twice. Please read it with care. Two older attention requests about charter section 7 look already answered by your 3 December decision and can be closed.

_Iterations 1–10 · written by claude from the checked briefs._

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0010](../iterations/0010-T06-S1/) ⚠ | S1 diagnose · T06 | Nothing new is measured yet. The test of whether key-cache precision predicts retrieval is now specified so that it cannot retire the idea on the wrong evidence. | S7 | +C-0035; prereg E-0005; 1 synthesis rejected |
| [0009](../iterations/0009-T05-S1/) | S1 diagnose · T05 | We identified the missing observation for C-0033 (search seeds select distinct near-ties): whether changing only the seed changes the final compression allocation. | S7 | prereg E-0003 |
| [0008](../iterations/0008-T04-S1/) ⚠ | S1 diagnose · T04 | The calibration-draw question for the knapsack's lead is now a registered, affordable experiment with a complete decision rule. Nothing has been measured yet. | S7 | prereg E-0006; 1 synthesis rejected |
| [0007](../iterations/0007-T03-S1/) | S1 diagnose · T03 | We now have a test for whether repeated questions account for the apparent precision of the lower-budget verdict. The verdict itself has not changed. | S7 | prereg E-0004 |
| [0006](../iterations/0006-T02-S1/) ⚠ | S1 diagnose · T02 | Nothing has been measured yet. We now have one frozen diagnostic that can tell apart three explanations of why the compressed model beats full precision on TREC coarse question classification. | S7 | prereg E-0008; 1 synthesis rejected |

<details><summary><b>0010</b> · S1 diagnose → S7 · T06 · brief</summary>

**What changed.** Nothing new is measured yet. The test of whether key-cache precision predicts retrieval is now specified so that it cannot retire the idea on the wrong evidence.

**Question.** Among intact configurations at equal memory (5.155 and 5.762 gibibytes, GiB), does the mean bit-width of the attention key cache predict retrieval accuracy better than mean weight bit-width?

**Result.** The proposal is a 0 GPU-hour analysis of stored outputs on json_kv, a task where the model must return the value associated with a queried key in a long JSON object. It first counts how many configurations rank oppositely on key and weight precision. It then compares the two predictors on held-out configurations. The knapsack baseline (an allocation built from per-layer FP16 sensitivities) is excluded from every fit.

**Why we think so.** This is reasoning only. Earlier logged swaps showed a small change in gold-answer log-probability (−6.06 to −6.27) when key bits were swapped. We infer from them that the key effect may be small; they do not settle it.

**What would prove it wrong.** Key-bit slopes that are clearly opposite in sign at the two budgets, with adequate variation. If weight precision predicts better instead, that challenges the comparative prediction but is not the registered falsifier.

**Disagreements.** One model treated a local key-precision change on one configuration as decisive. That test changes memory, so it is kept as a follow-up only.

**Next.** Run the CPU analysis (0 GPU-hours). Then check whether 32K-token outputs exist for the same configurations, to test the 16K-to-32K-token length prediction.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<details><summary><b>0009</b> · S1 diagnose → S7 · T05 · brief</summary>

**What changed.** We identified the missing observation for C-0033 (search seeds select distinct near-ties): whether changing only the seed changes the final compression allocation.

**Question.** At memory targets of 5.155 and 5.762 GiB, do three new Qwen3-8B searches choose different allocations with nearly equal prose-fidelity scores and different benchmark performance?

**Result.** The proposed experiment repeats the original 200-round search with fixed documents and reuses archived scores for exact matches. It locks all picks before comparing performance on the existing eight-family benchmark panel.

**Why we think so.** Historical logs from one search report an average gap of 1.10 macro points for prose-tied configuration pairs versus 1.08 for random pairs. Those figures show that archived allocations can differ. The prediction about new search seeds rests on reasoning only. We do not know yet whether the prediction holds.

**What would prove it wrong.** At either target, three seeds choosing the same allocation, or a benchmark range below 0.4 macro points, would defeat the prediction there. Reproducibly different prose scores would also defeat the near-tie explanation.

**Disagreements.** One model prioritized resampling archived documents and running one new seed. The other prioritized the registered three-seed comparison. Resampling measures document sensitivity, and one new seed gives only a pairwise comparison.

**Next.** Check archived replay, exact score reuse and benchmark costs first. A fully cached CPU check uses zero GPU-hours. Three uncached searches would require roughly 93–144 GPU-hours before benchmarking, above the 64 GPU-hour limit.

_Synthesis by codex, checked by claude._

</details>

<details><summary><b>0008</b> · S1 diagnose → S7 · T04 · brief</summary>

**What changed.** The calibration-draw question for the knapsack's lead is now a registered, affordable experiment with a complete decision rule. Nothing has been measured yet.

**Question.** The knapsack baseline beat `s0le` by 0.87 points at 5.155 gibibytes (GiB) and 1.06 points at 5.762 GiB. `s0le` is the allocation our search picked by matching the full-precision model's predictions on prose. The score is the average over eight benchmark families. Each lead comes from a single run of the weight quantizer's calibration step. Could the lead flip if only the calibration sample changed? This is hypothesis C-0032, supported by reasoning only.

**Result.** Both models propose re-quantizing both allocations, unchanged, with three matched calibration samples (the same examples for both). Each is scored on the full benchmark at both budgets with tokens and logits. A short timed pilot decides whether the run fits the 64 GPU-hour cap. If it does not, we stop and the question stays untested.

**Why we think so.** Reasoning only. The archived confidence intervals reflect which benchmark items were drawn, not which calibration sample was used.

**What would prove it wrong.** At both budgets, all three gaps favour the knapsack, their standard deviation is below 0.3 points, and every item-level interval is narrower than ±0.5 points. That counts against variability of the proposed size under this calibration procedure. Rare flips would not be ruled out.

**Disagreements.** One model wanted a cheap log-probability screen to stop early. Both reviews rejected it because it cannot detect benchmark reversals.

**Next.** First, read the calibration code and check that the archive can be replayed. Then the full run, about 26–42 A100 GPU-hours (extrapolated). Please confirm that re-quantizing the unchanged knapsack allocation this way is allowed.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<details><summary><b>0007</b> · S1 diagnose → S7 · T03 · brief</summary>

**What changed.** We now have a test for whether repeated questions account for the apparent precision of the lower-budget verdict. The verdict itself has not changed.

**Question.** Would the knapsack configuration’s advantage over the configuration selected for prose fidelity still exclude zero if all occurrences of each question were sampled together?

**Result.** At 5.155 GiB, one archived comparison gave knapsack a 0.87-point advantage on the eight-family average, with a 95% confidence interval of +0.11 to +1.60 points. We will keep every score and weight, reproduce that interval, and change which rows are drawn together. A synthetic calculation checks that a question shared by two classification tasks receives the same draw count in both.

**Why we think so.** The archive documents duplicate prompts and shared questions. Whether they consistently favor the same configuration is unknown. The expected effect on the interval is reasoning only.

**What would prove it wrong.** C-0031 (repeated questions erase the lower-budget result) is falsified if the query-clustered lower bounds stay positive at both 5.155 and 5.762 GiB.

**Disagreements.** One model emphasized variance inflation and shared documents. Both are informative diagnostics, but the registered decision uses the measured query-level endpoints.

**Next.** Lock the design, replay the stored scores, and audit the result. Estimated cost is a few CPU-hours and zero GPU-hours.

_Synthesis by codex, checked by claude._

</details>

<details><summary><b>0006</b> · S1 diagnose → S7 · T02 · brief</summary>

**What changed.** Nothing has been measured yet. We now have one frozen diagnostic that can tell apart three explanations of why the compressed model beats full precision on TREC coarse question classification.

**Question.** On 175 archived TREC coarse questions, the knapsack configuration scores 0.789 accuracy against 0.680 for the 16-bit full-precision model (FP16). Does it rank questions within each pair of classes better, or does it only shift label preferences?

**Result.** The plan is to score all six class labels for every question under four label renamings and three model configurations, all on L40S GPUs. The configurations are FP16, the knapsack, and the prose-search pick (a second compressed configuration whose accuracy matched FP16). From those scores we compute:
- the change in area under the receiver operating characteristic curve (AUROC) for each class pair;
- the comparisons that were corrected and spoiled;
- how strongly score changes vary from question to question.

Three FP16 passes set the noise floor.

**Why we think so.** Reasoning only. A constant preference shift cannot change ranking, so the ranking measurement separates the explanations.

**What would prove it wrong.** If the average ranking change lies within ±0.02, ranking did not improve on average for these 175 questions and four maps. Small or pair-specific gains would still be possible.

**Disagreements.** The two models disagreed on whether one run can separate the two preference-shift explanations. The design measures this directly.

**Next.** Archive check (0 GPU-hours), then at most 10 L40S GPU-hours.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<a id="chapter-1"></a>
## Chapter 1: Tracing the knapsack’s question-classification gain

_iterations 1–5_

**Chapter title.** Tracing the knapsack’s question-classification gain

**In one paragraph.** On Qwen3-8B, the sensitivity-based knapsack allocation beat the allocation selected for prose fidelity by 0.87 macro-score points at 5.155 gibibytes and 1.06 points at 5.762 gibibytes in archived evaluations. The project cannot yet repeat the full comparison on fresh items. A narrower archived result gives us a mechanism to test cheaply: a fixed shift in class preferences could improve question-classification accuracy while preserving how the model ranks questions for each pair of classes.

**Learned.** E-0001 (the fresh-item and baseline-output audit) was inconclusive. Its provisional inventory found eleven required tasks with no fresh question or source-text clusters, three disputed exclusions in PopQA, and missing grid-baseline outputs for the 200-item HELMET long-context evaluation at all ten memory budgets. C-0008 (archived accuracy on TREC coarse question classification) provides firmer evidence for the gain itself. With the original six labels and one fixed configuration per arm, the knapsack scored 78.9% at both target budgets against 68.0% for the 16-bit floating-point reference. The project log establishes the accuracy difference. The constant-preference explanation rests on reasoning alone.

**Tried and dropped.** The planned fresh evaluation across eight task families could not proceed with the available records. Six tasks remain candidates for a separate diagnostic with narrower coverage.

**Direction changes.** The classification thread advanced to E-0002 (the held-out class-preference test). For each budget and label map, it will estimate preference shifts on half the archived questions, apply them to the other half, then swap halves. It will also check whether the scores reproduce the generated answers on questions responsible for the gain.

**Open questions and next.** We do not yet know whether fixed preferences explain the gain or whether compression changes question ordering. First inspect the archived scores at zero graphics processing unit (GPU) cost. Recovering missing scores may require about three L40S GPU-hours. The fresh-item audit can separately trace the three disputed PopQA exclusions to earlier prompts.

**Needs your attention.** Decide whether charter section 7 permits reporting the six-task diagnostic after allocation choices are locked. The proposed wording retains the full eight-family fresh comparison against both the knapsack and preset-grid baselines as the success criterion.

_Iterations 1–5 · written by codex from the checked briefs._

| # | Stage | What changed | → Next | Outcome |
|---|---|---|---|---|
| [0005](../iterations/0005-T01-S1/) | S1 diagnose · T01 | We now have a test for whether a fixed preference among six answer labels explains the knapsack comparator’s TREC coarse accuracy gain. The mechanism is still unknown. | S7 | prereg E-0002 |
| [0004](../iterations/0004-S1/) ⚠ | S1 diagnose | The question "is the fresh-item shortage real, or an inventory error?" is now split into two independent zero-GPU tests, and both answers can be "yes" at once. | S3 | +C-0036; prereg E-0007; parked C-0022; 1 synthesis rejected |
| [0003](../iterations/0003-S3/) ⚠ | S3 hypotheses | The inventory identifies six tasks for a possible diagnostic, while the registered eight-family fresh verdict is infeasible with the current material. | S1 | +C-0029,C-0030,C-0031,C-0032,C-0033,C-0034; 1 synthesis rejected |
| [0002](../iterations/0002-S1/) ⚠ | S1 diagnose | – | S7 | +C-0022,C-0023,C-0024,C-0025,C-0026,C-0027,C-0028; prereg E-0001; 1 synthesis rejected |
| [0001](../iterations/0001-S2/) ⚠ | S2 find problems | – | S1 | +C-0014,C-0015,C-0016,C-0017,C-0018,C-0019,C-0020,C-0021; parked C-0017,C-0018; 1 synthesis rejected |

<details><summary><b>0005</b> · S1 diagnose → S7 · T01 · brief</summary>

**What changed.** We now have a test for whether a fixed preference among six answer labels explains the knapsack comparator’s TREC coarse accuracy gain. The mechanism is still unknown.

**Question.** Does compression favor some labels by a constant amount, or does it change which questions the model distinguishes correctly?

**Result.** On the original label map, the knapsack scored 78.9% versus 68.0% for the 16-bit floating-point reference at both 5.155 and 5.762 GiB, with one fixed configuration per arm. We propose learning the preference shifts on half the archived questions and applying them to the other half, then swapping halves. We will also check whether the label scores reproduce the generated answers on the questions responsible for the gain.

**Why we think so.** The accuracies come from the project log. The diagnostic rests on mathematical reasoning: adding a constant to a class pair’s log odds preserves the ordering of questions for that pair. No audited experiment has established the explanation.

**What would prove it wrong.** A held-out accuracy gap clearly outside ±2 percentage points, a material ordering change, or score shifts that vary too much by question would contradict the explanation.

**Disagreements.** The models differed on how to fit offsets, how to normalize question dependence, and when to test fresh questions. The proposed test fits paired scores and reports both normalization scales.

**Next.** Inspect the archived score records at zero GPU cost. Missing scores may require about three L40S GPU-hours. A separate 500-question transfer test would cost about 12 GPU-hours.

_Synthesis by codex, checked by claude._

</details>

<details><summary><b>0004</b> · S1 diagnose → S3 · brief</summary>

**What changed.** The question "is the fresh-item shortage real, or an inventory error?" is now split into two independent zero-GPU tests, and both answers can be "yes" at once.

**Question.** Are there really no unused question clusters left in required tasks (scarcity), or did the earlier inventory (E-0001) wrongly exclude some because it inferred exposure from reconstructed prompts rather than prompts actually run? A question cluster is a group of benchmark records that share a normalized question or source text.

**Result.** Run E-0002, an archive audit with two parts:
- Trace the three disputed PopQA clusters to prompts that were actually run.
- Certify, task by task, whether one required task is fully used. The search starts with the smallest provisionally exhausted task across all benchmarks.

**Why we think so.** This is reasoning only, backed by the failed audit of E-0001. Row counts alone cannot certify exhaustion, because duplicate rows can hide an unseen cluster.

**What would prove it wrong.** Every PopQA cluster is directly witnessed and no task can be certified exhausted.

**Disagreements.** The models disagree on two points. First, whether LongBench can be declared exhausted by arithmetic. Second, whether running grid (the baseline compression configuration) at only the two target memory budgets is useful. The registered rule needs grid HELMET-200 outputs at all ten budgets before the team can test whether a selected configuration beats both baselines.

**Next.** E-0002 needs about 2–4 central processing unit (CPU) hours and 0 graphics processing unit (GPU) hours. The verified counts then feed S3 (hypothesis and verdict design) and the costing of a full ten-budget grid run.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

</details>

<details><summary><b>0003</b> · S3 hypotheses → S1 · brief</summary>

**What changed.** The inventory identifies six tasks for a possible diagnostic, while the registered eight-family fresh verdict is infeasible with the current material.

**Question.** Why did the knapsack baseline, which assigns precision using layer sensitivities under a memory limit, beat the configuration selected by minimizing average prose distortion? Its archived leads were 0.87 and 1.06 macro-score points at 5.155 and 5.762 GiB.

**Result.** A blocking principal-investigator decision is needed on charter section 7. Proposed interim wording permits a six-task diagnostic after picks are locked. Success still requires fresh coverage across eight families and comparison with both knapsack and grid, the baseline that searches a preset grid of choices. HELMET is a long-context evaluation suite. Fresh clusters are distinct queries or source texts unseen in prior evaluation, diagnosis or calibration.

**Why we think so.** The inventory is provisional. The audit failed, and grid outputs for the 200-item HELMET evaluation are missing at every budget. Search instability, calibration sensitivity and class-label shifts are explanations based on reasoning only.

**What would prove it wrong.** Verified fresh clusters in every required task would overturn the exhaustion account. We still need enough independent items and paired baseline outputs to measure sensitivity.

**Disagreements.** One model prioritized tracing exposure. The other prioritized sampling new allocations. A small sample would usually miss a winner if only one allocation in a hundred wins.

**Next.** Trace three disputed PopQA exposures and rescore archived intervals for zero GPU-hours. Independently cost a search reseed from archived job times.

_Synthesis by codex, checked by claude._

</details>

⚠ = worth a second look (disagreement, kill, failed audit, rejected synthesis or claim, guard note, human input).
