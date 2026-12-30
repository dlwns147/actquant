# Recommendation

**Finish step 300 on the 4B model, then test whether the new state-writing rule preserves more correct content within the memory limit.** This is the strongest lead in three days. It changes the source of the damage that the allocation score has struggled to predict. It also provides a substantially better setting in which to develop the whole-plan predictor the user requested.

There is one immediate correction. The current N8 replay again changes the reference model near the end of the text. Correct the reading before deciding whether the new method passes.

I would spend the next six hours on three comparisons, in this order.

1. **Does rounding less frequently improve a real gradual allocation?** Finish the existing X, F and G comparison, with the corrected reference window. X is the current method, F uses its prices with the new write rule, and G recalculates the prices under that rule.
2. **Does the improvement preserve useful information?** Grade the existing counter generations both over all required lines and within the common token limit. Measure newly introduced recall errors separately from errors inherited from earlier lines.
3. **Can a better allocation exploit the new write rule?** If G does little beyond F, measure whether a whole-plan predictor fitted to actual gradual schedules can identify better exchanges between state and KV heads. First establish that those exchanges have enough recoverable loss to justify fitting it.

Keep the 9B transfer stopped. The user's latest direction is explicit in `process/goal_sources.md:457–460`. Put the next consequential choice to the three models blind before committing the GPUs.

## What changed in six hours

The last review's two selected directions produced useful answers.

| Question | Evidence | What it establishes |
|---|---|---|
| Can direct search improve X's order? | E-0194 r3811–r3818, r3823, `slope294.txt` | Two directions survived correction for multiple comparisons. Together they gave 0.998 [0.977, 1.022] times X's KL on the held-back panel. No useful improvement demonstrated. |
| Could a different queue for each request help? | `pertext294.txt`, 16 texts, 38 queues | Choosing retrospectively on the same tokens gives 0.920 times X's KL. Choosing on one half of the blocks and judging on the other gives 1.011 [0.964, 1.050]. The apparent opportunity largely disappears. |
| Does gradual allocation improve content? | r3830, `grade295.txt` | Against X's own final widths applied from the beginning, gradual allocation gains 56.2 points at .50 and 22.5 at .60. At .60 the gain survives matching reach. |
| Can the learned whole-plan score improve the expensive late part? | r3865–r3872, `read301.txt` | Switching from X to the learned price halfway through gives 1.106–1.216 times X's late KL at N4 and 1.022–1.322 at N8. Neither fitted version earns adoption. |
| Can changing how state is stored remove substantial damage? | r3857–r3864, r3873–r3874, `read299*.txt` | Rounding once per nine writes reduces total KL at the final held plans by approximately 40%, 47% and 62% for N4, N8 and N16 respectively. |

The per-request result is sufficient to defer a selector based on earlier observed losses. It leaves open prediction from information available before compression. There is little reason to prioritize that experiment over the much larger effect in step 299.

The gradual-versus-static result is important. It establishes a real benefit from changing widths during generation. The remaining question is how much better the **choice of widths and their order** can become once the storage mechanism improves.

### What happened to the whole-model score?

The evidence supports a narrower conclusion than the repeated statement that there is no gain left in allocation order.

The predictor trained on whole-plan KL improved held end states by 23% and 15.9% in steps 236b and 240b. On actual gradual schedules, step 243 found its two variants **6.1% and 4.1% worse** than X across six conditions. Step 301 now rules out one plausible explanation for that failure. Even after preserving X's early choices, switching to the learned scores late fails.

The user asked whether a whole-allocation score works and whether an ActQuant-style predictor can be used. The answer is that **the training target matters substantially**. A predictor can rank plans held at fixed widths and still make poor decisions about an evolving schedule. The project has tested learned prices, direct search and one correction round. It has yet to demonstrate a successful iterative predictor trained on the actual gradual trajectories selected by its own search.

The history was available and eventually applied. `score_history.md` records meaningful static wins from alternatives to the gradient, including HG7 at 7 MB. `partner/p149` and the 14:03 log entry correctly brought the distinction between static and gradual performance back into the decision. Keep the negative result specific to the score and search actually tested.

## The root cause now worth pursuing

The past three days expose two different problems that have repeatedly been judged together.

**First, the benchmark rewards reaching the answer.** On December 27, the fixed-state P8 rival lost primarily through running out of memory (`E-0194/log.md`, 23:05 and 23:48). On December 28, changing forgetting produced large gains on natural answers. On December 29, that same kind of intervention lost 21.2 points of correct counter lines and introduced additional long-distance recall errors (r3572). At N4 .50, all 143 of X's 400 misses are associated with reaching the memory limit (`room257.txt`, r3757–r3758).

This explains why a better prediction score can fail to improve natural-answer accuracy and why a worse storage rule can appear attractive on mathematics. The user's concern about generality is supported by the project's own interventions.

**Second, the recurrent state is repeatedly quantized while it is also being updated.** The stored error changes the next quantization operation. A price measured around the accurate state can consequently misrepresent the cost of an entire sequence of writes.

The strongest new evidence is the change in the quality of the existing score when the writing rule changes.

| State width | Old predicted / measured KL | New predicted / measured KL |
|---|---:|---:|
| 6 bit | 2.55 / 2.75 | 0.61 / 0.67 |
| 4 bit | 14.12 / 75.13 | 4.43 / 4.66 |
| 3 bit | 25.54 / 49.15 | 12.57 / 12.92 |
| 2 bit | 460.41 / 236.89 | 237.31 / 158.88 |

Figures are millinats per token for uniform-width plans (`read300a.txt`, r3877–r3884). The new rule restores the correct ordering of widths and substantially improves calibration at 3–6 bits. The 2-bit prediction remains approximately 49% high.

This is an unusually productive result. It gives the researcher a way to improve both the storage method and the model of its cost.

There are three qualifications.

- The 8K and 16K results in step 299 use those lengths' **plans** on the same 3,072–5,120 token observation window. They provide no direct evidence yet about the accumulated error after generating 16K tokens.
- Removing the old write correction changes little in r3873–r3874. The new rule also changes the handling of pending key vectors. The earlier E-0187 control D4 gives strong supporting evidence for matrix rounding as the major cause, with KL 0.00922 against Q9's 0.00894 and the original 0.02132 (`E-0187/results/stage1.json`). The precise contribution of each change remains uncertain.
- The improvement in aggregate prediction does not ensure better head selection. Old and new head rankings correlate at 0.963–0.975. G versus F is therefore particularly informative.

### Why this lead took so long to return

The decisive earlier record was E-0187. Its buffered Q9 implementation already cut KL by more than half, yet natural answers changed by −1.7 points [−4.1, 0.6], with additional failures to finish. That was a reasonable reason for caution at the time.

The evidence relevant to that decision changed on December 29. The counter task made it possible to measure content independently of voluntary termination. Step 242 had also identified feedback between stored errors and quantization scales. Together those findings supplied a new reason to test Q9 on X's actual schedules.

The record was known. `score_history.md` explicitly includes Q9. The missing step was **reconsidering the earlier rejection when its evaluation condition changed**. Round i12 finally did this at 13:53.

I would change the research record so that every retired method includes the condition that would reopen it. For Q9 that condition was an evaluation where preserved information could be measured separately from finishing. When step 268 established such an evaluation, the project should have surfaced Q9 automatically.

This change would yield stronger ideas faster than simply commissioning more independent proposals around the current price formula.

## The cheapest decisive next test

### 1. Correct and finish the existing comparison

`code/mk301.py:53–65` inserts a 3-bit K-head cut in the final reference block. `code/mk300g.py:24–34` inherits that reference table. `code/read300g.py:7–17` discards the reference metadata when choosing the end of each paired measurement.

From `info300g.json`, **31 of 40 N8 texts extend beyond the reference's first cut**, covering 2,272 of 169,431 scheduled X-window tokens. None of the N4 windows overlaps it. The affected fraction looks small, but late losses are concentrated enough that the decision should be checked.

The previous review identified the same defect and `read285.py` already documents the correction. Use the saved per-token outputs, cut every comparison at the reference's first change, and report the original window alongside it. Apply the same correction to step 301. No new GPU work is needed unless the decision changes.

There is also a reading ambiguity. `mk300g.py:2–4` freezes the **whole span**, while `read300g.py:14` labels the last half as frozen. Use the whole span for the decision, beginning at X's first cut for all three arms. Keep the last half as supporting evidence.

Preserve the existing thresholds.

- F/X at most 0.90 with the upper confidence limit below one at both N4 and N8 supports the new write rule.
- G/F at most 0.97 with the specified confidence requirement at one length and no deterioration at the other supports recalculating prices.

If F succeeds and G fails, retain X's ordering under the new rule. That is a useful method improvement even if the original score survives.

### 2. Establish how much useful content can actually be recovered

The current counter test has a subtle limitation. At .50, X gets 63.3% of required lines right and ends at 6,285 tokens. The uncut Z gets 70.6% over its full output. At .60, X already matches Z at 70.6% (`grade269b.txt`).

The apparent 7.3-point opportunity at .50 includes lines that X cannot physically write. In `partner/p139.md`, Z writes 1,381 additional correct lines between tokens 6,285 and 6,797 alone. That accounts for **3.29 points of the 7.3-point difference** across 42,000 required lines, before counting anything later.

Use the saved Z, X and F generations to calculate:

- Correct required lines through the same token limit for all three.
- New recall errors on matched accesses where both generations had previously maintained the correct counter value.
- Missing lines, operation errors and arithmetic errors separately.
- Results by the distance to the earlier value, with uncertainty resampled by text.

`code/ext290.py` and `code/grade269.py` already contain most of this machinery. `code/grade300.py` currently reports correct lines, quarters, endings and token counts but omits the new recall errors promised in the 15:09 log.

Keep the frozen two-point improvement with a positive paired interval as the counter success criterion. If the matched Z–X difference is itself smaller than two points, record that the task has little demonstrated recoverable content at this reach. A failed two-point test in that situation would leave the storage hypothesis unresolved.

If F improves content, compare it against the strongest progressive rival with the same writing rule as a diagnostic, while retaining the user's settled baseline versions. PM-KVQ on GGA+PW mean 5 bits is the informative rival at both caps, with 52.2% and 62.9% correct lines. This separates the contribution of joint allocation from the benefit of a write rule available to either method.

Before claiming success, verify actual peak memory including the old queue if still allocated, temporary buffers and the 3,840-byte per-row counters. Report end-to-end tokens per second. The packed smoke in r3892 and the state-write time reduction from 29.66 to 10.71 ms are encouraging. They do not establish serving throughput or equal measured peak.

### 3. The strongest unmeasured alternative

The best remaining score idea is a **whole-schedule predictor of the incremental cost of exchanging two cuts**, trained under the improved write rule.

The reason is specific. Step 298 showed that moving 76 slow heads from 2 to 3 bits can recover 6.65 millinats at the final plan, against a predicted 1.29. Paying for those bits elsewhere reduced the benefit to 8.5%, and the real gradual queue reduced it further to 1.1% (`read298.txt`, `grade298.txt`). A score for allocating memory must predict both the benefit and the cost of the exchange over the period for which it remains in force.

Before fitting anything, take a small number of competing equal-byte head exchanges at actual release points under F. Keep the entire prefix identical. Replay each continuation through its subsequent cuts, including the next change of the affected heads. Compare the sign and magnitude of realized KL differences against F's prices and G's prices on separate text panels.

My proposed first screen is eight exchanges on 8–16 texts at N4 and N8 .50, with an estimated 1–3 GPU-hours using the existing paired replay machinery. This is an estimate, since the packed engine's full replay cost is still being established.

If an exchange selected on one panel saves at least 3% of whole-window KL on the other with a positive paired improvement, there is evidence for the user's predictor loop. Fit it on actual trajectories, add the schedules it selects, refit once, and judge on fresh texts against both F and G. Use no correctness labels in the score.

If even the best reproducible alternatives fall short, continue with the better validated write rule and measure its long-output accuracy. Do not spend another round varying global price multipliers.

## What would make the next six hours faster

The main delay was a decision about which question to pursue.

At 10:31, `partner/p144` put 9B second. At 11:05 the researcher promoted it after the held-plan correction missed its threshold. The gradual correction finished at 11:46. The log then explicitly records gs14 waiting for the 9B gate. The 4B storage experiment began at 13:54, after the user's intervention and round i12.

That is a **128-minute interval between the last gradual-price result and the first storage experiment**, equivalent to at most about 17 available gs14 card-hours if all eight were free throughout. The record does not establish that all those hours were recoverable. Step 299 was ready by 13:48, and the blind decision itself took about five minutes. The 9B jobs r3841 and r3843 consumed approximately 1.13 recorded GPU-hours together. The reference gate produced useful information, but it could not answer the user's current causal question.

The standing rule against copying model weights to gs14's `/SSD` is real (`process/sites.md`). It did not prevent the 4B work. The scheduling correction is to keep one independently agreed 4B causal test ready whenever a transfer job depends on Slurm. A failed score threshold should trigger reconsideration of the underlying problem before promoting the next model.

The current GPU evidence is less concerning. `gpu_use.txt` reports 31 observed gs14 card-hours at 63% mean utilization, 2% idle and 25% slow. The two identified slow spells belong to the fill-price computation. r3879 records approximately 294 seconds per text and completes successfully. Profiling that implementation is worthwhile before another large price fit, but the record does not justify counting all low-utilization time as wasted. The latest replay jobs began using the cards at 15:21.

The other recurring delay comes from copying experiment-specific readers. The reference-cut correction was already understood at 09:51 and reappeared in steps 301 and 300. Put the common-window calculation and validation in one shared reader, with a test that fails whenever a nominally uncut reference has a scheduled change inside the measured interval.

**Overall judgment:** The project has moved from searching for small improvements to X's prices toward a plausible cause of their failure. That is the largest advance of this review window. The next decision should depend on whether correcting that cause improves real gradual schedules and preserves useful information within the memory cap. The running experiments can answer most of that question once their readout is corrected. Their final results were still unavailable at the review snapshot.

```review
direction: {next: "Finish step 300 on 4B, correct the reference window, and measure the buffered write rule's content gain at matched reach before testing a trajectory-trained allocation predictor.", why: "Repeated state rounding produces large avoidable damage and distorts the existing price model. Earlier whole-plan predictors improved held plans but lost on gradual schedules. The buffered rule changes both the damage and its predictability.", evidence: "E-0194 r3857-r3864 and r3873-r3874, read299*.txt: final held-plan KL ratios .598/.531/.380. r3877-r3884, read300a.txt: 4-bit prediction improves from 14.12 versus 75.13 to 4.43 versus 4.66. r3865-r3872, read301.txt: learned late prices 1.022-1.322 times X. grade269b.txt: X 63.3/70.6 correct lines.", test: "Use saved step 300 outputs for clean whole-window F/X and G/F at N4 and N8 .50, then compare X, F and uncut Z through the same token limit and on new matched recall errors at .50/.60. If worthwhile, test eight equal-byte exchanges on actual buffered continuations before fitting a predictor.", cost: "No additional GPU time for corrected grading. Approximately 1-3 GPU-hours for the proposed exchange screen, plus measured-peak and natural-answer validation if supported.", decide: "Adopt buffered writing for validation if F/X is at most .90 with upper confidence limit below one at both lengths. Adopt new prices only if G/F meets the frozen .97 rule. Require the frozen two-point counter gain with positive paired interval for a content win. If reliable exchanges recover at least 3% whole-window KL, fit and refit the trajectory predictor. Otherwise retain the best validated queue and stop local repricing."}
blockers:
  - {claim: "The running N8 replay cannot measure divergence from an unchanged reference over its declared full window.", evidence: "E-0194/code/mk301.py:53-65 inserts a final K-head cut in R. code/mk300g.py:24-34 inherits it. code/read300g.py:7-17 ignores R's first cut. info300g.json shows overlap in 31 of 40 N8 texts, totaling 2,272 positions.", fix: "End every paired sum at the earliest of the reference's first cut and the arms' common end. Use the frozen whole span from X's first cut, report full-window sensitivity, and repeat with an uncut reference only if the verdict changes. Apply the same correction to step 301 and centralize the reader."}
```