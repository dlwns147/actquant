# Recommendation

**Test whether changing the order of state and KV cuts preserves more information than X at the same memory and reach.** Start with the existing counter task at .50. This is the strongest opportunity to improve the search within the user's current scope, and it can proceed while the two questions awaiting the user remain open.

The project now has evidence for both sides of a genuinely joint decision.

- Lowering KV precision damages retrieval of older values. Spending state bytes to protect KV could prevent that.
- Lowering state precision can leave damage that persists after precision is restored. Spending those state bytes too early could make matters worse.

X prices individual cuts by their estimated damage per byte freed now. It averages calibration positions and commits greedily. It has no explicit comparison of the consequences of taking two otherwise necessary cuts in opposite orders. That comparison is especially important because KV grows and state does not (`experiments/E-0194/code/sched179.py`, `prices` and `solve`).

The opportunity was already identified in `ideas/i4/codex/answer.md:62–66`. The researcher read that answer at 15:23. Its condition for proceeding, demonstrated content loss under X, was subsequently met. **The missing step is to act on that evidence.**

## What changed in six hours

The last review's chosen direction was productive. It established a substantially better way to investigate allocation, although its original benchmark failed.

| Test | Finding | Consequence |
|---|---|---|
| Step 266, r3556–r3562 | Uncompressed belief tracking scored 33.4%, below the 50% reference gate. | Correctly dropped as a verdict task. |
| Step 267, r3563–r3566 | X beat shuffled state heads by 4.0 [2.9, 5.2] points. X versus PM-KVQ was +1.3 [−1.9, 4.6]. | Suggestive evidence only. The failed reference gate prevents a conclusion about allocation. |
| Step 268, r3567–r3574 | On interleaved counters, changing KV from 4 to 2 bits added 7.8 [6.1, 9.8] new recall errors per 100 matched accesses over 32 lines back. Eight-bit state versus uncompressed added approximately zero there. | A measurable loss of old content, separate from reaching the end. |
| Step 268, r3572 | The forgetting recipe reduced correct lines from 70.6% to 49.5%, added 4.9 [3.5, 6.4] distant recall errors per 100 and reduced natural endings from 97% to 52%. | Keep the recipe out. Its benefit on maths does not generalize here. This was a bundled intervention, so individual forgetting parameters remain unidentified. |
| Steps 269b/c, r3584–r3593 | X beat all four progressive KV rivals at both settled caps, including fixed GGA+PW at mean 4, 5 and 6 bits. | The joint method protects actual content on this diagnostic. There is now a meaningful incumbent to improve. |
| Step 270, r3583 | Published Countdown reference accuracy 33%, natural endings 76%. | Correctly dropped. Published confirmation remains open. |

Sources are `E-0194/log.md`, 15:59–17:31, `grade267f.txt`, `grade269b.txt`, `pair269_part1.txt` and `grade270_A.txt`.

The strongest result is the comparison against the mean-five-bit GGA+PW rival.

| Counter result | .50 | .60 |
|---|---:|---:|
| X, required lines correct | 63.3% | 70.6% |
| Best fixed-state progressive rival | 52.2% | 62.9% |
| Paired advantage | +11.1 [8.7, 13.4] | +7.7 [5.1, 10.6] |
| Advantage inside the designated common window | +9.0 [5.7, 12.3] | +11.5 [8.0, 15.2] |
| Difference in new recall errors per 100 matched accesses | −1.81 [−2.39, −1.24] | −2.28 [−2.98, −1.64] |

At .50, X reaches 6,285 tokens against that rival's 5,389. Much of the whole-task advantage therefore still comes from reach. At .60 their natural ending rates are 95% and 93%, and X matches the 70.6% reference with eight-bit state and four-bit KV. That is a valuable confirmation, with little demonstrated room for further improvement at .60.

These are 100 internally generated development examples, one sample per example, one model and ledger memory. They establish neither general benchmark superiority nor equal measured peak memory. The comparison is against the project's ports. [PM-KVQ's published method](https://arxiv.org/html/2505.18610v1) also includes block sensitivity and positional calibration, so the distinction matters.

## Where the remaining opportunity lies

The two most informative analyses of the afternoon are `partner/p130.md` and `partner/p131.md`.

At .50, X and the unlowered reference have the following new recall errors on accesses where both had maintained the relevant counter correctly.

| Lines | X | Reference | Excess |
|---|---:|---:|---:|
| 1–115 | 67 | 77 | −10 |
| 116–260 | 241 | 188 | 53 |
| 261–375 | 280 | 145 | 135 |

The last interval contains 5,040 matched accesses. Its excess is **2.68 errors per 100**. Of those 135 excess errors, 81 occur before X finishes lowering every KV unit to two bits at generated token 5,645. Another 54 occur afterward.

This separation changes the research question. Before that boundary, the scheduler can still exchange state and KV precision. After it, any benefit of a different earlier order that survives convergence to identical widths is evidence that the history of allocation matters.

There is also a hard limitation. Of 3,081 missing correct lines relative to the reference, 2,056 occur in lines 376–420, beyond normal reach. A different ordering of the same minimum widths cannot recover that capacity. Judge the proposed mechanism on the recoverable portion, and retain whole-task correctness as the practical verdict.

## The cheapest decisive comparison

### 1. Construct two schedules on the CPU

Use `mk269b.py`, `sched179.py` and `verify179.py` with the saved 32-text prices.

Starting from X, select a contiguous interval of its actual mixed state and KV cuts preceding the late recall loss. Construct two orders over the same cuts.

- **State earlier** advances the cheapest remaining state reductions and delays the KV reductions.
- **KV earlier** does the reverse.

Preserve the order within each head, the codec, correction, signs, exact window and cap. Recompute each cut at its first necessary overflow. Require the two schedules to converge to the same width vector and have the same final reach as X. Check the full ledger and print the actual width differences before launching.

Choose the interval by the largest feasible separation in KV precision over time that reconverges before the all-two-bit boundary, without looking at correctness. If there is no meaningful feasible separation, that is already a useful result about the search space.

### 2. Measure the consequence on identical prefixes

Use a small set of counter traces with known earlier values. Replay X and both orders on identical tokens. Record the log probability of the previously written value, the margin against competing values, and next-token KL.

Separate three periods.

- Before the schedules diverge, predictions should agree to the engine's reproducibility floor.
- While widths differ, the comparison measures the immediate state–KV tradeoff.
- After widths coincide, any persistent difference measures the consequence of the earlier order.

Use the restoration machinery of step 256 on a few decisive prefixes if the last difference is appreciable. Restoring state and KV separately distinguishes the memory carrying the damage.

This is a stronger causal comparison than simply multiplying all KV prices. A multiplier is a useful simple rival if the immediate tradeoff proves to be the explanation.

### 3. Run the natural generation comparison

Reuse r3584 as X and run the two new schedules on the same 100 examples. The observed cost of r3584 was 0.429 GPU-h (`jobs.jsonl`). Two comparable arms should cost about **0.9 GPU-h**, plus the prefix experiment, for which I would budget 1–2 GPU-h initially.

Freeze the decision before reading outputs. I propose one fewer new recall error per 100 matched accesses in lines 261–375 as the minimum worthwhile effect, approximately 37% of the observed excess. Bootstrap by text and account for the two comparisons. Report missing lines, operation errors, natural endings and required-line correctness beside recall. Matched accesses alone can select different surviving histories across arms.

- **If one order improves recall and the advantage persists after reconvergence**, build a search that compares the cumulative predicted loss of alternative feasible cut orders, including their subsequent state error. Test that prediction against X and a uniform KV-price adjustment on untouched traces before using it.
- **If the advantage exists only while widths differ**, estimate the state–KV exchange rate from the controlled forks. A simple recalibration may be sufficient. Require a more elaborate score to beat it.
- **If neither direction improves X and the upper bound excludes the proposed minimum**, park this ordering mechanism for the tested setting. If uncertain, buy one larger feasible separation or independent sample.

A winner must subsequently survive the settled .60 comparison and the original maths and puzzle tasks separately. Keep the existing fixed GGA+PW rivals in the table. Do not fit a scheduler to counter correctness.

## Why this direction now

The preceding three days explain why another calibration score is a weaker first purchase.

**December 26–27 established that the memories do different jobs.** Step 137, r1505, attributed about 93% of the margin change from exchanging a listed fact to KV and approximately 7% to state. In step 164, cheap state reductions were consistently preferable to the second KV reduction, whereas the first KV reduction was substantially harder to price correctly. In f164h, r2711, expensive and cheap KV heads were ordered correctly in all 64 contrasts, but a fixed ranking made the same choices (`exch164.txt`, `exch164_rule.txt`, `log.md`, 12-27 20:54 and 12-28 00:18).

That record says the unresolved problem is more likely to be **when to exchange the two stores** than discovering another ranking of the obvious heads. The older codec and fixed-text endpoint limit how far that conclusion transfers.

**December 28 demonstrated the limits of changing the state alone.** At N8 .50 X scored 58.2% against 45.5% for the strongest fixed GGA+PW progressive rival. At .60 the corresponding difference was only +4.5 [−1.2, 10.2]. Early two-bit slow heads improved maths while damaging puzzles. Restoring precision for the answer failed against simple prompt choices at longer lengths (`RESEARCH.md`, r3185–r3219, r3285–r3325, r3463–r3470).

**December 29 supplied evidence for a history effect.** After a temporary 128-token two-bit state intervention, restoring clean state removed 80% [79, 81] of late damage, whereas restoring clean KV removed 1% [−1, 2] at lag 1,536–2,048 (step 256, r3518–r3525, `read256.txt`). That result concerned an artificial intervention on reasoning traces. It does not establish that actual X exchanges have the same effect. The counter comparison finally supplies a way to find out.

The user's latest direction at 17:00 is decisive here. The aim is a demonstrably better score, method or solution. Showing that X beats existing baselines is insufficient (`process/goal_sources.md`, 12-29 17:00–17:0x).

## Comparison with the other directions

**Continuing the need-weighted score.** Step 271 demonstrated that withholding old context identifies recall-heavy tokens. It did not establish that weighting those tokens improves allocation. The implemented gradient gave squared weights and cross-token terms. The intended weighted Fisher calculation remains untested. The observed queue overlap of 90–93% missed the frozen rejection criterion, and p131 subsequently found a repeatable shift toward protecting KV in 67 of 70 overlapping four-text subsets. Its magnitude was only 0.35 percentage points of freed bytes (`price271b.txt`, `partner/p130.md`, `partner/p131.md`, log 18:13 and 18:56).

Setting aside a full calibration run is reasonable. The size of the shift alone cannot establish that its accuracy effect is negligible, particularly around sensitive heads. The proposed larger controlled exchange tests whether moving in that direction helps at all. If it does, the cheapest observation that would revive the weighted score is a within-text permutation control using the intended weighting, followed by comparison against a uniform shift of the same size.

**The strongest alternative is selective KV protection by token position.** It follows directly from the distant-recall loss. The CPU accounting in `feas272.py` and the log at 18:56 substantially improves its case. X's available bytes above minimum KV can hold 16 full four-bit blocks at generated token 3,500 and 10 at 4,250, against approximately eight or nine blocks containing current counter values. At 5,000 only five blocks fit, and by 5,645 none do without additional state cuts.

The cheapest meaningful observation, once the user permits this stage, is a budget-feasible oracle that protects live-value blocks against a matched random choice, measuring distant recall before the floor. That would establish how much position selection could return. A gain requiring further state reductions would still need the exchange analysis recommended above. The user explicitly deferred token-position search on December 27 at 19:29–19:31. Waiting for permission on that direction is appropriate.

**Published task discovery should continue alongside the experiment.** The failed reference gates and the 19:48 review of alternatives provide a reasonable explanation for the absence of a confirmation task. Another broad benchmark sweep is unlikely to answer which allocation decision X gets wrong. Use a small reference screen for published tasks requiring retrieval of previously generated intermediate values. Keep counters explicitly diagnostic until the user resolves the evaluation choice.

## What slowed progress and what to change

The main constraint was **the transition from finding a mechanism to testing a different decision**. There was no shortage of ideas.

1. **A useful proposal was read but its condition was not revisited.** The i4 exchange proposal waited for evidence that X loses content. Steps 268–269 and p130 supplied it. The work instead moved from the weighted score to token positions and then to waiting. The logs at 19:48 and 20:46 report all eight gs14 cards free since 18:46. That is two hours by the last documented check, or 16 available card-hours, with no evidence that a ready job was withheld. The missed opportunity was preparing the next comparison. Add a short list of conditional experiments to the active plan, each with the observation that activates it. Revisit those conditions when a result is read.

2. **The development comparison was bought twice in part.** The .639 and .55 X/N runs consumed about 1.19 GPU-h together (r3575, r3576, r3578, r3579). They supplied useful mechanism evidence, but the settled .50/.60 comparison and fixed GGA+PW rivals then had to be run separately. The user's immediate clarification at 17:0x fixed this. Put the settled caps and rival matrix in the task generator's default comparison specification. Additional caps should answer an explicitly different question.

3. **The price experiment spent roughly 3.94 GPU-h before confirming the mathematical weighting and runtime.** The slow Python row loop was subsequently replaced, reducing 870 seconds per text to 185 seconds in r3608. That is real progress. The fast implementation remains a screening tool pending stronger verification of state-only choices (`cmp271f.txt`, log 18:13, p131). Before the next price batch, require a single-text timing and a small numerical example checking the intended estimator against direct calculation. This would have exposed both the cost and the squared-weight issue before launching eight parts.

Launching step 267 before the reference gate cost approximately 1.86 GPU-h across r3563–r3566. It yielded useful secondary evidence and was a deliberate latency tradeoff while cards were free. I would retain that option for inexpensive pilots, while preparing an independent fallback rather than committing all dependent arms when the reference is uncertain.

I found no evidence that a running experiment violates a constraint. The outstanding decisions concern the next research direction. The exchange test is available within the existing one-text, head-level scope, with no change of benchmark policy or codec required.

```review
direction: {next: "Test opposite feasible orders of the same state and KV cuts around X's late counter recall loss at .50, preserving the cap, final widths and reach.", why: "The current price ranks heads well but does not explicitly compare the lasting consequences of different cut orders. Distant KV recall loss and persistent state damage make that joint decision worth testing now, within the user's existing scope.", evidence: "E-0194 ideas/i4/codex/answer.md:62–66; step 256 r3518–r3525 clean state removes 80% of late damage and clean KV 1%; r3584–r3593 X leads the strongest fixed-state progressive rival by 11.1 and 7.7 points; partner/p130.md and p131.md show 280 versus 145 late recall errors, 81 excess before minimum KV and 54 afterward; sched179.py solve; goal_sources.md 12-29 17:00.", test: "CPU-verify state-earlier and KV-earlier schedules against X. Replay identical prefixes and compare old-value logits during and after width convergence, then run the two schedules on the same 100 counter texts. Freeze one fewer new recall error per 100 matched accesses in lines 261–375 as the proposed worthwhile gain, with missing lines and whole-task correctness alongside.", cost: "About 0.9 GPU-h for both natural arms using r3584's observed runtime, plus an estimated 1–2 GPU-h for the initial paired replay. Schedule construction and ledger checks need no GPU.", decide: "If a meaningful recall gain survives convergence, develop and validate a history-aware exchange search against X and a uniform KV-price adjustment. If it lasts only while widths differ, recalibrate the exchange rate first. If both directions exclude a worthwhile gain, park ordering for this setting and prioritize the budget-feasible positional oracle once authorized. Resolve an inconclusive result with one stronger comparison."}
blockers: []
```