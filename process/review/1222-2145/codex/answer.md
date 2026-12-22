# Recommendation

**Find out whether continued state quantization keeps restarting reasoning that the model could otherwise finish.** The strongest next experiment is a delayed intervention on the existing E-0187 trajectories. Keep the text and accumulated state intact until the model has spent another 4,096 tokens reasoning after reaching a consistent grid. Then stop quantizing subsequent writes and measure whether it recovers.

The newly completed E-0187 step 6b already provides unusually strong evidence for this direction. I independently read all 960 output rows from r51–r54, which finished between 21:44 and 21:47. The project's frozen scorer had not yet been recorded in the notebook.

| State treatment after reaching a consistent grid | Mean additional tokens to `</think>`, capped at 8,192 | Closed within horizon |
|---|---:|---:|
| HX, deployed throughout | 4,517 | 88.75% |
| ST, retain accumulated error but stop quantizing | 3,095 | 99.58% |
| SW, replace recurrent state with exact state and stop quantizing | 3,580 | 98.75% |
| EX, exact recurrent state throughout | 3,577 | 99.17% |

The decomposition is especially revealing.

| Contrast | Additional tokens | Approximate 95% item-bootstrap interval |
|---|---:|---:|
| Total effect, HX − EX | +939 | +621 to +1,246 |
| Subsequent writes, HX − ST | **+1,422** | **+1,094 to +1,751** |
| Accumulated recurrent state, ST − SW | **−485** | **−763 to −199** |
| Attention-cache history, SW − EX | +3 | −241 to +248 |

Source: `experiments/E-0187/step6b.md`, amended design, `code/score187s6.py`, and raw `E-0187/out/s6/s6_00..19.jsonl`. I calculated these independently using the recorded boundary and closing-token ID 248069, averaging three seeds per item. The bootstrap intervals are approximate and should be superseded by the frozen scorer.

**Removing the future source of error helps substantially more than restoring everything to exact state.** Under this intervention order, retaining the accumulated recurrent error actually shortens reasoning. This changes which mathematical quantity deserves investigation.

## The cheapest decisive experiment

Use the 128 of 240 HX continuations that are still reasoning at 4,096 tokens after the boundary. Freeze these prefixes before examining any new continuations.

Branch each identical prefix into the existing four treatments with fresh shared sampling seeds. Use the remaining 4,096 tokens of the original 8,192-token diagnostic horizon. Measure time to close, the probability of closing, and the rate of repeating already-correct cells before closure. Bootstrap by original item.

The primary comparison is HX versus ST. The important secondary comparison is ST versus SW. The existing driver already implements both interventions (`E-0187/code/br185.py`, `br184q.py`, `mkspecs187s6.py`).

This separates three explanations that currently lead to different research programs.

- **Late ST still rescues closure and reduces repeated checking.** Continued quantization sustains the failure even after thousands of redundant tokens. Investigate how successive write residuals reinforce each other at reads during verification. A useful cost should predict the additional persistence caused by continued writes.
- **Late ST fails, but SW rescues closure.** The damage has become stored in recurrent state. Estimate when that transition occurs and model the accumulation before it.
- **Neither intervention rescues closure, including EX on the same text.** Earlier quantization has already changed the reasoning trajectory. Move the intervention earlier and investigate the first return to checking after a completed deduction. A late write-error cost would miss the relevant event.

I would preregister a material rescue as at least 300 fewer restricted-mean tokens with a paired interval excluding zero. Report smaller effects and uncertainty separately. This is a proposed diagnostic threshold, motivated by the project's existing 290-token equivalence margin.

The new run should take roughly 1–2 RTX PRO 6000 GPU-hours with two fresh seeds, estimated from the completed 6b jobs. It uses the existing engine and does not require a new codec. Keep the 16,384-token cap for any subsequent accuracy verdict.

## What changed in six hours

### The previous direction answered an important question, then exposed a better one

The 16:56 decision correctly prioritized explaining why Q9 reduced forced KL while increasing cap failures.

- **16:55, E-0187 r32.** At equal measured memory, Q9 lost 1.7 accuracy points against HX1017+quad, with interval −4.1 to +0.6. All 33 paired accuracy losses were cap hits. Q9-only versus HX-only caps were 37 versus 16.
- **18:34–19:21, r35 and r38.** At sampled HX closing positions, Q9 had lower closing-token log probability even after selection correction. The exact-state reference changed the interpretation. HX itself had an elevated tendency to close. Restoring the two-bit heads and wider heads produced opposing effects, and a forced commitment immediately before closure had essentially no effect.
- **20:16, r44.** Exact-state free generation reached 92.4% accuracy against HX's 83.8% and Q9's 82.0%. Exact state solved 35 of the 37 Q9-only cap cases. Improving local closing probability alone cannot explain the ordering.
- **21:05, r49.** Raising every head to eight bits recovered 90.7% accuracy and reduced cap failures by 5.7 points against HX. This establishes substantial recoverable state-related damage, though the arm uses extra memory.
- **21:15, step 6a.** Across Zebra texts, HX repeated correct cells 46 more times per text, with interval 40–52. False statements were essentially unchanged. About two-thirds of the excess length arose after reaching a consistent grid. The result survived changing the coverage threshold from 80% to 100%.

Sources: `experiments/E-0187/log.md`, `step6a_text.md`, `results/stage2_fresh.json`, `results/step4_ab.json`, `results/step5_A8.json`.

The original closing-token investigation was productive. Its specific intervention hypothesis received little support. The more important discovery is that **the state can impair progress through reasoning long before the model decides to emit the closing token**.

Step 6b now establishes a causal contribution from the subsequent writes on identical prefixes. It leaves open whether that contribution is reversible during a prolonged failure, and whether repeated checking mediates it.

The secondary proposal in the 16:56 decision, decomposing local, inherited and cross terms on the 16 recorded histories, has no completed result I could verify. The new continuation evidence makes that decomposition more valuable if performed on histories selected for reasoning progress and repeated verification.

### The state-error research also advanced

E-0186 r66–r67 provides the strongest physical explanation available for the new behavioral result.

On four fresh Qwen3.5-9B histories, accumulated read error was 1.71 times the independent-write prediction under the three-bit codec. Removing a predicted error component reduced individual-write error by 29% yet increased accumulated read error by 46%. Ten heads accounted for 79% of the error. At eight bits the accumulation ratio was even larger, 5.49, although the intervention helped there.

Source: `experiments/E-0186/log.md`, 21:15 and subsequent blind reading, `code/accum186.py`.

This gives a concrete mathematical hypothesis. For propagated write residuals \(e_i\) reaching a future read,

\[
\left\|\sum_i e_i\right\|^2
=
\sum_i\|e_i\|^2+
2\sum_{i<j}\langle e_i,e_j\rangle .
\]

The second term can reverse the ranking obtained from individual write errors. The next model should test whether that term contributes specifically to prolonged verification in the deployed four-billion-parameter model.

The transfer is uncertain. E-0186 used a different model, four histories and a different width configuration. The larger accumulation ratio at eight bits also shows why the ratio alone cannot serve as the cost. Absolute error, its direction and its behavioral consequence all matter.

### Correction is currently too expensive

E-0188 produced two useful negative results.

The funded rank-four correction retained only 40% of the dense QERA gain on its pilot. The smaller SC8c correction helped at reduced widths, but funding it by narrowing 162 heads caused more damage than the correction recovered. The all-head design lost approximately 0.010 forced KL in both strata against the incumbent at equal bytes.

Source: `experiments/E-0188/log.md`, r13 at 16:57 and r14 at 17:20.

Selective correction remains possible. Its success depends on identifying which bytes can be taken cheaply and which errors have a meaningful behavioral consequence. Both are open questions. I would defer another funded design until the continuation experiment supplies a better target.

## Why this matters after three days

The project has made real progress toward the user's state-first goal, but its strongest results still rely on an existing cost.

On December 20, E-0177 demonstrated that the project's allocator using GGA's Eq. 8 beat native GGA+PW on MATH by 22.7 points at 7 MB, rising to 39.0 points with quad. It also beat STEP+PW and PACE at their respective matched budgets. The MATH advantage came almost entirely from fewer cap failures (`experiments/E-0177/report.md`, 17:12).

On December 21, E-0184 established that state interventions could rescue termination. W+ recovered 33.3 points on capped histories. Its equal-byte counterpart Wq03 retained 16.7 points with an interval touching zero. Restoring selected layers sometimes helped more than restoring all layers, even after the decode correction and parity checks (`E-0184/log.md`, 11:49–12:21).

Later that day, E-0185 showed why translating that result into an allocation method was difficult. Its causal predictor ranked read-energy error well, yet all five candidate prices failed the existing allocation rejection test. The future-read oracle captured much of forced KL, but the write-time prices favored Wc over W+, opposite their measured rescue ordering (`E-0185/log.md`, r40 and r42, 22:11).

Q9 has now supplied the same warning on a fresh, equal-memory, free-generation comparison. Better forced KL can coexist with more unfinished reasoning.

The latest result adds something qualitatively different. A state already containing quantization errors can outperform an exact replacement when subsequent quantization stops. The earlier observation that selective restoration sometimes beats complete restoration deserves renewed attention under this interpretation.

That is why I would keep P2/PW held, consistent with the user's December 22 request in `process/goal_sources.md`. A width-group comparison can identify where an intervention helps. The delayed continuation experiment can identify **when the error becomes consequential and whether its effects persist after its source is removed**.

## What is slowing progress

The weakest link is the transition from a mathematical error measure to a prediction about useful reasoning.

The project has generated several substantial ideas in three days, including temporal dither, future-read subspaces, deferred commitments, bounded correction and accumulated-error decomposition. The scarcity is in ideas that make different, testable predictions about free generation before the full allocator is built.

The practical improvement is to require each new state-cost proposal to predict an intervention ordering on existing trajectories before spending time optimizing hundreds of widths. The new 6b result is an unusually discriminating test case. A model that assigns positive damage to every accumulated residual and assumes restoring more state must help cannot explain the observed ordering without additional structure.

A second improvement is to score the behavioral intermediates alongside the physical error. In the delayed experiment, record first repeated verification, correct-cell repetitions per thousand tokens, and closure. Use the same histories to examine accumulated read error before those events. Freeze the predictions on a calibration subset and test them on separate items before using them for allocation.

This should shorten the interval between an attractive mathematical idea and evidence that can reject it.

## Comparison with the alternatives

| Direction | What it could establish in six hours | Priority |
|---|---|---|
| **Delayed stop and exact-state replacement** | Whether ongoing write damage remains reversible during prolonged checking, and whether accumulated error changes sign over time | Primary |
| Continue directly into accumulated-error modeling | A better physical account of correlated residuals and their width dependence | Next, conditional on the behavioral result |
| Exact state with matched logit noise | Whether generic perturbations alone reproduce prolonged reasoning | Strongest alternative if late state interventions fail |
| Selectively fund SC8c or resume mixed layouts | A possible equal-byte improvement | Defer until a credible score predicts which interventions help |
| Complete E-0189 | How much of the published-baseline gap survives adding three-bit widths and removing forced FP16 reserves | Continue independently |

The logit-noise idea in `E-0187/ideas/i3/design/answer.md`, T2, is particularly useful as a rival. Its weakness is that matching average vocabulary-wide logit variance does not preserve the temporal correlation or token-specific direction of recurrent errors. The existing state-swap experiment has a more direct interpretation and is cheaper to extend.

E-0189 should retain its allocated slots. Its amended design includes the fixed-pivot F3 comparison needed to distinguish the width menu from the FP16 reserve. Report MATH and Zebra separately and avoid attributing the original E-0177 margin to either factor until these comparisons finish (`E-0189/plan.md`, `log.md`, r2–r5).

Finally, the current length mechanism is specific to Zebra. On MATH, mean lengths were 7,949 for HX and 7,967 for exact state despite substantially different cap rates (`E-0187/log.md`, r49 reading). A successful Zebra mechanism is a candidate for the state-cost model. It still needs an independent MATH test and an equal-memory accuracy win before it meets G-80.

```review
direction: {next: "Score E-0187 r51-r54 formally, then branch the 128 HX continuations still open 4096 tokens after the consistent-grid boundary into HX, ST, SW and EX on identical prefixes. Measure continued checking and closure. Keep E-0189 running independently.", why: "Stopping subsequent quantization saves more reasoning time than complete state restoration. Determine whether ongoing writes sustain failure reversibly or have already changed the reasoning trajectory before designing another width cost.", evidence: "E-0187/out/s6/s6_00..19.jsonl, r51-r54, 960 rows, independent item-bootstrap reading: HX-ST +1422 tokens [1094,1751], ST-SW -485 [-763,-199], SW-EX +3 [-241,248]. E-0187 step6a_text.md: +46 repeated correct cells. E-0186 r67: accumulated/independent read error 1.71 at 3 bit, individual-write error -29% while accumulated error +46%. E-0185 r40: all five prices rejected.", test: "Two fresh shared seeds per surviving prefix, remaining 4096-token diagnostic horizon, paired item bootstrap. Primary HX-ST restricted mean time to close, secondary ST-SW, closure probability and repeated correct cells per 1000 tokens. Freeze a material rescue threshold of 300 tokens with interval excluding zero.", cost: "Existing results score on CPU. Approximately 1-2 RTX PRO 6000 GPU-hours for delayed branches using br185 and existing state actions. No new deployed codec.", decide: "If late ST materially rescues closure and reduces checking, model recurrent write reinforcement during verification on the deployed 4B model. If only SW rescues, locate the earlier transition to stored damage. If even EX fails to rescue, investigate earlier trajectory changes and the matched-noise rival. If intervals remain wide, retain uncertainty and add independent items before building an allocator."}
blockers: []
```