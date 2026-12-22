# Research review 1222-2145 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-22 21:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1222-2145 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Score E-0187 r51-r54 formally, then branch the 128 HX continuations still open 4096 tokens after the consistent-grid boundary into HX, ST, SW and EX on identical prefixes. Measure continued checking and closure. Keep E-0189 running independently.
- why: Stopping subsequent quantization saves more reasoning time than complete state restoration. Determine whether ongoing writes sustain failure reversibly or have already changed the reasoning trajectory before designing another width cost.
- evidence: E-0187/out/s6/s6_00..19.jsonl, r51-r54, 960 rows, independent item-bootstrap reading: HX-ST +1422 tokens [1094,1751], ST-SW -485 [-763,-199], SW-EX +3 [-241,248]. E-0187 step6a_text.md: +46 repeated correct cells. E-0186 r67: accumulated/independent read error 1.71 at 3 bit, individual-write error -29% while accumulated error +46%. E-0185 r40: all five prices rejected.
- test: Two fresh shared seeds per surviving prefix, remaining 4096-token diagnostic horizon, paired item bootstrap. Primary HX-ST restricted mean time to close, secondary ST-SW, closure probability and repeated correct cells per 1000 tokens. Freeze a material rescue threshold of 300 tokens with interval excluding zero.; cost: Existing results score on CPU. Approximately 1-2 RTX PRO 6000 GPU-hours for delayed branches using br185 and existing state actions. No new deployed codec.
- decide: If late ST materially rescues closure and reduces checking, model recurrent write reinforcement during verification on the deployed 4B model. If only SW rescues, locate the earlier transition to stored damage. If even EX fails to rescue, investigate earlier trajectory changes and the matched-noise rival. If intervals remain wide, retain uncertainty and add independent items before building an allocator.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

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

#### The cheapest decisive experiment

Use the 128 of 240 HX continuations that are still reasoning at 4,096 tokens after the boundary. Freeze these prefixes before examining any new continuations.

Branch each identical prefix into the existing four treatments with fresh shared sampling seeds. Use the remaining 4,096 tokens of the original 8,192-token diagnostic horizon. Measure time to close, the probability of closing, and the rate of repeating already-correct cells before closure. Bootstrap by original item.

The primary comparison is HX versus ST. The important secondary comparison is ST versus SW. The existing driver already implements both interventions (`E-0187/code/br185.py`, `br184q.py`, `mkspecs187s6.py`).

This separates three explanations that currently lead to different research programs.

- **Late ST still rescues closure and reduces repeated checking.** Continued quantization sustains the failure even after thousands of redundant tokens. Investigate how successive write residuals reinforce each other at reads during verification. A useful cost should predict the additional persistence caused by continued writes.
- **Late ST fails, but SW rescues closure.** The damage has become stored in recurrent state. Estimate when that transition occurs and model the accumulation before it.
- **Neither intervention rescues closure, including EX on the same text.** Earlier quantization has already changed the reasoning trajectory. Move the intervention earlier and investigate the first return to checking after a completed deduction. A late write-error cost would miss the relevant event.

I would preregister a material rescue as at least 300 fewer restricted-mean tokens with a paired interval excluding zero. Report smaller effects and uncertainty separately. This is a proposed diagnostic threshold, motivated by the project's existing 290-token equivalence margin.

The new run should take roughly 1–2 RTX PRO 6000 GPU-hours with two fresh seeds, estimated from the completed 6b jobs. It uses the existing engine and does not require a new codec. Keep the 16,384-token cap for any subsequent accuracy verdict.

#### What changed in six hours

#### The previous direction answered an important question, then exposed a better one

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

#### The state-error research also advanced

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

#### Correction is currently too expensive

E-0188 produced two useful negative results.

The funded rank-four correction retained only 40% of the dense QERA gain on its pilot. The smaller SC8c correction helped at reduced widths, but funding it by narrowing 162 heads caused more damage than the correction recovered. The all-head design lost approximately 0.010 forced KL in both strata against the incumbent at equal bytes.

Source: `experiments/E-0188/log.md`, r13 at 16:57 and r14 at 17:20.

Selective correction remains possible. Its success depends on identifying which bytes can be taken cheaply and which errors have a meaningful behavioral consequence. Both are open questions. I would defer another funded design until the continuation experiment supplies a better target.

#### Why this matters after three days

The project has made real progress toward the user's state-first goal, but its strongest results still rely on an existing cost.

On December 20, E-0177 demonstrated that the project's allocator using GGA's Eq. 8 beat native GGA+PW on MATH by 22.7 points at 7 MB, rising to 39.0 points with quad. It also beat STEP+PW and PACE at their respective matched budgets. The MATH advantage came almost entirely from fewer cap failures (`experiments/E-0177/report.md`, 17:12).

On December 21, E-0184 established that state interventions could rescue termination. W+ recovered 33.3 points on capped histories. Its equal-byte counterpart Wq03 retained 16.7 points with an interval touching zero. Restoring selected layers sometimes helped more than restoring all layers, even after the decode correction and parity checks (`E-0184/log.md`, 11:49–12:21).

Later that day, E-0185 showed why translating that result into an allocation method was difficult. Its causal predictor ranked read-energy error well, yet all five candidate prices failed the existing allocation rejection test. The future-read oracle captured much of forced KL, but the write-time prices favored Wc over W+, opposite their measured rescue ordering (`E-0185/log.md`, r40 and r42, 22:11).

Q9 has now supplied the same warning on a fresh, equal-memory, free-generation comparison. Better forced KL can coexist with more unfinished reasoning.

The latest result adds something qualitatively different. A state already containing quantization errors can outperform an exact replacement when subsequent quantization stops. The earlier observation that selective restoration sometimes beats complete restoration deserves renewed attention under this interpretation.

That is why I would keep P2/PW held, consistent with the user's December 22 request in `process/goal_sources.md`. A width-group comparison can identify where an intervention helps. The delayed continuation experiment can identify **when the error becomes consequential and whether its effects persist after its source is removed**.

#### What is slowing progress

The weakest link is the transition from a mathematical error measure to a prediction about useful reasoning.

The project has generated several substantial ideas in three days, including temporal dither, future-read subspaces, deferred commitments, bounded correction and accumulated-error decomposition. The scarcity is in ideas that make different, testable predictions about free generation before the full allocator is built.

The practical improvement is to require each new state-cost proposal to predict an intervention ordering on existing trajectories before spending time optimizing hundreds of widths. The new 6b result is an unusually discriminating test case. A model that assigns positive damage to every accumulated residual and assumes restoring more state must help cannot explain the observed ordering without additional structure.

A second improvement is to score the behavioral intermediates alongside the physical error. In the delayed experiment, record first repeated verification, correct-cell repetitions per thousand tokens, and closure. Use the same histories to examine accumulated read error before those events. Freeze the predictions on a calibration subset and test them on separate items before using them for allocation.

This should shorten the interval between an attractive mathematical idea and evidence that can reject it.

#### Comparison with the alternatives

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

## D2 (direction)
- next: Score step 6b when r53/r54 land; then, in the same boundary-swap harness, split the named channel by kind of error (GDN named: boundary arms SW-g = exact state with per-head fitted gain only, SW-n = exact state plus the residual of that fit; WRITES named: the same gain-only vs matched-energy-noise split on post-boundary writes; KV named: go to the first ~2,000 tokens). Keep P2/PW held. Before E-0189 scores, freeze each available currency's predicted ordering of its arms (Eq. 8, p69, r30 table sum).
- why: 6b locates the damaging error in time but a width cost needs the property of the error that causes lengthening; squared short-window read error is shown to be the wrong property (Q9: KL 2.4x lower, caps higher; write errors add coherently; damage appears >2,048 tokens after the solved point). The 6b harness gives a free-generation causal answer in ~25 min wall, so the next step should reuse it instead of full 634-item arms or head-group swaps.
- evidence: E-0187/log.md r32 (Q9 -1.7 [-4.1,+0.6], all losses caps), r44 (EE 92.4 / HX 83.8 / Q9 82.0; caps 7.4/14.5/17.8), r49 (A8 90.7, caps 8.8), step6a_text.md items 3,5 (HX +588 before / +1,043 after grid; Q9 +345 / +1,506), step6b.md:29-30 (+46 within 2,048, +871 within 8,192), jobs.jsonl s6main_0 wall 1,382 s; E-0186/log.md r67 (accumulated/independent 1.71 and 5.49; V -29 % per write, +46 % accumulated); ideas/i1/decision/tried.md:30 (recall cost = readout MSE only under independent additive error); goal_sources.md:153
- test: On the 6b items and seeds, R = tokens from boundary to </think> (cap 8,192): does the gain-only arm reproduce the named component (CI lo > 0 and >= half of it) while the noise-only arm stays inside the +-290 equivalence margin, or the reverse?; cost: 6b scoring: CPU minutes; split arms ~2.5 GPU-h per 4 arms x 80 items (needs ~3 GPU-h budget raise on E-0187); currency forecasts: CPU minutes
- decide: if gain-only reproduces the component then the per-head cost is retention loss by write age, measured by old-key probes on calibration traces, and the first own equal-byte plan is built on it; if noise-only reproduces it then accumulated coherent read noise is the target and the logit-noise arm is redundant; if neither or both, the error acts through interaction and the next test is the logit-noise arm (Opus T2). If 6b itself names no component, extend 6b to more of the 490 eligible items before any split.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1222-2145

#### Recommendation

**Continue the current course: score step 6b as soon as r53/r54 land. Then split whichever channel it names by the *kind* of error, using the same boundary-swap harness, not by head group and not by a new codec.**

Step 6b is the right experiment. It turns "state error lengthens Zebra reasoning after the grid is right" into a fixed-text intervention with a free-generation outcome. Four arms on 80 items took about 23 minutes of wall time on four GPUs (`E-0187/jobs.jsonl`, s6main_0 wall 1,382 s). That makes it the fastest causal assay in the project whose outcome is free generation, so the next step should reuse it.

#### The next step after 6b

6b says *where in time* the damaging error sits: later writes, the stored GDN state, or KV history. It does not say *what property* of the error does the damage, and that property is what a width cost must price. Three results now show that summed squared read error on a short forced window is the wrong property:

- **Q9 paradox.** Q9 cuts forced KL 2.4x, yet reasons no shorter and caps more: 17.8 % against 14.5 % for HX (r32, r44).
- **Errors are not independent.** Successive write errors add up coherently: accumulated over independent is 1.71 under the 3-bit codec and 5.49 under RTN 8 bit (E-0186 r67). The causal arm V shrinks each write's error by 29 % yet enlarges the accumulated error by 46 % and harms KL.
- **The damage is late.** HX minus exact after the solved point is +46 tokens within 2,048, +319 within 4,096 and +871 within 8,192 (`step6b.md:29-30`).

The second result also undercuts the earlier finding that a recall cost reduces to weighted readout MSE. That reduction was derived "under independent additive error" (`ideas/i1/decision/tried.md:30`, irl1), and r67 shows the premise fails.

**Hypothesis to test.** The damaging part is the signal-correlated part of the error: stored content attenuated or lost, especially old or weak content such as "this was checked". The zero-mean noise part dominates short-window KL but does not cause the lengthening. This would explain why Q9 reaches the grid sooner (+345 against +588 tokens) and then spends more after it (+1,506 against +1,043; `step6a_text.md` items 3 and 5). It is not established.

**The test, if 6b names GDN.** At the boundary both states exist on identical tokens, so D = S_HX − S_EX is known exactly. Add partial-swap arms with exact updates after:

- **SW-g (gain only):** S_EX scaled by the per-head least-squares gain of S_HX on S_EX.
- **SW-n (noise only):** S_EX plus the residual of that fit.
- **Readout:** the same R, tokens from the boundary to `</think>`, with the same items and seeds.

The outcome is a named error property rather than a location. If gain reproduces ST − SW, the per-head cost is the retention loss by write age. That can be measured on calibration traces by probing the state with the keys of old writes.

**If 6b names WRITES.** Run the same split on post-boundary writes: exact writes plus gain-only error, against exact writes plus matched-energy random error.

**If 6b names KV.** A state-only cost at the solved point cannot work. The cost must then be measured on what the state error leaves in the residual stream earlier in the text, so return to the first roughly 2,000 tokens, as `step6b.md` already says.

#### Risk to manage now: 6b may not name any channel

The historical effect of +871 [655, 1,091] on 477 pairs implies a per-pair standard deviation near 2,400 tokens. With 80 items and 3 seeds, I estimate a CI half-width of 300 to 530 tokens. TOTAL should clear zero, but a component under about 400 tokens will not be named.

If the split comes back unresolved, extend the same design to more of the 490 eligible items (about 2.5 GPU-h per 80) before interpreting. Do not read shares off a non-significant split.

#### Zero-GPU side action before E-0189 scores

E-0189 adds six plans with free-generation caps on the same 634 items. With EE, HX, Q9 and A8 that makes ten arms. This is the first panel on which a cross-head currency can be checked against free-generation accuracy rather than forced KL.

Before the scores land, freeze the predicted arm ordering for every currency on hand:

- **Eq. 8:** already frozen in `E-0189/plan.md:16`.
- **p69.**
- **The r30 replay-table read-error sum.**

The cost is CPU minutes. It turns a control run into a prospective currency test. Without it, the comparison will be post hoc again.

#### Comparison with the alternatives

- **P2 / PW head-group arms (held).** They would be informative because A8 was STRONG, and Codex's read a3 recommended them. But they answer "which heads" at unequal bytes, and the user ruled them out on 12-22 (`goal_sources.md:153`). The kind-of-error split costs about the same and yields something a cost can be built from. Keep them held.
- **Logit-noise arm.** It tests content-free noise at the output. The state-level gain/noise split tests the same rival closer to the codec, and the Q9 result already weakens a pure noise account. Keep it second.
- **Outside the project.** Lotfi et al. (arXiv 2606.00206) report the same symptom under weight quantization: longer reasoning, with the right answer reached but not committed. I opened only the abstract page. It reports a strong correlation between KL and entropy, plus a sampler-side penalty on hesitation markers. The project's records speak against that account here: markers are only +0.2 per 1K tokens [-0.1, 0.4] (`step6a_text.md` item 6). A sampler fix is outside the charter. I found no published account for recurrent-state error, so the mechanism would be a distinct claim if 6b and the split hold.

#### Progress

**Last six hours (about 16:50 to 21:45): the most productive window of the three days.** The idle period from 06:10 ended at 16:53, and each result since has changed the picture.

| Run | Result |
|---|---|
| r32 | Q9 INCONCLUSIVE, leaning loss: −1.7 pp [−4.1, +0.6]. Every Q9 loss is a cap. |
| r35, r38 | Closing probability is not the main cause. HX closes more readily than exact; Q9 suppresses genuine closes somewhat. That explains at most about a third of Q9's lost items (10.3 of 33). |
| r44 | Exact state on the same 634 items: 92.4 % against HX 83.8 % and Q9 82.0 %. Caps 7.4 / 14.5 / 17.8 %. This is the project's first measured ceiling: 8.7 pp, almost all caps. |
| r49 | All heads at 8 bit: 90.7 %, caps 8.8 %. State error is the cause, not the kernel or sampler. |
| Step 6a | On Zebra, about two thirds of the excess length comes after the grid is already right. It is repetition of correct cells, not false statements. MATH shows no mean length gap. |
| E-0186 r57–r67 | The read-subspace mechanism holds on 9B models and under the deployed-style codec. Write errors accumulate coherently. |
| E-0188 r13, r14 | Bounded QERA fails. A funded sidecar loses to HX because the donor damage exceeds the correction. |
| E-0189 | 3-bit GGA+PW control launched at the user's request. |

**What the last chosen direction established.**

- **Established:** forced-window KL does not predict free-generation failure. The gap to exact is termination through longer reasoning.
- **Left open:**
  - Why Q9 is worse after the grid.
  - Whether the cap excess on MATH has the same mechanism. The mean length there is equal, n = 88, and there is no gold-step analysis.
  - The local/inherited decomposition on the 16 recorded histories, last review's D2 and the stated secondary. I found no record that it ran.
- **Never tested:** any equal-byte allocation or codec against the new ceiling.

**Over three days.** The project moved from "no own price survives" (E-0182, E-0183, E-0185 r40) to knowing why. Every price was calibrated on a quantity (short forced-window error on correct text) that the Q9 result shows is decoupled from the failure. That is real progress toward G-80, although no own cost model exists yet.

#### Root cause of what holds the work back

The weak link is neither ideas nor speed in this window. It is the missing validated intermediate measure between state error and free-generation outcome. Until one exists, each candidate cost can only be judged by a full 634-item run, and each proxy can mislead as forced KL did.

Step 6b's readout is the first candidate for such a measure. That is why I recommend building the next two steps on it rather than branching.

A second, operational cause is the ten-hour gap from 06:10 to 16:53 with finished outputs unread. It did not recur in this window.

#### Uncertainties

- I could not read any result file on `/data-store1` or gs14. All numbers are from logs and plan files.
- r53 and r54 had no end record when I read `jobs.jsonl`, so 6b is unscored.
- The power estimate for 6b is mine. It assumes the 477-pair historical spread carries over.
- The gain/noise split is not an exact decomposition, since the two parts may interact. Report the sum against ST − SW.
- The Zebra mechanism may not hold for MATH, which carries the larger per-task gap to exact (70.5 against 83.0).
- By my tally E-0187 is near its 40 GPU-h budget. The follow-up arms need a raise of about 3 GPU-h.

Sources:
- [Lotfi et al., Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/abs/2606.00206)


## The researcher's choice
{"review": "process/review/1222-2145", "time": "2026-12-22 21:51", "chosen": "both", "why": "6b named later writes. D1 (delayed stop on HX continuations still open after 4,096 tokens) needs no new code and says whether the failure is still reversible late, so whether damage is sustained by arriving error or has moved into the text; D2 then names the property of the arriving error (loss of stored content = gain, or random part), which is what a write rule or cost must remove. P2/PW stay held.", "test": "D1: HX - ST restricted time to close on the 128 still-open prefixes, 2 fresh seeds, rescue = 300 tokens with CI above 0. D2 (WRITES branch): exact writes plus gain-only error vs exact writes plus the residual, same 80 items: which reproduces at least half of +1,422"}
