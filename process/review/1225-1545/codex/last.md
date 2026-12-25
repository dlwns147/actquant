# Research review 1225-0945 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-25 09:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1225-0945 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Build natural correct-answer delivery curves from saved records, then test the F1 and HC middle-layer residual removals with a common answer procedure on 264 large puzzles at 8,192 tokens and the full cap. Finish step 76 alongside this, keeping new head prices conditional on useful accuracy gains.
- why: The middle-layer residual explains the reversal of F1's completion advantage. Whether removing it buys correct answers within a smaller generation and KV budget is still unknown. That distinction determines whether state allocation, rounding or decoding deserves the next investment.
- evidence: E-0194/log.md r861 mean law F1 70.1 vs HX 59.0, real 47.3 vs 55.3; r872 matched clean F1 72.7; r876 middle-band differential +14.5 [9.0,20.1]; r896 76-head differential +9.5 [3.7,15.0]; r908 common-reader gap +3.0 [-1.5,7.6]; r917 fixed-text +0.7 vs free +14.7; r924 random signs retain 69% of harm; step 74b 09:33 likelihood ordering fails; size67.py large-puzzle closing gap 9.1 and 15.9 at 8,192, final accuracy gap 4.7; stop_table.md large puzzles 57.6 to 76.5.
- test: First derive correct delivery by budget from stored natural generations. Then measure the paired difference (K1 minus F1) minus (J1 minus HC) in correct delivery using the same answer procedure, with common forced tables as a separate diagnostic. Compare the surviving deficit against a common published multi-token hesitation penalty.; cost: Zero GPU-hours for existing records, estimated 4–8 GPU-hours for targeted causal generation and 1–2 for the decoding rival. Additional seed only if informative.
- decide: If the repair recovers at least half the correct-delivery gap with a positive paired interval, develop a residual-sensitive rule and require unseen exchange forecasts. If benefits disappear only at the full cap, value the saved tokens at matched accuracy. If only closing improves, or a common decoding remedy removes the gap, retire the stopping-based head price and prioritize answer reliability and measured one-store peak. Keep inconclusive small effects open and E-0193 on hold pending the user's state-first decision.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review — December 25, 09:45 KST

#### Recommendation

**Measure whether removing the middle-layer rounding error lets the model produce more correct answers within a fixed token budget.** Finish the running “Wait” experiment, then make this the next causal test before developing another per-head allocation rule.

The last six hours established something substantial. The independently constructed allocation, F1, has a better underlying tendency to finish reasoning than the heuristic HX1017. Its rounding error reverses that advantage. Removing the residual error in layers 8–15 recovers 14.7 percentage points of early completion in F1 and only 0.2 in compensated HX1017.

That explains a large difference in speed. The remaining question is whether avoiding this error buys **useful reasoning per byte**. This matters directly to the user's eventual goal of shrinking state and KV cache as generation proceeds under a fixed memory limit.

The cheapest next observation needs no GPU. From the existing natural generations, reconstruct **correct answers delivered by each token budget**, separately from answers obtainable under forced termination. The decisive intervention then needs only the difficult puzzles and the existing error-removal machinery.

I would keep E-0193 on hold, as the user requested, and report the state mechanism and its limits to the user now.

#### What changed in six hours

#### 1. The explanation for the remaining speed difference became much stronger

At the previous review, the leading hypothesis was that F1 retained the wrong amount of old content. Step 66 reversed that prediction.

The following comparisons use 546 development puzzles and measure whether thinking ended by 4,096 tokens.

| State condition | F1 | HX1017 |
|---|---:|---:|
| Compensated real codec | 47.3% | 55.3% |
| Mean write law alone, original step 66 | 70.1% | 59.0% |
| Remove residual error in layers 8–15 | 61.9% | 55.5% |
| Remove residual error in layers 16–23 | 58.1% | 60.6% |
| Remove residual error in all layers, matched F1 start | 72.7% | — |

The matched-start control was important. Step 66 also changed the state used to read the prompt. Step 68 corrected this and found an even larger effect, +25.5 points [21.6, 29.3] for F1.

The middle-layer intervention is particularly informative because it reverses the ordering of the plans. Its differential effect is +14.5 [9.0, 20.1], considerably larger than the original 8.1-point gap.

`experiments/E-0194/log.md`, r861 at 03:48, r872 at 05:05, r876 at 05:38. Engine identity checks at 03:59.

Step 71 narrowed this further. Among the 256 heads in layers 8–15, 76 receive fewer bits in F1 than in HX1017. Removing their residual error produced:

- F1, +9.9 points [6.0, 13.7].
- HX1017, +0.4 [−3.5, 4.6].
- Differential effect, +9.5 [3.7, 15.0].

The remaining 180 heads also helped F1 by 5.5 points. There is a concentration of harm in the 76, although they do not account for all of it.

`E-0194/log.md`, r896 at 07:14 and `who71.py` at 07:15.

**This is the best evidence so far for why the accuracy-selected middle-layer protection works.** The earlier construction correctly valued useful forgetting but substantially underestimated the cost of implementing it with the actual codec.

The distinction matters for the solution. A rule that simply discourages forgetting in those layers could sacrifice the very benefit that F1 exhibits when the residual error is removed.

#### 2. Much of the harm survives randomizing the rounding error

Step 70 improved the experiment considerably by obtaining residuals from a parallel codec state. This preserves their size on identical inputs while changing the sign per head and write.

| F1, layers 8–15 | Closed by 4,096 |
|---|---:|
| Real residual | 47.3% |
| Random-sign residual | 51.8% |
| Residual removed | 61.9% |

Randomization recovered 4.6 points [0.4, 8.8]. Approximately 69% [40%, 100%] of the harm remained.

The recorded-input replay points in the same direction. Accumulated state error with real signs was 1.03 times the randomized result for two-bit heads. The ratio increased to 1.19 through the reads and 1.30 for memories exceeding 40 writes.

`E-0194/log.md`, `replay70t.py` at 08:37, r921–r924 at 09:07, correction at 09:17.

The evidence supports a substantial effect that survives destroying sign coherence across writes. It leaves room for systematic error, particularly through long-lived reads. The intervention also preserves the spatial structure of each individual residual. A better rounding method could still improve the outcome at unchanged widths.

#### 3. Two attractive allocation principles failed before they consumed much more time

Step 73 asked whether the same interventions improve the probability of ending reasoning on an identical text.

| Intervention | Fixed-text change | Free-generation change |
|---|---:|---:|
| F1, 76 heads | +3.2 | +9.9 |
| F1, other 180 | −2.2 | +5.5 |
| F1, whole band | +0.7 | +14.7 |
| HX1017, whole band | −3.0 | +0.2 |
| HX1017 versus F1 | −3.8 | +8.0 |

All numbers are percentage points. The fixed-text measurement used the actual sampler after top-k and top-p filtering.

`E-0194/log.md`, r917 at 08:44. `E-0194/plan.md`, step 73 and its 08:15 correction.

The whole-band effect is much larger through the evolving text than through the immediate probability of closing. The opposite signs for the two subsets also warn against treating the entire band as homogeneous.

Step 74b then tested ordinary next-token loss on 137 texts written by the high-precision state. Removing the band improved loss by 16.1 nats per thousand tokens in F1 and 13.5 in HX1017. It improved the other 180 heads' contribution more than the 76-head contribution. That ranking disagrees with free generation.

The researcher correctly set aside step 75's proposed likelihood-based allocation before building the full machinery.

`E-0194/log.md`, 09:08–09:33. `E-0194/plan.md`, steps 74b and 75.

These are useful negative results. A costly search over variants of the same local fidelity objective would have been a poor use of the next six hours.

#### 4. The new “Wait” result is promising, with a narrower interpretation

At positions where the recorded text actually says “Wait,” removing F1's middle-layer residual lowers the word's log-probability by 0.236 nats [0.204, 0.271]. The two head subsets contribute approximately 0.119 and 0.107. Removing the same band in HX1017 changes it by only +0.005 [−0.028, 0.037].

Across free generations, F1 produces 2.07 occurrences per thousand tokens, compared with HX1017's 1.67 and repaired F1's 1.52. The high-precision state itself produces 2.10.

`E-0194/log.md`, 08:50 and 09:33. `E-0194/code/tok74.py`.

The high-precision result is especially interesting. The behavior being optimized is partly a property of the underlying model. Quantization can suppress or restore it depending on where the errors occur.

There is direct outside precedent. [Lotfi et al., *Quantized Reasoning Models Think They Need to Think Longer, but They Do Not*](https://arxiv.org/abs/2606.00206) report increased sampling of hesitation markers following weight quantization and 12–23% shorter reasoning with a targeted logit penalty. [NoWait](https://aclanthology.org/2025.findings-emnlp.394/) independently reports substantial savings from suppressing explicit reflection tokens.

The opportunity here is to explain **why comparable recurrent-state likelihood damage gives different reasoning behavior under different allocations**, and whether that distinction can guide allocation better than a decoding remedy.

Step 76 is a worthwhile test of the effect of a modest word-level intervention. Its three full arms started at 09:43, r938–r949. I found no scored result at the review cutoff.

One interpretation needs care. `tok74.py` estimates the change in log-probability at positions selected because “Wait” was written. `mix76.py` changes two logits by a constant at every thinking position. Under the actual truncated sampler those operations need not reverse one another. A small step 76 effect would reject that particular dose as a sufficient remedy. It would leave open whether the underlying tendency to reconsider is causal.

#### What the previous review's chosen test established

The researcher accepted both previous directions at 03:49. The choice was to investigate the real codec's residual, test whether correcting it recovers at least half of the 4.7-point large-puzzle deficit, and build the records-only memory table.

#### The speed question was answered

The matched intervention took early completion from 47.3% to 72.7%. The middle band alone recovered 14.7 points. The 76-head comparison established substantial differential sensitivity between the plans.

This part succeeded.

#### The accuracy question remains open

The free transition analysis at 03:49 found that on 132 previously unused large puzzles, HC had 76 correct tables available at 4,096 tokens and SW had 66. Of these, 74 and 60 respectively were correct at the end. SW acquired six more correct answers later than HC did.

That suggested slower acquisition, but each arm used its own answer procedure.

Step 72 improved the comparison by using one exact-state reader for all five sources of reasoning text, on 264 five- and six-house puzzles.

| Thinking text | Correct table at 4,096 |
|---|---:|
| F1 | 50.4% |
| HC | 53.4% |
| F1, 76 heads repaired | 54.5% |
| F1, other 180 repaired | 53.0% |
| HC, 76 heads repaired | 56.1% |

The HC advantage was +3.0 [−1.5, 7.6], comprising −0.8 on development and +6.8 on previously unused items. The prespecified gate failed.

`E-0194/log.md`, `trans68.py` at 03:49 and r908 at 08:12. `E-0194/code/score72.py`.

The important distinction is that the previous commitment concerned **final accuracy on difficult puzzles**. Step 72 measured answer availability under an intervention at 4,096 tokens. It was a sensible intermediate test, but its inconclusive result leaves the original question unanswered.

Even the point estimates deserve caution. The apparent F1 gain from repairing the 76 heads is 4.2 points. HC gains 2.7 from the same intervention. The differential is therefore about 1.5 points, with considerable uncertainty. This is much smaller than the corresponding speed effect.

Step 74a moves earlier in the trajectory and uses 414 smaller puzzles. It can clarify the mechanism behind faster writing. It cannot settle the final accuracy question on the large puzzles.

#### The memory table changed which experiments are worth doing

`experiments/E-0194/stop_table.md`, completed at 04:00, is the other major result of the chosen direction.

| Items and plan | Earlier deadline | Later condition |
|---|---:|---:|
| Development MATH, HX1017 KV3 | 92.0% at 4,096 | 86.4% natural |
| Small puzzles, HC KV3 | 98.3% at 4,096 | 99.3% natural |
| Harder MATH, HC KV3 | 53.5% at 8,192 | 67.0% at 14,336 |
| Large puzzles, HC KV3 | 57.6% at 4,096 | 76.5% natural |

This identifies where continuing to reason has substantial value. The large puzzles gain 18.9 points. The harder MATH questions gain 13.5 points between the two deadlines.

The existing table is an exploratory comparison. The computed memory figures omit some prompt and answer tokens and use different token-count conventions across source experiments. They cannot establish equal measured peak memory. The file states these limitations explicitly.

The table also suggests a better objective for the remaining state investigation. A faster allocation is valuable when it moves correct answers into a smaller memory budget, even if the accuracy difference eventually disappears at 16,384 tokens.

#### Why the preceding three days matter

The last three days contain a recurring pattern, along with evidence that the project can escape it.

**December 22 — local reconstruction quality failed to predict useful generation.** Q9's paired losses against HX1017 all involved hitting the generation limit. There were 37 Q9-only cap hits against 16 in the other direction. This justified moving from local error measurements toward interventions during generation.

`experiments/E-0187/log.md`, r32 at 16:55.

**December 23 — successful completion proved insufficient as a selector.** HG7 reached nearly the same cap rate as HX1017, 8.7% versus 8.5%, yet scored 85.5% against 89.6%. Finished wrong answers were 5.8% against 1.9%.

The more productive experiment held widths fixed and corrected weak state updates. It recovered 2.36 of a 2.59-nat deficit immediately before closing in W5S. Restoring old content alone did not recover it.

`experiments/E-0190/log.md`, r65 at 10:50. `E-0191/log.md`, r159 at 23:38.

**December 24 — separating reasoning from answering produced a working solution.** With write compensation, the C9/D9 twins differed by 19.3 points on MATH and zero on puzzles. On 112 F1 puzzle histories, exact writes during the answer recovered all the tested outputs. Restoring the earlier state gave no additional improvement on that sample.

That led to the independently constructed F1-to-A2 switch. It achieved 92.35% on development, compared with 90.3% for deployed HX1017 and 93.6% for compensated HX1017. On 746 previously unused items it scored 74.9% against 74.4% for deployed HX1017, meeting the frozen noninferiority rule.

`E-0194/log.md`, r359, r536, r538, r800 and r853.

The equal-compensation comparison remains unresolved on the independent items, SW minus HC −1.74 [−3.89, 0.40]. The carried switch also used two stores. A one-store implementation and measured peak remain outstanding.

**December 25 — the remaining discrepancy has now been localized to a real codec effect for speed.** The project can explain why the theoretically favorable forgetting pattern in F1 fails to translate into equally favorable generated behavior.

The broader dynamic goal also has a promising mechanism waiting. Removing the attention-score gain introduced during KV narrowing recovered 11.6 of 14.9 lost points on 121 forked texts (`E-0193/log.md`, r27, December 24 at 04:20). The user's explicit ordering at 04:05 keeps that investigation on hold.

#### Where progress is being lost

The main constraint is **the choice of outcome used to develop the allocation rule**.

There is little evidence of a shortage of ideas or slow experimental execution in this window. The researcher completed the matched controls, residual decomposition, fixed-text replay, common-reader evaluation and multiple tests of candidate objectives. The practice of dropping a proposed price when its prerequisite fails is particularly effective.

The difficulty is that each intermediate outcome has become the next optimization target before its relationship to the user's outcome is established.

| Proposed target | Evidence against using it alone |
|---|---|
| Local fidelity | Q9's additional cap hits, December 22 |
| Completion | HG7's additional finished-wrong answers, December 23 |
| Amount of forgetting | Step 66 reversed the free-generation ordering |
| Fixed-text closing probability | Step 73 missed almost all the whole-band effect |
| Ordinary reasoning-token likelihood | Step 74b gave the wrong ordering |
| Hesitation-token probability | Step 76 pending, accuracy link untested |

There is a common reason these measures struggle. An intervention can simultaneously accelerate useful progress, discourage unnecessary checking, cause premature commitment and corrupt answer production. The composition of those effects depends on the task and the available generation budget.

The project already demonstrated this with the published remedy of making the 77 slowest heads forget faster. It improved MATH by 6.8 points and hurt ZebraLogic by 12.5 (`RESEARCH.md`, December 24 at 11:58, step 26).

A better research strategy is to choose the useful behavioral outcome first, then ask which state measurement predicts it. That would also generate stronger ideas because it distinguishes which errors merit extra bits from errors that an inexpensive decoding intervention can absorb.

#### The next six hours

#### 1. Construct the correct-answer delivery curves from existing records

Extend `E-0194/code/size67.py` using the saved final grades and generation records.

For HC and SW, report at 4,096, 8,192, 12,288 and 16,384 tokens:

- Thinking ended.
- A complete correct answer was delivered.
- A complete incorrect answer was delivered.
- Thinking ended but the answer was still incomplete.
- Correct answer obtainable with the common forced reader, where measured.

Use all items in each size group as the denominator. Separate development and previously unused items, with paired intervals clustered by puzzle across seeds.

The first four quantities need no new generation. The natural delivery curve counts an answer when it actually finishes, including its answer tokens. The forced-reader curve answers a different question and should remain separate.

The key comparison is whether HC's known 8,192-token stopping advantage on large puzzles, 9.1 points on development and 15.9 on the previously unused set, survives when restricted to correct delivered answers.

`E-0194/log.md`, `size67.py` at 03:07.

If most of the gap disappears, the current speed mechanism has limited value for allocation at that budget. If the gap remains, the project has found a substantially larger and more informative target than the final 4.7-point difference.

#### 2. Test the middle-band intervention against that outcome

Use the 264 large puzzles as a diagnostic sample, with the previously examined sets reported separately. Start with the whole band because its differential effect is stronger and better established than that of either subset.

Keep widths fixed throughout the thinking intervention.

| Arm | Thinking condition |
|---|---|
| F1 | Real compensated codec |
| K1 | F1 with the residual removed in layers 8–15 |
| HC | Real compensated heuristic |
| J1 | HC with the residual removed in layers 8–15 |

Use the same answer procedure for all four. A2 is the natural practical choice, with a common exact reader on a smaller control sample to distinguish the information in the text from answer-state corruption. Preserve the existing switch procedure where technically possible.

Measure correct delivery by 8,192 and continue unfinished trajectories to the full cap. At 8,192 also elicit the common table from unfinished histories, recording cell accuracy, malformed answers and excess checking. Record entropy, hesitation-token frequency and closing probability alongside these outcomes.

The primary causal contrast is:

\[
\Delta(T)=
[A_{\mathrm{K1}}(T)-A_{\mathrm{F1}}(T)]
-
[A_{\mathrm{J1}}(T)-A_{\mathrm{HC}}(T)],
\]

where \(A(T)\) is the fraction delivering a correct answer by budget \(T\).

This subtracts any general benefit of cleaner state writes that HC receives as well. It directly tests whether the error explains the difference between the allocations.

The residual-free arms are diagnostic oracles. Their computational storage cannot be counted as a deployable 7 MB solution.

I would plan approximately 4–8 GPU-hours for the targeted comparison, subject to replay throughput and how much existing generation can be reused. This is an estimate. Use a second seed if the observed effect is close to the decision boundary. With only 264 items, an unresolved two-point difference should remain unresolved.

#### 3. Let the result determine the solution

- **If the intervention recovers a substantial fraction of the correct-delivery gap at 8,192 and improves final accuracy**, proceed to a residual-sensitive allocation rule. Require it to forecast the differential effect on unseen equal-byte exchanges before constructing a new complete plan.
- **If it improves correct delivery at 8,192 but the final advantage disappears**, the result is still useful. The mechanism saves generation budget. Estimate how many cached tokens it saves at matched accuracy and carry that result into the eventual dynamic optimization.
- **If it accelerates closing without improving correct delivery**, end the attempt to price these heads through stopping or hesitation. Preserve the speed explanation and concentrate the remaining state work on answer reliability, equal-compensation comparisons and one-store peak verification.
- **If the original correct-delivery gap is too small to resolve**, avoid spending another cycle localizing it. Report what has been explained and what remains uncertain.

This experiment also addresses the concern raised at 07:17 that F1's own answer allocation would hide improvements in reasoning. A shared answer procedure removes that obstacle.

#### Comparison with continuing and the strongest alternative

#### Continuing the “Wait” investigation

Finish step 76. It is already running, and the bidirectional intervention plus the HC control is a good immediate test.

A useful addition to the analysis is to measure the actual change in sampled “Wait” frequency and the distribution of substitute transitions. Include other hesitation words and the tokens following them. This will distinguish a weak intervention from a word substitution that preserves the same behavior.

I would stop short of building a per-head hesitation score from a positive result. The previous three days give several examples of predicting the intermediate outcome correctly while losing accuracy.

#### Strongest unmeasured alternative — use a common decoding remedy

The strongest immediate rival is **a published multi-token hesitation penalty applied equally to F1, HC and a static retention-oriented allocation**.

This is stronger than step 76's single-word perturbation as a practical alternative. The published quantization work targets a family of markers. Also, the project's own presence-penalty test improved multiple plans by roughly five to six points while leaving a measurable allocation difference (`RESEARCH.md`, December 24 at 11:24).

The cheapest observation that could change my recommendation is a paired run on the 132 development large puzzles with F1 and HC under the same frozen multi-token penalty, common answer procedure, and an 8,192-token budget. Use the published recipe where compatible and document any tokenizer or sampler deviations. Compare against the existing untreated delivery curves. I estimate 1–2 GPU-hours.

If the inexpensive decoding remedy removes the correct-delivery gap without increasing finished-wrong answers, spending more time predicting hesitation from individual heads has little immediate value. The allocation should then be evaluated under that stronger decoding condition.

If the difference survives, the state-specific mechanism becomes more consequential.

#### Resuming dynamic state and KV optimization

There is now a credible reason to prioritize the larger puzzles and harder mathematics when this work resumes. The stop table shows where extra tokens buy accuracy. It also supplies the strongest simple competitor to progressive narrowing, namely keeping wider representations and stopping earlier.

I would defer new joint runs. `process/goal_sources.md`, December 24 at 04:04–04:05 and 10:47, explicitly places the explanation and corresponding solution for HX1017 first. The present evidence warrants a substantive progress report to the user, with the accuracy and memory qualifications intact.

#### Assessment against the user's goal

The project can now explain several important features of HX1017's advantage.

1. Useful forgetting during reasoning can improve completion substantially.
2. Weak writes prevent some allocations from realizing that benefit.
3. Structured answers need reliable writes and retention during answer production.
4. Residual errors in the middle layers can reverse the completion benefit of an otherwise favorable allocation.

The first three findings have already produced a construction that meets the frozen criterion against deployed HX1017 on independent items. The fourth is newly established for speed.

**The remaining scientific opportunity is to predict which residual errors cost correct answers within the available generation budget.** That is the missing connection between the current state investigation and the eventual joint memory problem. It is also the most useful way to decide whether the next solution should change state widths, improve rounding or change decoding.

All project evidence above comes from read-only inspection of the logs, plans and analysis code. I did not execute project code or independently rescore the raw generations. Step 74a and step 76 had no scored verdict in the records available at the cutoff. I found no demonstrated blocker in the running experiments.

## D2 (direction)
- next: Read step 76 by its frozen rule and build no price from it; make the endpoint 'right answer in hand by T under one common reader' in computed bytes, and run HC, SW, F1u, FP16 state and DB7u (same compensation) on it at T = 2,048 / 4,096 / 8,192 / 14,336 on the 264 large puzzles and 200 never-used maths; tell the user the 12-24 04:04 criterion was met at r853 with the HC limit and ask about the E-0193 hold
- why: The closing-speed gap is located (layers 8-15, 76 heads) but a common reader shows no resolved accuracy gap, fixed-text prices fail because the effect goes through what is written, and speed matters only as KV bytes: one token is 6,656 bytes and the whole state about 1,050 tokens
- evidence: E-0194 log.md: r872 K1 +14.7 [10.8, 18.5]; r896 76 heads +9.9, same in HC +0.4; r908 step 72 F1u 50.4 vs HC 53.4, +3.0 [-1.5, 7.6], gate not met; r917 fixed text +0.7 [-1.0, 2.6] vs free +14.7; r924 kept share 0.69 [0.4, 1.0]; 09:33 step 75 price set aside; txt74e FP16 43.6 vs F1u 47.3 closed, HC states solution 187 tokens earlier; stop_table.md bytes; decisions.jsonl 03:49 stop rule; step 1d HX1017 - DB7 in hand sooner +5.8 [2.7, 9.2]; arXiv 2506.08343, 2606.00206
- test: Paired by item, share right when closed by T or else read by one common reader at T, per arm and T, on hard items, against computed bytes; A2 as reader once as a check; cost: about 4 to 6 GPU-h of reader passes on stored generations (estimate); no GPU for the user report
- decide: if all compensated plans level at every T (lower bounds above -2) then thinking-phase placement at 7 MB is not a lever: report the cause with the HC limit and move to KV and tokens; if they differ early and converge late then price progress per token by free-generation exchanges and carry it into the dynamic goal as bytes; if they differ at 14,336 then a solving difference remains and the head line has a target

### D2: the reviewer's whole analysis (read it all before choosing)

Status: I've read the records and checked two papers; the review follows.

#### Research review 1225-0945

#### Recommendation

**Read step 76 by its frozen rule, then stop pricing heads and change the endpoint to "right answer in hand by T tokens under one common reader", expressed in bytes.** Run the comparison owed since 12-24 23:48 on that endpoint: a published-cost plan with the same compensation, against HC and the switch, on the hard items. Tell the user now that their 12-24 04:04 criterion was met on never-used items at 01:49; only they can lift the hold on E-0193.

Three reasons:

1. **The six-hour chain explains a difference that a common reader removes.**
   - Steps 68 to 71 localised F1's later stop well: freeing layers 8-15 of the codec's error gives +14.7 [10.8, 18.5] closed by 4,096, and the 76 cut heads give +9.9 (r872, r876, r896).
   - Step 72 then opened the table at 4,096 with one exact reader on 264 large puzzles: F1u 50.4 against HC 53.4, +3.0 [-1.5, 7.6]. The gate was not met and "solves later" was withdrawn (r908, 08:12).
   - The 03:49 choice set its own stop rule: end the line if a repair cannot give back half of the 4.7 points on large puzzles. Step 72 could not show that, yet steps 73 to 76 followed and the budget went 330 → 350 → 365.

2. **Every per-head price has failed for the same reason, and step 73 measured that reason.**
   - On fixed text, freeing the band moves the closing chance +0.7 [-1.0, 2.6]; in free generation it moves closing +14.7 (r917). The effect travels through what is written.
   - The fixed-text or one-step quantities C5, the summed E (step 40), the third number (step 44), the fixed-text stop chance (k16) and the likelihood price (step 75, dropped at 09:33 before it was built) all failed or were set aside.
   - The 'Wait' log-chance (tok74) is the next fixed-text quantity. It was picked post hoc as the token that falls most, so I would not build a price on it either.

3. **Closing speed is worth something only as memory, and nobody has put it in that unit.**
   - A cached token costs 6,656 bytes at KV 3 bit; the whole state is 7.0 MB, about 1,050 tokens (`stop_table.md`). The arithmetic below is mine, from logged values.
   - F1u states a full solution 187 tokens after HC (txt74e, 08:50): about 1.2 MB, 18 % of the state.
   - Forgetting only while thinking gave 3,240 against 6,221 tokens in the exact state (RESEARCH.md, step 35): about 20 MB, nearly three times the state.
   - So the main effect of a state plan on memory is the length of the text it writes. That is the link between the state findings and the dynamic goal, and it is measurable without lifting the hold.

#### The test

**Endpoint.** For each arm and each T in {2,048, 4,096, 8,192, 14,336}: the share of items right when the text has closed by T, or else when one common reader is opened at T. Report it against computed bytes (state + ring + T × KV bytes). This is step 65 / 72 / 74 a's machinery; 74 a already does it at 1,024 and 2,048 on small puzzles.

**Arms.** HC, the switch SW, F1u, the FP16 state, and DB7u (the published Eq. 8 cost with our DP and the same compensation, step 39 a). Most generations are stored; mainly reader passes are needed. Add K1 only if step 76 says MEDIATOR.

**Items.** The hard ones, where tokens pay: 264 puzzles of 5 to 6 houses and the 200 never-used maths. Small puzzles are 98 % in hand at 4,096 in every arm and can only show speed.

**Cost.** About 4 to 6 GPU-h, my estimate from r901 to r909 (about 0.4 GPU-h per reader part). The log's last count leaves roughly 25 after step 76.

**What each outcome changes.**
- **All compensated plans level at every T (lower bounds above -2):** thinking-phase placement at 7 MB is not a lever once compensation, a deadline and answer protection are applied. Report the cause as three factors, two of them published remedies, with the HC limit. Move effort to where effects are large: KV 3 → 2 bit lost 14.9 points and removing the gain returned 11.6 (E-0193 r27).
- **Plans differ at early T and converge late** (as HX1017 - DB7 did uncured on maths, +5.8 [2.7, 9.2] in hand sooner, step 1d): placement buys progress per token. That is the quantity to price, by free-generation exchanges, and it enters the dynamic goal as bytes.
- **Plans still differ at 14,336:** a solving difference survives the deadline, and the head work has a target that deserves it.

**Step 76.** It is valid and cheap; let it finish.
- MEDIATOR with HD also positive: the slowdown is a dose of doubt that a published sampler penalty moves in any plan ([NoWait](https://arxiv.org/abs/2506.08343); [Lotfi et al.](https://arxiv.org/abs/2606.00206) report quantised models oversampling "wait" and a logit penalty cutting length 12 to 23 %). That penalty then becomes a common condition, like the deadline. I read only the abstracts.
- MARKER: 'Wait' is a symptom; do not pursue it.
- Neither result justifies a new price.

#### Against the alternatives

**Continuing (a doubt price per head).** The prize is 8 points of closing by 4,096 at a size where accuracy cannot be resolved (half-width 4.5 against a gap of 3). Five price attempts have failed, and the mechanism found says fixed-text prices should fail.

**Strongest alternative nobody has measured: stop earlier and keep KV wide, against narrowing, at equal peak** (last review's D2 stage 2). It is still the strongest rival of the goal as worded. `stop_table.md` shows the missing cells: hard items with KV 2 bit at a stop, and KV 4 bit or wider with an early stop. It needs the hold lifted, so the cheapest observation is the user's answer. The test above fills the state half of that table meanwhile.

#### Progress

**Six hours (03:45 to 09:43).** About 90 runs, steps 66 to 76.
- Step 66 failed with the sign reversed: by mean laws alone F1 stops earlier than HX1017's widths (70.1 against 59.0, r861).
- Steps 68 to 71 put the harm in the codec's error beyond the mean law, in layers 8-15, mostly the 76 heads F1 cuts; the same repair in HC gives +0.2.
- Step 70: random signs keep 0.69 [0.4, 1.0] of the harm, so size matters more than sign over time (r924, one seed).
- Step 73: the stop chance on fixed text is not what moves.
- Post hoc: the FP16 state is as slow as F1 (43.6 against 47.3 closed by 4,096). Forgetting shortens the text and F1's noise takes that back.
- Three findings were withdrawn within hours ("solves later", the nll74 price, "only bits help"). Partners p25 to p30 each caught an overstatement before it cost a run.
- `stop_table.md` was built (04:00).

**Three days.** 12-22: local fidelity does not predict completion. 12-23: the write law matters more than widths. 12-24: forgetting helps stopping and harms answering; a plan built from that equals HX1017 as deployed on never-used items (r853). 12-25: the remaining gap to HC is speed, located but not linked to accuracy.

**What the last direction left open.**
- D1's line: speed is explained to a band and a head set; its accuracy link is untested and at this sample size untestable.
- D2's table: built from records; its missing cells are unfilled.
- Owed since 12-24: rivals under a common deadline, a one-store switch with measured peak, a second seed on never-used items.
- The user has sent nothing since 12-24 10:47 (`goal_sources.md`), and the E-0194 notebook records no report to them after r853 (01:49).

**Root cause of the stall.** Not ideas and not speed of execution. The endpoint drifted to the largest measurable difference (closing by 4,096) after the accuracy difference became too small to resolve. The stop rule written for that case was not applied. The price attempts repeat a form the project's own data rule out.

#### Uncertainties

- Numbers are as logged in `experiments/E-0194/log.md`, `plan.md`, `stop_table.md` and `RESEARCH.md`; I opened no raw step files and ran nothing.
- Step 74 a (r929 to r936) and step 76 (r938 to r949) were unread at the cutoff; either could change the middle branch.
- Bytes are computed, not measured, and the reader's own answer tokens are not counted.
- Step 72's reader is exact, so "in hand" is an upper bound on what a 7 MB answer map delivers. The decision should use A2 as the reader once, as a check.
- DB7u is our DP on the published cost, not the released GGA+PW recipe; say so if it is reported as the rival.


## The researcher's choice
{"review": "process/review/1225-0945", "time": "2026-12-25 09:49", "chosen": "both", "why": "Both say the same thing from two sides: closing by 4,096 has replaced the outcome that matters. Endpoint becomes 'right answer delivered / in hand by T tokens', and as bytes. D1's delivery curves from records first (no GPU), then D2's common-reader table over T for HC, SW, F1u, FP16 state, DB7u on hard items; K1 / J1 there only if the curves leave a gap at 8,192. Step 76 is read by its frozen rule and no head price is built from it. The published hesitation penalty becomes a rival condition for all plans.", "test": "Delivery curves (correct by 4,096 / 8,192 / 12,288 / 16,384) per plan from stored grades, large puzzles and maths; then one common reader at 2,048 / 4,096 / 8,192 / 14,336: plans level at every T (lower bounds above -2) ends thinking-phase placement at 7 MB as a lever; a gap at 8,192 sends K1 - F1u minus J1 - HC to be tested on it"}
