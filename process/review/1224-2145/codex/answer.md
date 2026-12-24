# Research review · December 24, 21:45

## Recommendation

**Finish the real switch experiment, and run compensated A2 throughout generation as its decisive control.** Establish whether the two phases actually require different state allocations before investing further in switching.

A2 is the new allocation that protects long-lived information while limiting ordinary quantization damage. It already answers as well as the strongest heuristic allocation when given the same thinking histories. Nobody has measured how well it thinks.

That missing comparison now determines the research direction.

| Allocation during thinking | Allocation during answering | Accuracy on 634 items |
|---|---|---:|
| F1 compensated | F1 compensated | 76.3% |
| F1 compensated | A2 compensated, replay | 91.5% |
| F1 compensated | A2 compensated, carried state | Running |
| **A2 compensated** | **A2 compensated** | **Unmeasured** |
| HX1017 compensated | HX1017 compensated | 93.6% |

`E-0194/step59_S3.txt`, `r720–727`, `r758–765`. HX1017 compensated is called HC below. Its result averages two seeds.

The strongest possible outcome for the next six hours is a single allocation derived from the measured causes that matches HC without using HX1017's selected widths. If A2 cannot do that, its failures will identify exactly what the thinking allocation needs to supply.

This comparison is especially valuable because the current switching implementation allocates a second state store. Its accuracy experiment is useful, but it cannot establish deployment at the claimed memory budget.

## What changed in six hours

### Both directions chosen at the previous review produced useful answers

At 15:50 the researcher chose both the fixed-width sufficiency test and the diagnosis of F1's puzzle failures (`decisions.jsonl`, review 1224-1545).

**The fixed-width test established that the first two causes are insufficient.**

DBX combines compensation of weak writes with the additional forgetting measured in HX1017's 22 heads, while keeping DB7's widths.

- On the first seed, it recovered 7.9 of the 11.6 points separating DB7 from HC.
- Across two seeds, it remained **3.7 points behind HC [−5.0, −2.4]**.
- The 3.8-point puzzle deficit comprised approximately 1.5 points from unfinished generations and 2.3 from broken completed answers.

`E-0194/log.md`, 16:27 and 17:09, step 46, including `r586` and `r603`.

This rules out the proposed sufficiency of the two interventions. It also corrects the previous review's suggestion that a residual gap would establish rounding-noise placement as the missing cause. The subsequent experiments found a more specific explanation involving retention during answering.

**The answer experiment located a remarkably large, preventable failure.**

At identical F1 thinking histories, replacing writes with exact writes from the first answer token recovered all 224 sampled answers across the malformed, omitted and matched groups. Replaying the entire history exactly gave the same result. Supplying the transition into the solution yielded correct cells on every tested omitted answer.

`E-0194/log.md`, 16:04–16:34, steps 43 and 47, including `r535–536`, `r538`.

These results establish that the sampled histories contained enough information to produce the solution. F1's accumulated thinking-state error did not prevent recovery with exact subsequent writes. The sample excluded thinking histories longer than 9,000 tokens, so the conclusion should remain conditional on that population.

The earlier concern about the probability interpretation of the structural-token score was addressed. Step 44 subsequently failed its empirical test anyway. It ranked E77 as safe despite E77 frequently omitting the solution. The decision to abandon F2 was justified (`log.md`, 16:42).

A common structured decoder remains untested on the full benchmark. The forced transition establishes that the information is accessible, while leaving the performance of a deployable decoding remedy open.

### The most important discovery is that forgetting has opposite consequences during generation

Step 48 imposed F1's measured average loss of old content on an otherwise exact state. Accuracy fell to 63.4%, compared with 78.1% for the actual codec on the same diagnostic population (`log.md`, 16:47).

The mean retention error alone can therefore produce the answer failures. Additional rounding noise is unnecessary for their existence.

By contrast, reducing excessive retention helped finish mathematical reasoning. In step 45, removing excess retention from 61 slow heads improved MATH by 18.2 [10.2, 27.3] points and ZebraLogic by 2.0 [0.0, 4.5] in the exact-state model carrying the measured retention law (`r548`, 16:33).

There is an important interaction. Changing those 61 heads alone against otherwise exact behavior improved development closing by only 6.2 points. Their effect was much larger in the presence of the other heads' forgetting (`r530–533`, 16:04).

This makes the problem more interesting than finding a universally desirable amount of retention. The value of remembered content depends on what other heads retain and what the model is currently doing.

### The project identified distinct demands on memory during answering

The sequence of failed explanations was productive.

| Test | Result | What it changes |
|---|---|---|
| A1 minimizes aggregate forgetting | 88.8% versus HX1017's 98.2% on diagnostic answers | Aggregate retention is insufficient |
| Compensate A1 | 85.3% | Restoring write strength does not repair the map |
| Protect layers 11–15 in F3 | Finished-wrong puzzles fall from 13.8% to 6.1% | A specific location matters, but substantial damage remains |
| Protect head (18,8) | Raw newlines fall from 23.2% to 0.9% | A clear memory function, mostly forgiven by the grader |
| Protect head (22,13) | 56% of the measured log-odds correction at genuine opening quotes | A candidate explanation for consequential quotation errors |

`E-0194/log.md`, steps 51–57, 17:29–20:07, particularly `r604`, `r628–651`, `r666`, `r674–695`.

The distinction between raw newlines and bare quotation marks is instructive. The former produced a very strong mechanistic result while explaining little of the actual benchmark loss. The latter remains a candidate pending free-generation verification in the real codec.

The strongest evidence concerns a different failure, forgetting that the solution field must follow the explanation.

In 60 unselected answer texts, replacing DB7's widths and compensation constants with HX1017's in just 17 heads of layers 16–23 improved the log-odds of the required continuation by **1.33 [0.88, 1.77]**. The reverse replacement lost 1.39 points. The other 28 changed heads in these layers provided no detectable benefit.

`E-0194-r715–719`, 20:40, step 59.

The subsequent intervention sharpened the explanation. Substituting HX1017's measured retention in those 17 heads into DB7's retention law recovered 2.24 [1.98, 2.50] log-odds. Substituting HX1017's weak writes alone produced 0.00 [−0.07, 0.05].

`E-0194-r738–747`, `r752–755`, 21:11–21:32, steps 60–60b.

That is strong causal evidence for retention. The remaining qualification matters for the eventual mathematical model. The isolated laws were measured without compensation, whereas the actual 17-head transplant changed compensated widths and constants together. The compensated residual laws still need measuring before attributing the entire real-codec effect quantitatively.

### The first independently constructed allocation has reached the original heuristic

S3 combines compensated F1 thinking with compensated A2 answering. A2 minimizes loss of old content subject to the byte ceiling, a layer-zero damage constraint and a total damage bound.

| Comparison | Accuracy difference, percentage points |
|---|---:|
| S3 versus ordinary HX1017 | +1.2 [−0.6, 2.9] |
| S3 versus HC | −2.1 [−3.7, −0.6] |
| S3 versus F1 compensated | +15.1 [12.3, 18.1] |
| S3 versus the same thinking answered by HC | 0.0 [−1.1, 1.1] |

`E-0194/step59_S3.txt`, `r720–727`, 20:51.

This is the largest constructive advance of the window. The allocation uses neither HX1017's width assignments nor an accuracy search to select individual widths. Its constraints were developed after analyzing the benchmark failures, which makes the fresh evaluation important.

The answer map has now reached a strong reference on these histories. Further optimization of quotation-mark or comma protection has a relatively small immediate prize.

The remaining difference from HC is associated with the thinking histories. S3 cuts 7.3% of generations compared with HC's 5.7%. This is evidence about where to look next. The equal aggregate scores of S3 and S2H do not establish that every answer-side difference has disappeared.

## Why the preceding three days change the recommendation

The original problem has grown clearer through three successive findings.

**December 22.** Better local state fidelity did not reliably translate into better long generation. HX1017 spent roughly two-thirds of its excess puzzle length after the grid was already correct. Twenty-five of 68 capped outputs contained the correct grid earlier (`E-0187/log.md`, 21:15, step 6a).

**December 23.** Changing the write law at unchanged widths raised W5S development closing from 30.8% to 42.8% and correctness from 11.2% to 19.7%, reaching approximately exact-state performance (`E-0191-r153–154`, 23:28). This established that codec behavior can dominate allocation quality.

**December 24.** The project first showed that forgetting can improve stopping, then showed that the same physical mechanism can destroy an unfinished answer. Finally, it constructed an answer allocation that recovered those failures.

The user's immediate goal is to explain why the heuristic state allocation works and derive its solution before returning to dynamic state and KV allocation (`process/goal_sources.md`, December 24, 04:04–04:05, 10:28 and 10:47).

The project is now close to answering that question in a useful sense. HX1017 appears to combine enough forgetting to terminate reasoning with enough retention in particular heads to preserve the demands of the answer.

**What remains uncertain is whether this balance requires changing widths during generation.**

The current evidence demonstrates that the two phases reward different properties. It has yet to demonstrate that one suitably constructed map cannot supply both.

## Where progress is being lost

The bottleneck is the selection of the next comparison after a mechanism is found.

Idea generation and experimental throughput are both strong. More than 200 additional run identifiers appeared in this window. The researcher rejected several attractive explanations within hours and obtained multiple interventions with large effects.

The recurring weakness is that the researcher constructs each new method around the most recently diagnosed failure, then compares it against the original heuristic. That leaves a simpler explanation untested.

A1 failed because its objective neglected important heads. F3 repaired one class of failures while leaving another. A2 introduced a constraint motivated by those failures and subsequently reached HC's answer quality. At that point, the question changed.

The experiment with the highest information value became **what happens when A2 also determines the thinking state**.

F3 is insufficient evidence against that possibility. It was constructed by maximizing predicted closing under a retention constraint. A2 solves a substantially different optimization problem. The former's failure cannot establish the latter's thinking performance.

There is also little current evidence that maximizing F1's predicted closing benefit is a good thinking objective. F3p retained nearly F1's predicted benefit, 11.0 versus 11.3, yet lost approximately nine MATH points on the first seed (`E-0194/log.md`, 19:07). F1 compensated itself trails HC on actual completion.

The strongest way to accelerate research is to make every phase-specific proposal compete immediately with its best constituent used throughout generation. That comparison tells whether the phase dependence is earning its implementation cost.

## The next six hours

### 1. Complete step 61 and interpret it narrowly

The carried-state switch is the correct immediate experiment. Its eight parts started at 21:33 (`r758–765`). I found no completed aggregate result at the review cutoff.

Keep the existing comparisons with S3 and HX1017. Also report the difference from HC and the categories of incorrect output.

If the switch loses materially, follow the already amended step 61 control. Incorporate the first answer write into the conversion so that the state is rounded only once. Then compare exact subsequent writes from the original and converted states if necessary.

This distinguishes damage caused by conversion from information previously erased during thinking. It is particularly important given the earlier KV finding that correcting conversion gain recovered 11.6 of 14.9 lost points (`E-0193-r27–29`, December 24, 04:20).

### 2. Run static compensated A2 now

Use the existing A2 map and constants unchanged, the same 634 items, seed, sampler, cap and common end rule. Run ordinary generation from the beginning.

Compare against SW, S3, HC and compensated F1, paired by item. Report separately for each task:

- Correct answers.
- Generations cut before completing thinking.
- Completed answers with malformed structure or omitted solutions.
- Completed answers with incorrect values.
- Generated tokens and throughput.

The existing results provide most of the comparison. One additional full benchmark arm should cost approximately 2.8 GPU-hours, based on the recent eight-part runs. Replicate the decisive contrast with a second seed if the first result is close.

I would freeze the following interpretation before examining outputs.

| Outcome | Decision |
|---|---|
| Static A2 reaches HC within the existing two-point noninferiority margin and SW provides no meaningful gain | Prefer the static construction. Explain HX1017 through the retention and damage constraints. |
| SW improves materially on static A2, principally by reducing unfinished thinking without increasing answer failures | The phase-dependent allocation has earned further development. |
| Static A2 and SW both trail HC through unfinished thinking | Investigate the thinking-side retention law at fixed widths before designing another allocation. |
| SW trails static A2 or S3 through broken answers | Resolve the conversion and carried-state mechanism before any deployment claim. |

Use paired confidence intervals. An inconclusive interval is a reason for the second seed, especially on the 88 MATH items.

### 3. Preserve the fresh evaluation

Step 62 has already started the HX1017 and HC references on 546 newly generated puzzles (`r748–751`, 20:59).

Keep these results separate from method selection. Freeze the chosen construction using the existing diagnostic and benchmark data, then evaluate it once on the fresh puzzle set.

Report both comparisons. The original HX1017 comparison answers the user's question about reproducing heuristic performance. HC is the stronger reference for deciding which technology to carry forward.

Fresh puzzles cannot independently validate the mathematical reasoning result. A second seed or fresh mathematics evaluation remains necessary for that claim.

### 4. Establish a feasible memory implementation if switching wins

There is one concrete blocker to the deployment interpretation of step 61.

`experiments/E-0194/code/sw194.py:32–44` allocates another complete set of codes, auxiliary storage and queues for every layer and batch row alongside the original state. Lines 75–83 also use an FP32 slab during conversion.

The switch genuinely carries information from the first state into the second. Its accuracy result can answer that causal question. But the fact that each individual map fits 7 MB does not establish that the implementation switches within 7 MB.

If switching wins, implement one packed state arena with bounded conversion scratch, reuse the unchanged queue, and measure peak memory and throughput alongside static A2 and HC. Account for any scratch in the comparison.

This is another reason to buy the static A2 result immediately. It determines whether that engineering work is necessary.

## Strongest alternative direction

The strongest competing mechanism is a **fixed-width correction of excess retention in slow heads**, selectively applied where the measured codec keeps old content longer than the exact recurrence.

There is pertinent independent evidence. [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) finds that rounding can suppress decay in slow Gated DeltaNet heads and demonstrates recovery through selective stochastic rounding. [LoReS](https://arxiv.org/abs/2611.01864) combines decay-based mixed precision with stochastic rounding for recurrent-state quantization.

These results strengthen the case for correcting biased retention directly. They do not establish that the same remedy works in this project's approximately 7 MB, aggressively quantized regime.

The cheapest observation that would elevate this alternative is to measure the **real compensated A2 and F1 retention laws**, especially the positive residual retention of slow heads, alongside HC. Then use the existing exact-state intervention machinery to remove only the measured surplus for the weaker thinking map.

If that recovers the missing closing advantage without introducing answer failures, implement the corresponding fixed-width correction and test it against the switch. If those maps have little surplus or removing it has little effect, investigate the placement and interaction of deliberate forgetting instead.

This is preferable to applying unrestricted compensation. Near-full correction of old-content loss previously collapsed HX1017's development closing to 13.0% (`E-0191-r155–156`). The intervention must distinguish excess retention from useful forgetting.

I would defer this alternative until static A2 has been measured. Its result determines which map needs correction and whether the remaining deficit is large enough to justify the work.

## Assessment against the ultimate goal

The state question is substantially closer to resolution than it was six hours ago. The project now has causal evidence for two competing requirements, a constructive solution for answering, and a plausible independent allocation reaching the original heuristic under replay.

The dynamic joint goal remains open. Neither HC nor S3 establishes a win at equal measured peak memory against the strongest fitting static allocation, progressive KV alone, or the named published rivals in `CHARTER.md` §1.1. The state-versus-KV interaction also remains unresolved.

I would maintain the user's order of work. Finish the state explanation and its independent construction, tell the user exactly what has been established, and then return to the joint problem.

The immediate opportunity is inexpensive and unusually decisive. The project already possesses the allocation needed to test whether switching is necessary.

```review
direction: {next: "Finish step 61 and run the existing compensated A2 allocation throughout generation on the same 634 items. Compare static A2, the carried F1u-to-A2 switch, replay S3 and HC before freezing the fresh candidate.", why: "A2 already matches HC when answering identical thinking histories. Its unmeasured thinking performance determines whether phase-specific widths are necessary, whether a simpler independent construction solves the heuristic question, and which remaining mechanism deserves work.", evidence: "E-0194 step 43 recovered 224/224 with exact answer writes. Step 46 DBX minus HC was -3.7 [-5.0, -2.4] across two seeds. Steps 59-60b r715-755 identify retention in 17 late heads. step59_S3.txt gives F1u 76.3, S3 91.5, HX1017 90.3, HC 93.6 and S3 minus S2H 0.0 [-1.1, 1.1]. Step 61 r758-765 started at 21:33.", test: "One unchanged static compensated A2 arm with matched seed, cap, common end rule and paired per-task accuracy, cuts, malformed or omitted solutions, incorrect values and throughput. Compare with SW and HC. Preserve step 62 for the frozen construction.", cost: "Approximately 2.8 additional GPU-hours for static A2 and another 2.8 if a second seed is needed. Step 61 and the fresh references are already running.", decide: "If static A2 reaches HC within two points by paired lower bound and SW adds little, prefer static A2. If SW materially reduces cuts while preserving answers, pursue a memory-feasible switch. If both trail HC through thinking, measure and selectively correct excess retention at fixed widths. If SW loses through broken answers, isolate conversion rounding first."}
blockers:
  - {claim: "Step 61 can establish carried-state accuracy but cannot establish a switch at the claimed 7 MB deployment peak because the implementation simultaneously allocates both state stores.", evidence: "experiments/E-0194/plan.md:448-450; experiments/E-0194/code/sw194.py:6,32-44,75-83. The second store includes codes, auxiliary data and queues for every layer and batch row, with an FP32 slab used during conversion.", fix: "Keep the current run as a causal accuracy diagnostic. Before claiming equal-memory deployment, reuse one packed arena and the existing queue with bounded conversion scratch, then measure total peak bytes and throughput against the static references."}
```