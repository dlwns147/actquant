# Research review — 31 December, 21:45

## Recommendation

**Finish the current Qwen counter experiment, but add the missing control that isolates allocation. Then test whether the allocation advantage survives the best available state rounding on Falcon-H1R.**

This is the shortest route to establishing the contribution the user wants. There is now substantial evidence that the way the state is stored matters, and encouraging evidence that the order of compression matters. The project still cannot say confidently how much correct generated content comes from its allocation method alone.

The immediate experiment is inexpensive. Step 369 already has two runs queued, r4794 and r4795. Add two corresponding runs of arm O, which uses exactly X's allocation schedule with the write correction disabled. The implementation already exists in `experiments/E-0194/code/joint199.py` and `mk199.py`.

Use the same exact prompt, 100 texts, seeds, memory caps and every-write rounding as the four existing progressive rivals. Report correct lines, correct lines within common reach, and new recall errors before either output first breaks the requested program.

This gives three useful outcomes.

- **O beats the strongest rival on common content.** The allocation itself has earned further investment. Test which decisions produce the gain and whether they transfer across hybrid architectures.
- **X wins and O does not.** The correction or its interaction with allocation deserves investigation. The score has yet to establish an independent advantage.
- **Neither wins while G remains ahead.** Concentrate on state storage and the frequency of rounding. The comparison giving every rival G's write rule becomes especially important, subject to the outstanding user decision.

Keep the requested reconstruction of the published baselines running alongside this experiment.

## What changed in the last six hours

### The previous review found a real problem and a surprisingly effective remedy

The previous reviewers agreed that the starting 8-bit state accounted for most of Falcon-H1R's measured error. The researcher chose to separate errors in the stored matrix from errors in the buffered updates, then investigate whichever component mattered.

That decision paid off.

| Test | Result | Consequence |
|---|---|---|
| Step 345, r4440 | Exact buffered updates leave 99.4% of the error. INT8 updates increase it to 131.3%. | Close the update-format branch on Falcon-H1R. |
| Step 360, r4495 | Stochastic rounding leaves 3.1% of the error above the numerical floor. Re-encoding a fresh exact state essentially removes it. | Repeated matrix rounding is the important mechanism. |
| Step 363, r4622 | Stochastic versus nearest rounding gives KL ratios of .067, .076, .348, .644 and .846 at 8, 6, 4, 3 and 2 bits. | The repair works across the tested Falcon widths. |
| Step 363, r4629 | Nemotron gives .88, 1.04, 2.24, 1.23 and 1.15 at those widths. | A universal stochastic rounding rule fails. |
| Step 363, r4721 | In the actual gradual Falcon schedule, stochastic rounding reduces KL from 25.14 to 13.41 thousandths of a nat per token. Choosing rounding per head gives 14.15. | The simple published remedy wins here. The proposed per-head selection has earned no additional credit. |

The mechanism needs more careful wording than the first interpretation of r4495. Step 364 found little correlation at the specified eight-fold lag on Falcon and failed its predefined bias test. Nemotron showed substantial correlation, yet stochastic rounding was worse at four bits. Its additional local rounding noise outweighed the benefit of removing correlation.

The promising scientific question is therefore **when the error accumulated over successive state updates outweighs the extra noise introduced by stochastic rounding**. The measurements at 19:52 and 19:59 support that distinction. They do not yet establish a general predictor.

The other notable result is that Falcon's allocation remains promising after improving the codec. With stochastic rounding on both sides, the joint schedule has .298, .266 and .215 of the corresponding fixed-state progressive rivals' KL within their respective reaches. These are large differences. The equal-width-count comparison against GGA's head order gives .775 [.700, .845], but that comparison used the mixed rounding rule which subsequently lost to uniform stochastic rounding.

Complete owed #51 under the winning rule before crediting the head score. No generated-answer advantage has yet been established from these Falcon measurements.

### The comparison against existing methods became more trustworthy

The user's request to check the original implementations uncovered differences that changed the scientific interpretation.

- Correcting prompt processing raised the static baseline from 47.0% to 54.5% at 4K and .60, entirely through more completed answers (r4463–r4464).
- The original PM-KVQ sensitivity calculation and integer program had been omitted. `room368.txt` establishes that restoring them can change six of the 24 cells at .50 and .60, with additional changes to memory allocation between layers.
- The state quantizer of 2611.38968 is now independently checked against its original implementation. At four bits its own code with PW incurs .190 additional nats against .006 for the previously substituted GGA code with PW (r4759, r4767).

These corrections were necessary. The [PM-KVQ paper, section 3](https://arxiv.org/pdf/2505.18610) explicitly uses sensitivity to assign different widths to different blocks. Having all layers fall together removes a principal part of its allocation method.

The earlier record was available. `plan.md` already described PM-KVQ's per-layer allocation, while `refs/pmkvq/departs.md` records the inherited implementation without it. Even that departure record's assertion that .60 cannot change is contradicted by the subsequent feasibility calculation.

The underlying problem was allowing a method's intended specification to stand as evidence of what its executable actually did. **Make the reference comparison executable before generating large tables.** For each method, retain a small reference case that checks the prompt transition, the selected widths, the times of compression and the resulting stored values. Generate the comparison description from those checks. Steps 355, 367 and 368 have already supplied much of the necessary machinery.

### The corrected answer results narrow the claim

The latest exact-prompt results for Qwen3.5-4B are informative even while the rivals are being rebuilt.

| Setting | X | Best existing progressive rival | Difference |
|---|---:|---:|---:|
| 4K, .50 | 60.8 | 50.0 | +10.8 [3.4, 18.1] |
| 4K, .60 | 72.5 | 74.5 | −2.0 [−8.9, 4.9] |
| 8K, .50 | 60.5 | 48.2 | +12.2 [5.6, 18.9] |
| 8K, .60 | 66.0 | 64.5 | +1.5 [−4.3, 7.3] |

Sources are r4534, r4536, r4749 and r4723. These are provisional comparisons by the memory ledger.

At .50, much of the advantage comes from generating farther. At 4K the advantage disappears within the strongest rival's length limit. At 8K the corresponding difference is +4.8 [−1.5, 10.8]. At .60 there is no established overall advantage over the strongest progressive rival. The 8K result also moves in opposite directions on puzzles and mathematics.

The counters offer another way to measure content. Under corrected prompt processing, G scores 47.6% against 42.1% at .50 and 50.9% against 46.4% at .60. At .50 the simultaneous interval on common lines against the five-bit rival still includes zero. At .60 all four common-line comparisons are positive. The first-error analysis also finds fewer recall slips before either output breaks (r4459–r4471, p176).

Those are useful results. G rounds once in nine writes and its rivals round every write. Step 369 addresses that difference from the project's side.

## Why progress has been slower than it should be

Over the preceding three days, the project repeatedly found a large effect and then discovered that a different part of the system explained it.

- **28–29 December.** Early compression of slow state heads substantially changed mathematics results and damaged puzzle outputs. Recovering precision for the answer helped some settings, but a simple prompt-dependent choice matched or beat it elsewhere. The user's concern about generality was justified (`RESEARCH.md`, steps 224, 246 and 247).
- **29–30 December.** The counter tasks separated remembering information from merely completing an answer. Gradual compression clearly beat applying the final widths immediately. The whole-plan predictor exposed dependence on how long ago a cut occurred. Less frequent rounding then produced a substantial improvement in state fidelity, with much smaller gains in generated content (steps 269, 294, 295, 299 and 305).
- **31 December.** The project found a much larger storage effect on another architecture, discovered that its remedy reverses on Nemotron, and corrected important baseline discrepancies.

The weakness is now **how effects are attributed when several decisions change together**. There is no shortage of plausible ideas. The project has repeatedly expanded a promising comparison before establishing which component earned its gain.

Step 369 contains a specific example. Its frozen rule permits crediting allocation when X wins by at least 2.3 points without the correction-free control. The justification is an earlier average correction benefit of 2.25 points on mathematics and puzzles. That estimate had an interval of [0.0, 4.5], came from different tasks, and preceded the prompt repair. It supplies no upper bound on the correction's effect on counters.

The project's own `joint199.py` already supplies the intervention needed to answer this. Run it regardless of the size of X's lead. Preserve the frozen X comparison as a comparison of complete methods.

There is another inexpensive improvement. `read369.py` bases its positive decision on all requested lines. The previous day's work already showed that preserving the requested format can improve this quantity without improving recall (`log.md`, 12-30 16:57, p152 and r3926). Use the existing first-program-failure analysis from p176 alongside the main result before calling a gain an improvement in memory.

## The strongest alternative

The most promising independent research direction is a **principled rule for choosing rounding from the persistence of state errors**.

For a fixed sequence of updates, propagate the observed local rounding errors through the actual recurrent state transitions. Measure how much the propagated errors reinforce one another and compare that with the added local variance of stochastic rounding. Predict the preferred rule on calibration texts, then test those predictions on different texts against nearest rounding, uniform stochastic rounding, the published decay-based mask and the existing stored-path price.

Start with the already recorded Falcon and Nemotron traces from step 364, particularly the four-bit cases where the preferred choice reverses. Use the actual state transition for Qwen when extending the test. A scalar decay approximation requires separate justification there.

This is stronger than simply adding another per-head price. It explains why the same remedy helps one architecture and harms another. It also offers a cheap way to reject a proposed mechanism before spending more GPU time on it. The project has already recorded the necessary warning about the unverified cross terms in owed #48.

I would put this second for the next six hours. Uniform stochastic rounding already wins the Falcon comparison, and the newly proposed selection rule has yet to establish an advantage over it. Meanwhile, the Qwen answer attribution can be resolved with two small additional runs using existing code.

The other outstanding alternative, estimating cut damage from an already compressed prefix (owed #25), remains worthwhile if the matched allocation comparison fails. Its cheapest test is still a paired exchange from the same compressed prefix at decisions where two schedules disagree. The new storage evidence makes it less urgent than establishing what the present allocation already contributes.

## GPU use and turnaround

The latest 24-hour sample in `gpu_use.txt` records 169.3 card-hours on gs14 at 68% mean utilization and 16.3 on Slurm at 90%. Its estimated losses are 53.7 and 1.6 card-hours respectively. These are sampling estimates, not a measurement of recoverable research time. The sample misses 366 E-0194 runs.

Two causes were demonstrated and repaired.

- **Repeated individual state conversions.** Grouping conversions reduced their time from 181.6 to 15.8 seconds in r4453. The fix initially reached only one driver. The other driver subsequently spent 983 of 2,899 seconds in conversions in r4537, with a similar result in r4538. Porting the grouped implementation reduced whole-run time from 481 to 168 seconds in r4710. Put the conversion implementation and its byte-equivalence test beneath both drivers so future optimizations reach both together.
- **Repeated CPU construction of an unchanged matrix.** `grid356.py:39` evaluated the Hadamard construction on every dictionary lookup. Three loss-grid runs occupied 49 CPU cores. After caching the matrix correctly and limiting threads, total use fell from 54 to 11 of 64 cores (`log.md`, 21:09). This fault had also affected r4473–r4475. Keep the corrected implementation shared between the loss grids.

The remaining engineering priority is the recurring hybrid replay work. `k322n.sh` and `k322r.sh` account for 11.2 estimated lost card-hours together. Profile the recurring operation before expanding the Qwen and Nemotron rounding grids. Retain the user's requested bounded engineering effort.

Slurm was checked repeatedly and used for independent hybrid work. There were over 100 waiting jobs at 17:16 and roughly 180 ahead on L40S at 20:21, alongside several unusable CUDA placements. The record supports congestion and failed placements. It does not establish a large preventable delay from leaving available Slurm cards unused.

## What would count as progress by the next review

The strongest six-hour outcome would be a defensible statement about whether the joint schedule improves generated content with the state coding rule held fixed, accompanied by the corrected published rivals and a Falcon head-order comparison under its winning rounding rule.

That would decide where the next research effort belongs. The remaining acceptance conditions still include equal measured peak memory, actual generation throughput, published long-output benchmarks and generality across hybrid architectures. The current ledger comparisons and fixed-text KL results do not establish those conditions.

```review
direction: {next: "Complete step 369 with correction-free arm O at both caps, then test Falcon head ordering at equal width counts under uniform stochastic rounding. Continue the requested baseline repairs alongside these tests.", why: "The project has evidence for a large state-storage effect and a possible allocation advantage, but its generated-content comparison still changes the write correction along with allocation. Separating them determines which contribution deserves the next investment.", evidence: "E-0194 r4440, r4495, r4622, r4629, r4721: Falcon stochastic rounding cuts gradual KL to .534 of nearest, while Nemotron four-bit KL rises to 2.24. r4459-r4471: G leads the strongest existing counter rival by 5.5 and 4.5 points with different write rules. mk369.py:7 retains a correction whose previous estimate was +2.25 [0.0, 4.5]. joint199.py already implements the correction-free control.", test: "Use the step 369 exact-prompt texts, seeds, caps and schedules for O with b and c zero at every width. Compare O and X against all four every-write rivals with paired simultaneous intervals, correct lines within common reach and recall slips before the first program failure. Check the counter-specific PM-KVQ feasibility as well. On Falcon compare the two head orders under SS rounding and identical width counts.", cost: "Step 369 already budgets two runs of 0.5 GPU-hours each. Estimate another 1-2 GPU-hours for O plus a smoke test, allowing for its older driver. The Falcon control can reuse the existing prices and eight texts. The rounding mechanism check can start from saved traces.", decide: "If O retains the content lead, prioritize allocation and its transfer across architectures. If only X wins, isolate the correction and its interaction with allocation. If neither wins, prioritize state storage and the matched fold-once-in-nine comparison. Credit Falcon head ordering only if its advantage survives the winning rounding rule."}
blockers:
  - {claim: "Step 369's frozen positive decision cannot attribute a sufficiently large X lead to allocation alone because X retains a write correction absent from the rivals.", evidence: "experiments/E-0194/code/mk369.py:4-7 permits attribution without O at a lead of 2.3 points or more. The cited correction estimate is +2.25 [0.0, 4.5] on different tasks. code/read369.py uses all requested lines for that decision.", fix: "Keep r4794 and r4795. Add matched correction-free O at both caps using joint199.py and mk199.py, and require the common-content and first-error results before attributing the gain to allocation."}
```