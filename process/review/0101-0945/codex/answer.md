## Recommendation

**Make the next six hours about why gradual KV compression preserves content, and whether that mechanism transfers to Falcon-H1R.** Continue steps 396–398, but add a control to step 398 before interpreting its result.

The strongest discovery of this window is that the joint method can preserve information even with the published state quantizer and a fixed state allocation. On Qwen, lowering KV precision gradually recovered **2.52 percentage points of correct counter lines**, including 3.43 points on lines both methods wrote. Neither the proposed KV ranking nor the dynamic state allocation has independently demonstrated a comparable content gain.

That changes the research question. How much does the best existing approach lose by compressing a large part of the cache earlier than necessary? Can a simple scheduling principle recover that loss across architectures? Only then ask how much an intelligent ranking adds.

This gives the project a plausible general contribution to dynamic allocation, a mechanism that can be modeled mathematically, and a way to distinguish it from the published progressive quantization method.

## What changed in six hours

The user's priorities remain an efficient joint score and search, an effective dynamic state quantizer, and generality across hybrid architectures. The most important qualification comes from December 29:

> "망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고"

The user allows forgetting as a mechanism if its benefit generalizes to long-output tasks. Finishing puzzles sooner alone is insufficient. The January 1 instruction also rules out further measurements of the fixed GGA+PW plus fixed KV split. The following recommendation respects both constraints (`process/goal_sources.md`, December 29 through January 1; `CHARTER.md` §1.1; `RESEARCH.md`, Queue).

### The allocation result became substantially clearer

The previous review's attribution concern was real. Removing the write correction still left dither and read-shaped rounding in the proposed arm. Partner p180 caught this, and step 372 added the genuinely matched arm.

At the .50 cap, the plain-code schedule beat all four progressive rivals on the counter task. Its smallest lead was 3.32 points, with a simultaneous interval of [0.90, 5.81]. The corresponding .60 result was inconclusive. The .50 recall result before the first program failure also became inconclusive when one influential text was removed (`experiments/E-0194/log.md`, r4928, 23:39 and 00:32).

During this window, the project separated the parts of that result.

| Comparison at .50 | Result | What it establishes |
|---|---:|---|
| Proposed state head order versus GGA+PW, 8K and 16K | −3.75 points [−6.6, −0.9] initially | No reason to prefer the proposed state ranking on answers. The repeat weakened the difference. |
| Proposed state/KV exchange rate versus quarter and fourfold KV price | +2.4 [−0.9, 5.5] and +4.5 [1.4, 7.6] | Making state excessively cheap to compress hurts. The particular proposed rate remains unproven. |
| Proposed KV order versus plain layer order, same gradual queue | +3.50 [0.7, 6.4] on answers | A promising finishing effect concentrated on puzzles. |
| Same KV order comparison on counters | −0.28 [−1.64, 1.13] | No content advantage demonstrated. |
| Falling state versus fixed mean-five-bit state, gradual KV | +0.14 [−1.52, 1.81] on counters | Extra reach has yet to yield extra correct lines. |
| Gradual KV versus simultaneous KV cuts, same driver and fixed state | **+2.52 [1.19, 3.82]** | The strongest evidence for preserving content. |

Sources are `log.md`, r5085, r5120, r5124, r5132, r5142 and r5144, and `read393_50.txt`.

The last comparison deserves particular attention. The two arms wrote 75.7% and 75.8% of requested lines. The gradual arm made 234 fewer recall slips on 42,868 shared lines. The difference grew from zero in the first quarter to 7.1 points in the third. This is much closer to the user's intended mechanism than most recent answer gains.

The main-task results are still useful. At .50 the current method achieved 60.5% and 61.5% at 8K and 16K, versus 48.2% and 52.5% for the mean-five-bit progressive rival. However, its KV-order gain over the simpler gradual schedule coincided almost entirely with more puzzles ending. At .60, where neither arm filled memory, the same pattern recurred at 8K, +3.50 [0.0, 7.2] overall and no additional correct puzzles among mutually finished pairs (`partner/p190.md`, r5142, r5154).

The evidence supports a useful system. It still falls short of showing that its learned ordering is the reason.

### The state quantizer and state score lost their strongest positive evidence

The previous review's rounding direction received a meaningful test.

- On Falcon-H1R, the proposed state head order under uniform stochastic rounding reduced fixed-text KL to 0.835 [0.772, 0.963] of the published order at matched widths. The subsequent coupled puzzle pilot gave only +0.5 points [−5.0, 6.0] over 109 puzzles and two draws. The coupling check passed. The answer comparison remains underpowered (r4925, r4985).
- On Qwen, nearest rounding beat stochastic rounding at every held width under both write frequencies. The stored-error predictor got nine of eleven decided comparisons right where always choosing nearest got eleven. The subsequent stalled-entry and gated stochastic rules also failed (r4947, r5073, r5149).
- The proposed complete state codec gained only +0.44 [−2.31, 3.12] pooled on the main tasks against the rivals' plain code. Removing it was justified (r4976).
- Most importantly, the published state order produced **1.70 times the fixed-text KL** of the proposed order on long Qwen texts while initially winning the answer comparison. Changing the write frequency did not reverse that discrepancy (r5109).

The last result should govern future experiments. Whole-output KL remains useful for detecting numerical damage, but it is an unreliable objective for choosing a long-generation allocation.

The full previous rounding proposal was not completed. In particular, I found no decisive exact-scale stochastic comparison or complete cross-model contest against the published decay mask. The evidence makes those low-priority omissions. They would explain rounding behavior without yet establishing a useful dynamic quantizer. Contribution 2 remains open.

## Why this is the right problem now

Three days ago, the project already had evidence that preserving old information and finishing a task can pull in opposite directions.

On December 29, forcing forgetting reduced correct counter lines from 70.6% to 49.5%. Lowering KV from four to two bits gave 46.5%, with 7.8 additional recall errors per hundred accesses more than 32 lines apart (r3570, r3572). This supplied a mechanism and a diagnostic.

On December 30, steps 294 and 298b tried 81 alternative real-queue orders without finding a 3% KL improvement over the existing order (`log.md`, 11:46, r3844–r3851). The search then had little remaining room under its chosen objective.

On December 31, the prompt fidelity repair changed the static result by 7.5 points, entirely through finishing. The requested baseline rebuilds subsequently corrected the state codec and added PM-KVQ sensitivity and integer programming where feasible. Those repairs were essential. The rebuilt .60 and .70 results leave substantially less evidence for a general lead than the tight .50 headline suggests (`RESEARCH.md`, Compare against; r4463, r4464, r4939, r5000, r5088, r5090, r5126, r5128).

The limiting factor is now **how the project chooses the quantity to optimize and separates its causes**. There have been plenty of ideas. Several were tested against an objective that rewards behavior the user explicitly questioned. The strongest direct content evidence appeared when the project finally separated scheduling from state allocation and driver behavior.

One change would improve the research loop. For every proposed allocation score, require a comparison on generated content with the same state bytes, KV cut times and reach, alongside the answer and KL measurements. For a proposed scheduling rule, hold the order fixed and vary the times. Put those controls in the experiment specification before queueing the large answer grid.

## The cheapest decisive experiment

### 1. Complete the existing Falcon comparison with one additional schedule

The correction at 09:03 is consequential. Falcon-H1R's original counter gate reported 9.6% correct because its lines began with `Step`. The corrected score is 44.0%, with 93.5% written. Qwen itself achieves 53.9%, below the project's subsequently chosen 60% gate. The decision to reopen Falcon was right. Nemotron's corrected result remains too weak for this task (r4143, r5147, r5148; `code/read392b.py`).

Step 398 is therefore the best immediate use of another architecture. The four rival runs r5170–r5173 are already submitted.

There is one important limitation in its planned causal comparison. I inspected the saved `E-0191/specs/an398_P5.json` and `an398_F5.json` schedules directly. All 100 texts have the same respective plans.

| Generated token | P5 | F5 |
|---|---|---|
| 2,636 | All 176 KV units fall to three bits | Five units fall to three bits |
| 5,580 | All 176 remain at three bits | 172 individual reductions have occurred, including 64 reductions to two bits |
| 5,708 | All 176 fall to two bits | 178 reductions have occurred, including 67 reductions to two bits |
| 11,596 | Memory limit | Same memory limit |

F5 changes **when cuts happen, which units are cut, and how deeply they are cut**. Among its first 100 reductions, 70 affect values and 33 reach two bits. The frozen comparison can establish the benefit of this combined schedule. It cannot identify gradual timing alone.

Add one arm that takes F5's exact ordered list of 352 one-bit reductions and executes the first 176 at token 2,636 and the remaining 176 at 5,708. Preserve the state, codec, sampling, initial widths and reach. Check the actual byte ledger at every event before launching. If any head passes through two widths at one event, preserve the two conversion operations so that the comparison also holds the conversion path fixed.

This yields three useful comparisons.

- **F5 versus the grouped F5 order** measures the benefit of delaying the same reductions.
- **Grouped F5 versus P5** measures the benefit of choosing different units and depths at the same two deadlines.
- **G2 versus F5** measures the additional effect of dynamic state allocation, including the extra 2,048 tokens of reach. Report the common horizon separately.

Use the existing 100 texts, text-level paired intervals and the preregistered 1.9-point threshold. Require improvement on shared written lines too. Report new recall errors on still-correct counters by lag and by time relative to each deadline, before cumulative errors obscure the cause.

The extra Falcon arm should cost approximately **one GPU-hour**, using the step 398 launch estimates. The same control on Qwen should cost roughly another GPU-hour. Neither requires a new model or a new training procedure.

If the planned room check fails, retain the uncompressed and rival results but inspect their shared-line recall and coverage before closing the mechanism. The uncompressed row is an estimate of available headroom, not a mathematical upper bound on a compressed model.

### 2. Turn a positive timing result into a stronger idea

The natural theory is accumulated exposure to compression damage.

For an irreversible reduction \(i\) made at token \(t_i\), let \(d_i(u)\) be the expected additional damage at a later token \(u\). Its total cost through a horizon \(T\) is

\[
C_i(t_i)=\sum_{u=t_i}^{T}d_i(u).
\]

If damage is nonnegative and the future order and conversions are held fixed, delaying a reduction until the memory constraint requires it cannot increase this additive cost. The size of the gain depends on how much precision would otherwise have been surrendered early and how often the affected information is read.

This elementary result is a starting point. The interesting research lies in testing its assumptions for hybrid generation. State errors can propagate through subsequent writes, KV errors can damage future decisions, and conversion itself can have a cost. The December 29 lag results and today's third-quarter gain suggest an observable way to test the model.

First calculate, from saved schedules alone, the cumulative spare bytes over generated tokens under each policy. Predict where the grouped policy should suffer additional recall errors. Then test that prediction on the generated traces. A finding that the excess error begins around the grouped deadlines, especially for long-lag accesses, would support the mechanism much more directly than another overall KL ranking.

The published [PM-KVQ paper, §§3.1–3.2](https://arxiv.org/pdf/2505.18610) already proposes progressive compression and sensitivity-based block allocation. Novelty cannot rest on lowering precision progressively. The credible distinction would be a theory and implementation for scheduling small irreversible KV and recurrent-state reductions under one growing memory constraint, with measured evidence for when finer scheduling matters.

Before claiming a published-method win on Falcon, check its integer-program feasibility independently. `code/mk398.py:3` explicitly carries over Qwen's infeasibility without checking Falcon. The current uniform-width rivals are appropriate controls for this mechanism experiment.

## Alternatives and the next decision

**Continuing steps 396 and 397 is worthwhile.** Partner p190 correctly identified an overlooked explanation for the puzzle result. At 32 reductions, the proposed order has already applied 25–26 value reductions and reached two bits five or six times. The comparison order is much more balanced. Step 397 preserves those counts while permuting heads, an appropriate test of individual head ranking. The earlier step 273 had already found permutation losses on the shorter counter recipe (`partner/p190.md`, `grade273.txt`, `code/mk397.py`).

I would let those jobs finish and keep their frozen readings. Even a positive answer result needs the content check. The cheapest additional observation is to apply the same within-key and within-value permutation to the current 720-line counter schedule at .50, keeping all event times and widths. That tests whether the older result transfers to the present method without another 8K and 16K grid.

**The strongest unmeasured alternative is a simple schedule that protects keys and concentrates reductions on a few values.** If the grouped F5 order retains most of the content gain and the within-role permutation costs little, a compact rule governing the K/V split and width distribution becomes more promising than a learned individual-head ranking. If gradual timing wins while permutations have little effect, concentrate on the scheduling theorem and efficient implementation. If both matter, their incremental effects supply a clean case for the score and search contribution.

Returning immediately to state rounding is less attractive. Falcon's favorable KL result deserves preservation, but r4985 estimates approximately ten coupled draws per puzzle to resolve three points. The project just demonstrated that KL can select the wrong state order. Buying that large replication before the cheaper cross-architecture content experiment would slow learning.

## Research speed and use of evidence

Two delays are worth correcting at their source.

**Task gates need a parser validation step.** Falcon's usable counter result was on file from December 31 at 05:14 until January 1 at 09:03, almost 28 hours. The original exclusion restricted the search for a second hybrid and prompted further task gates. The existing text was sufficient to discover the problem. The 60% criterion also lacked a corresponding Qwen reference. Add a mandatory gate report containing decoded examples, unmatched-line counts, a manually checked sample and the primary model's reference score. The new reader is a good repair. I cannot attribute a precise number of wasted GPU-hours to the delay.

**Repeat controls need to follow known sources of variation.** The previous review's correction-free arm still retained two codec differences, caught by p180. Step 391's fixed-state comparison still differed at initialization, caught by p189 and repaired by step 393. P190 then identified the KV composition difference. These are manifestations of the same problem. Generate a comparison table from the actual saved schedules and codec settings before launch, listing everything that differs between arms. This would have exposed the remaining step 398 attribution problem as well.

The GPU record shows genuine improvement. The latest `gpu_use.txt` gives 174.4 sampled gs14 card-hours at 79% utilization and 21.1 Slurm card-hours at 93%. The preceding review reported 68% and 90%. Estimated unused capacity fell from 55.3 to 37.8 card-hours across the respective 24-hour samples. These are overlapping sampling windows, and the latest sample misses 440 E-0194 runs. They cannot establish six-hour recoverable losses.

The engineering work was productive. Step 381 reduced conversion time from 155 to 31.9 milliseconds per event and improved step throughput by 18.5%, with parity (r5069). In r5118, state conversions consumed only 80 of 2,022 seconds. The remaining dispatch overhead is worth addressing in the bounded engineering effort the user requested. It is unlikely to explain the main research delay. At 09:05 all eight local cards were occupied and the Falcon rivals had gone to Slurm.

One deployment issue remains material. `code/eng323.py:5–6` states that Falcon reserves its widest slots, approximately twice the .50 ledger amount. The proposed comparison is valid as a scheduling diagnostic. It cannot establish acceptance at equal measured peak memory. Keep the packed-pool work moving alongside it, and eventually report measured peak bytes, conversion operations and generation throughput for every finalist.

I found no other consequential missed record that changes the immediate direction.

**The best outcome by the next review is a direct answer to whether delaying the same KV reductions preserves content on two hybrid families, together with a measured estimate of what individual head ranking and state reduction add.** That would turn the current collection of positive and negative results into a research direction with a specific mechanism and a credible next method.

```review
direction: {next: "Complete steps 396–398 and add a grouped version of F5's exact KV reduction order on Falcon-H1R and Qwen. Establish how much content is preserved by delaying the same reductions, then model the accumulated cost of compressing early.", why: "Gradual KV compression is the strongest demonstrated content gain. The current evidence for learned rankings and state coding is dominated by finishing effects or fixed-text KL that can reverse the answer ranking.", evidence: "E-0194 r5144 and read393_50.txt: +2.52 [1.19, 3.82] correct lines, +3.43 [2.07, 4.82] on shared lines, 234 fewer recall slips. r5132: KV ranking -0.28 and falling state +0.14 on counters. r5148 corrected Falcon reference 44.0%. an398_F5.json and an398_P5.json: same reach 11596, different timing and width distributions.", test: "Execute F5's first 176 reductions at token 2636 and remaining 176 at 5708, preserving conversion order and checking the ledger. Compare F5 against this grouped order and the grouped order against P5 on 100 paired texts. Repeat the matched timing control on Qwen. Measure correct lines, shared-line correctness and new recall errors by lag and deadline.", cost: "Approximately 2 additional GPU-hours across Falcon and Qwen, plus CPU analysis of saved schedules and outputs, alongside the existing runs.", decide: "If gradual timing gains at least 1.9 points with paired 95% interval above zero and improves shared-line correctness on both models, develop the scheduling theory and packed implementation. If grouping retains the gain, prioritize the K/V split and depth rule, testing individual ranking with within-role permutations. If neither transfers, restrict the content claim to Qwen and investigate the architecture-specific failure before expanding answer grids."}
blockers:
  - {claim: "Step 398's frozen F5 versus P5 comparison cannot independently attribute a gain to gradual timing because it also changes the K/V allocation and reduction depths.", evidence: "code/mk398.py:3–9 and code/sol322c.py:22–38. Saved an398_F5.json has 64 reductions to two bits by token 5580 while an398_P5.json still holds every unit at three bits. Both reach 11596.", fix: "Keep all existing arms. Add the grouped F5-order control at P5's two deadlines or restrict the causal claim to the combined gradual mixed-precision policy."}
```