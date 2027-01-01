# Research review 0101-0945 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 01-01 09:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 0101-0945 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>] --blocker B1="<done: how it was resolved | what will be done: it is owed until then>"` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: Step 398's frozen F5 versus P5 comparison cannot independently attribute a gain to gradual timing because it also changes the K/V allocation and reduction depths.
- evidence: code/mk398.py:3–9 and code/sol322c.py:22–38. Saved an398_F5.json has 64 reductions to two bits by token 5580 while an398_P5.json still holds every unit at three bits. Both reach 11596.
- fix: Keep all existing arms. Add the grouped F5-order control at P5's two deadlines or restrict the causal claim to the combined gradual mixed-precision policy.

## D1 (direction)
- next: Complete steps 396–398 and add a grouped version of F5's exact KV reduction order on Falcon-H1R and Qwen. Establish how much content is preserved by delaying the same reductions, then model the accumulated cost of compressing early.
- why: Gradual KV compression is the strongest demonstrated content gain. The current evidence for learned rankings and state coding is dominated by finishing effects or fixed-text KL that can reverse the answer ranking.
- evidence: E-0194 r5144 and read393_50.txt: +2.52 [1.19, 3.82] correct lines, +3.43 [2.07, 4.82] on shared lines, 234 fewer recall slips. r5132: KV ranking -0.28 and falling state +0.14 on counters. r5148 corrected Falcon reference 44.0%. an398_F5.json and an398_P5.json: same reach 11596, different timing and width distributions.
- test: Execute F5's first 176 reductions at token 2636 and remaining 176 at 5708, preserving conversion order and checking the ledger. Compare F5 against this grouped order and the grouped order against P5 on 100 paired texts. Repeat the matched timing control on Qwen. Measure correct lines, shared-line correctness and new recall errors by lag and deadline.; cost: Approximately 2 additional GPU-hours across Falcon and Qwen, plus CPU analysis of saved schedules and outputs, alongside the existing runs.
- decide: If gradual timing gains at least 1.9 points with paired 95% interval above zero and improves shared-line correctness on both models, develop the scheduling theory and packed implementation. If grouping retains the gain, prioritize the K/V split and depth rule, testing individual ranking with within-role permutations. If neither transfers, restrict the content claim to Qwen and investigate the architecture-specific failure before expanding answer grids.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Make the next six hours about why gradual KV compression preserves content, and whether that mechanism transfers to Falcon-H1R.** Continue steps 396–398, but add a control to step 398 before interpreting its result.

The strongest discovery of this window is that the joint method can preserve information even with the published state quantizer and a fixed state allocation. On Qwen, lowering KV precision gradually recovered **2.52 percentage points of correct counter lines**, including 3.43 points on lines both methods wrote. Neither the proposed KV ranking nor the dynamic state allocation has independently demonstrated a comparable content gain.

That changes the research question. How much does the best existing approach lose by compressing a large part of the cache earlier than necessary? Can a simple scheduling principle recover that loss across architectures? Only then ask how much an intelligent ranking adds.

This gives the project a plausible general contribution to dynamic allocation, a mechanism that can be modeled mathematically, and a way to distinguish it from the published progressive quantization method.

#### What changed in six hours

The user's priorities remain an efficient joint score and search, an effective dynamic state quantizer, and generality across hybrid architectures. The most important qualification comes from December 29:

> "망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고"

The user allows forgetting as a mechanism if its benefit generalizes to long-output tasks. Finishing puzzles sooner alone is insufficient. The January 1 instruction also rules out further measurements of the fixed GGA+PW plus fixed KV split. The following recommendation respects both constraints (`process/goal_sources.md`, December 29 through January 1; `CHARTER.md` §1.1; `RESEARCH.md`, Queue).

#### The allocation result became substantially clearer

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

#### The state quantizer and state score lost their strongest positive evidence

The previous review's rounding direction received a meaningful test.

- On Falcon-H1R, the proposed state head order under uniform stochastic rounding reduced fixed-text KL to 0.835 [0.772, 0.963] of the published order at matched widths. The subsequent coupled puzzle pilot gave only +0.5 points [−5.0, 6.0] over 109 puzzles and two draws. The coupling check passed. The answer comparison remains underpowered (r4925, r4985).
- On Qwen, nearest rounding beat stochastic rounding at every held width under both write frequencies. The stored-error predictor got nine of eleven decided comparisons right where always choosing nearest got eleven. The subsequent stalled-entry and gated stochastic rules also failed (r4947, r5073, r5149).
- The proposed complete state codec gained only +0.44 [−2.31, 3.12] pooled on the main tasks against the rivals' plain code. Removing it was justified (r4976).
- Most importantly, the published state order produced **1.70 times the fixed-text KL** of the proposed order on long Qwen texts while initially winning the answer comparison. Changing the write frequency did not reverse that discrepancy (r5109).

The last result should govern future experiments. Whole-output KL remains useful for detecting numerical damage, but it is an unreliable objective for choosing a long-generation allocation.

The full previous rounding proposal was not completed. In particular, I found no decisive exact-scale stochastic comparison or complete cross-model contest against the published decay mask. The evidence makes those low-priority omissions. They would explain rounding behavior without yet establishing a useful dynamic quantizer. Contribution 2 remains open.

#### Why this is the right problem now

Three days ago, the project already had evidence that preserving old information and finishing a task can pull in opposite directions.

On December 29, forcing forgetting reduced correct counter lines from 70.6% to 49.5%. Lowering KV from four to two bits gave 46.5%, with 7.8 additional recall errors per hundred accesses more than 32 lines apart (r3570, r3572). This supplied a mechanism and a diagnostic.

On December 30, steps 294 and 298b tried 81 alternative real-queue orders without finding a 3% KL improvement over the existing order (`log.md`, 11:46, r3844–r3851). The search then had little remaining room under its chosen objective.

On December 31, the prompt fidelity repair changed the static result by 7.5 points, entirely through finishing. The requested baseline rebuilds subsequently corrected the state codec and added PM-KVQ sensitivity and integer programming where feasible. Those repairs were essential. The rebuilt .60 and .70 results leave substantially less evidence for a general lead than the tight .50 headline suggests (`RESEARCH.md`, Compare against; r4463, r4464, r4939, r5000, r5088, r5090, r5126, r5128).

The limiting factor is now **how the project chooses the quantity to optimize and separates its causes**. There have been plenty of ideas. Several were tested against an objective that rewards behavior the user explicitly questioned. The strongest direct content evidence appeared when the project finally separated scheduling from state allocation and driver behavior.

One change would improve the research loop. For every proposed allocation score, require a comparison on generated content with the same state bytes, KV cut times and reach, alongside the answer and KL measurements. For a proposed scheduling rule, hold the order fixed and vary the times. Put those controls in the experiment specification before queueing the large answer grid.

#### The cheapest decisive experiment

#### 1. Complete the existing Falcon comparison with one additional schedule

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

#### 2. Turn a positive timing result into a stronger idea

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

#### Alternatives and the next decision

**Continuing steps 396 and 397 is worthwhile.** Partner p190 correctly identified an overlooked explanation for the puzzle result. At 32 reductions, the proposed order has already applied 25–26 value reductions and reached two bits five or six times. The comparison order is much more balanced. Step 397 preserves those counts while permuting heads, an appropriate test of individual head ranking. The earlier step 273 had already found permutation losses on the shorter counter recipe (`partner/p190.md`, `grade273.txt`, `code/mk397.py`).

I would let those jobs finish and keep their frozen readings. Even a positive answer result needs the content check. The cheapest additional observation is to apply the same within-key and within-value permutation to the current 720-line counter schedule at .50, keeping all event times and widths. That tests whether the older result transfers to the present method without another 8K and 16K grid.

**The strongest unmeasured alternative is a simple schedule that protects keys and concentrates reductions on a few values.** If the grouped F5 order retains most of the content gain and the within-role permutation costs little, a compact rule governing the K/V split and width distribution becomes more promising than a learned individual-head ranking. If gradual timing wins while permutations have little effect, concentrate on the scheduling theorem and efficient implementation. If both matter, their incremental effects supply a clean case for the score and search contribution.

Returning immediately to state rounding is less attractive. Falcon's favorable KL result deserves preservation, but r4985 estimates approximately ten coupled draws per puzzle to resolve three points. The project just demonstrated that KL can select the wrong state order. Buying that large replication before the cheaper cross-architecture content experiment would slow learning.

#### Research speed and use of evidence

Two delays are worth correcting at their source.

**Task gates need a parser validation step.** Falcon's usable counter result was on file from December 31 at 05:14 until January 1 at 09:03, almost 28 hours. The original exclusion restricted the search for a second hybrid and prompted further task gates. The existing text was sufficient to discover the problem. The 60% criterion also lacked a corresponding Qwen reference. Add a mandatory gate report containing decoded examples, unmatched-line counts, a manually checked sample and the primary model's reference score. The new reader is a good repair. I cannot attribute a precise number of wasted GPU-hours to the delay.

**Repeat controls need to follow known sources of variation.** The previous review's correction-free arm still retained two codec differences, caught by p180. Step 391's fixed-state comparison still differed at initialization, caught by p189 and repaired by step 393. P190 then identified the KV composition difference. These are manifestations of the same problem. Generate a comparison table from the actual saved schedules and codec settings before launch, listing everything that differs between arms. This would have exposed the remaining step 398 attribution problem as well.

The GPU record shows genuine improvement. The latest `gpu_use.txt` gives 174.4 sampled gs14 card-hours at 79% utilization and 21.1 Slurm card-hours at 93%. The preceding review reported 68% and 90%. Estimated unused capacity fell from 55.3 to 37.8 card-hours across the respective 24-hour samples. These are overlapping sampling windows, and the latest sample misses 440 E-0194 runs. They cannot establish six-hour recoverable losses.

The engineering work was productive. Step 381 reduced conversion time from 155 to 31.9 milliseconds per event and improved step throughput by 18.5%, with parity (r5069). In r5118, state conversions consumed only 80 of 2,022 seconds. The remaining dispatch overhead is worth addressing in the bounded engineering effort the user requested. It is unlikely to explain the main research delay. At 09:05 all eight local cards were occupied and the Falcon rivals had gone to Slurm.

One deployment issue remains material. `code/eng323.py:5–6` states that Falcon reserves its widest slots, approximately twice the .50 ledger amount. The proposed comparison is valid as a scheduling diagnostic. It cannot establish acceptance at equal measured peak memory. Keep the packed-pool work moving alongside it, and eventually report measured peak bytes, conversion operations and generation throughput for every finalist.

I found no other consequential missed record that changes the immediate direction.

**The best outcome by the next review is a direct answer to whether delaying the same KV reductions preserves content on two hybrid families, together with a measured estimate of what individual head ranking and state reduction add.** That would turn the current collection of positive and negative results into a research direction with a specific mechanism and a credible next method.

## D2 (direction)
- next: Let running Qwen KV-order controls (steps 396, 397) finish without launching new Qwen score or rounding ablations, then extend step 398 on Falcon-H1R-7B counters (.50) beyond F5 and G2 to include our stored-path head score (SP) and published stochastic rounding (SS) alongside the best rival.
- why: Fine state/KV scoring and state quantization have hit a structural ceiling on Qwen3.5-4B (state is only 10-22% of .50 memory; main-task KV-order gains are 100% ending sooner; Contribution 2 is empty after step 394), whereas fixing the counter parser bug (r5148) just reopened state-heavy Falcon-H1R-7B (44.0% uncompressed) where coupled allocation (0.215-0.298 KL), stored-path head scoring (0.709/0.835 KL), and stochastic rounding (0.534 KL) all have large measured signals.
- evidence: E-0194/log.md: r5085 (Op-Og -3.75 [-6.6,-0.9]), r5109 (KL 1.70-2.20x opposite), r5120 (rate one-sided), r5132/r5144 (read393_50.txt: Oa-Od +2.52 [1.19,3.82], Og-Ob -0.28), p190.md (+26/+26 puzzle endings, +1/304 both ended), r5149 (step 394 KILL 1.21-43.7x), r5148/read392b.txt (H1R 44.0% right, 93.5% written), r4721/r4925 (H1R SS/SP 0.534, DS/CS 0.835), mk398.py.
- test: Read r5170-r5173 (P4/P5/P6/P8 room on 100 H1R counter texts at .50). If uncompressed (44.0%) - best rival >= 3.0 points, run F5 (fixed @5, one-at-a-time KV), G2 (coupled queue, GGA order, nearest), SP (coupled queue, stored-path order, nearest), and SS (G2 with stochastic rounding) on the same 100 texts; if SS - G2 >= 2.0 (CI > 0), also run P_best under SS.; cost: ~4-5 GPU-h on Slurm L40S after r5170-r5173 finish (steps 396/397 already running on gs14).
- decide: if G2 or SP beats best rival and F5 by >= 1.9 lines (CI > 0, common lines > 0, surviving SS if SS wins) then adopt cross-hybrid coupled allocation (and SP if SP > G2), move to physical peak memory + tok/s + owed 43/52 pairing + one published long-output state-tracking task; otherwise close finer scoring and Contribution 2, frame Contribution 1 around just-in-time single-unit lowering, finish D1 physical-memory acceptance, and ask the user about the uncompressed W4 ceiling row and .50 floor.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let the already-running Qwen KV-order controls (`steps 396, 397`, `r5156–r5169`) finish, then make the Falcon-H1R-7B counters benchmark (`step 398`, `r5170–r5173`) the decisive pivot for the next six hours—extending `step 398` to include both our stored-path head score (`SP`) and published stochastic rounding (`SS`) alongside `F5` and `G2`.** Stop further Qwen3.5-4B score or state-rounding ablations.

#### Why this is the strongest direction now

1. **Every fine-grained scoring and state-codec lever has hit a structural wall on Qwen3.5-4B.**
   - Over the last six hours, clean ablations retired our state-head price (`Op - Og = -3.75 [-6.6, -0.9]` at 8K+16K `.50`, `r5085`; `-1.1 [-3.8, 1.6]` across 4K/8K/16K, `pool384.txt`; `+0.15 / +0.13` on counters, `r5112–r5113`), showed the state/KV exchange rate is one-sided (`+2.4 [-0.9, 5.5]` for `KV × 0.25`, `+4.5 [1.4, 7.6]` for `KV × 4`, `r5120`), and killed stalled-entry stochastic rounding (`1.21–43.7×` nearest KL, `r5149`), leaving **Contribution 2 empty** on Qwen (`X - Op = +0.44 [-2.31, 3.12]` in answers, `r4976`).
   - On Qwen3.5-4B at 8K `.50`, the recurrent state is only **22% of memory at the start and 10% at the end** ([facts31.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/facts31.md)), and at `.60` our method (`Og`) has **no lead over PM-KVQ@5** at any length (`+0.8, +1.0, +4.8`, all CIs include 0, `r5116, r5126, r5128`).
   - What *does* earn content on Qwen counters is **cutting KV one unit at a time only when needed** (`Oa - Od = +2.52 [1.19, 3.82]`, common lines `+3.43 [2.07, 4.82]`, fewer recall slips `-0.55 [-0.90, -0.18]`, `r5144`, [read393_50.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read393_50.txt)). Meanwhile, the KV-order gain on Qwen puzzles (`Og - Ob = +3.50 [0.7, 6.4]`, [pool391.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/pool391.txt)) is **100% ending sooner** (`+26 right / +26 ended` puzzles, `+1/304` when both end; `-3/121` on maths, [p190.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p190.md)), with zero content gain on counters (`-0.28 [-1.64, 1.13]` at `.50`, `+0.82 [-0.15, 1.82]` at `.60`, `r5132, r5153`). Per the user's rule (`12-29 15:1x`, [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md)), ending sooner cannot be credited to allocation.

2. **Falcon-H1R-7B counters just reopened the one place where state allocation and state coding have large measured leverage.**
   - At 09:03 (`r5148` corrected, [read392b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read392b.txt)), fixing a regex mismatch (`Step 12. K:` vs `12. K:`) revealed that uncompressed Falcon-H1R-7B actually achieves **44.0% right (93.5% written)** on 20 counters (comparable to Qwen's `53.9%`), reversing its false exclusion since 12-31.
   - Unlike Qwen, Falcon-H1R-7B (44 Mamba-2 + 44 attention layers) is state-heavy and has massive measured KL signals for **all three** mechanisms: coupled queue vs PM-KVQ (`0.215–0.298`, `r4721`), stored-path head score vs GGA+PW (`0.709` nearest, `0.835 [0.772, 0.963]` under stochastic rounding, `r4925`), and stochastic vs nearest rounding (`0.534 [0.482, 0.591]`, `r4721`). Previously, H1R only had noisy puzzles with no headroom (`+0.5 [-5.0, 6.0]`, `r4985`).

3. **Why `mk398.py` as written is too narrow—and how to make it decisive cheaply:**
   - [mk398.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk398.py) currently queues `P4, P5, P6, P8` (`r5170–r5173`) under **nearest** rounding (`once in 9`), and plans to follow with `F5` and `G2` (GGA head order) under nearest only.
   - That leaves two decisive questions unanswered in the same pass: (a) does **our stored-path head score (`SP`)** beat GGA's (`G2`) on H1R content? and (b) does **published stochastic rounding (`SS`)** actually improve H1R content (and if so, does our queue still beat the best rival when the rival also gets `SS`)?

#### Cheapest decisive test (~4–5 GPU-h on Slurm L40S after `r5170–r5173` finish)

1. **Read `steps 396 & 397` (`r5156–r5169`)** as they finish on gs14. Do **not** launch new Qwen KV-score runs even if `Og` beats `Ow` and `Oy`; inspect saved puzzle outputs first to see if any content error (misread clue/cell) drives the extra endings.
2. **Read `step 398` room (`r5170–r5173`, `P4, P5, P6, P8` on H1R counters `.50`).**
3. **If `uncompressed (44.0%) - best(P4..P8) >= 3.0` points**, run 4 arms (~4 GPU-h) on the same 100 H1R counter texts (`eng323.py`, once-in-9):
   - `F5` (fixed `@5` state, KV one-at-a-time) vs `P5` — tests cross-hybrid transfer of one-at-a-time KV cutting;
   - `G2` (coupled queue, GGA head order, nearest) vs best rival — tests coupled state+KV lowering on content;
   - `SP` (coupled queue, stored-path head order, nearest) vs `G2` — tests whether our head score earns content on a state-heavy hybrid;
   - `SS` (`G2` with published stochastic rounding) vs `G2` — tests whether H1R's `0.534×` KL gain reaches content. (If `SS - G2 >= 2.0` lines with CI > 0, add `P_best` under `SS`, ~1 GPU-h, before crediting any allocation lead.)

#### What each outcome changes

- **If `G2` or `SP` beats `best(P4..P8)` and `F5` by `>= 1.9` lines (CI > 0, including common lines, surviving `SS` if `SS` wins):** We have a **general, cross-hybrid content win** for coupled dynamic state+KV allocation (and, if `SP > G2`, for our stored-path score). Next: measure **equal physical peak memory** and **tok/s** (`D1`/`D3`), resolve PM-KVQ's public-code vs paper pairing (`owed 43, 52`), and gate one published long-output state-tracking task so content claims do not rest on synthetic counters alone.
- **If only `F5 > P5` holds (one-at-a-time KV wins, falling state and `SP` add nothing on content) or room `< 3` points:** **Close the search for finer state/KV scoring.** Honestly frame Contribution 1 as **just-in-time single-unit gradual KV+state lowering** (reach at `.50` + one-at-a-time KV content), report Contribution 2 as closed/published-codec-sufficient, and spend the remaining budget (~150 GPU-h of 1,700 h) on **D1 acceptance** (physical peak memory, `owed 43/52` pairing audit, and a clear report to the user on the `.60` ceiling and Contribution 2 status).

#### Comparison with continuing and the strongest unmeasured alternative

- **Vs. continuing the current course:** Continuing runs `396`, `397`, and `398` (`P4..P8` → `F5`, `G2` under nearest only). Adding `SP` and `SS` (~2 GPU-h) prevents both missing a real H1R head-score win and crediting `G2` against a nearest-handicapped rival.
- **Strongest unmeasured alternative — Uncompressed W4 reference row on Qwen 4K/8K/16K main tasks:** Held on question 2 to the user since 12-28 ([facts31.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/facts31.md), [RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md)). Right now we do not know whether the ~33% misses at 8K/16K `.60` (where no arm hits full memory) are compression loss or the uncompressed W4 model's own ceiling (`room50.py` only compared `.50` against `.60`).
  - *Cheapest observation that could change this recommendation:* One uncompressed W4 run at 8K (200 items × 2 seeds, ~1.5 GPU-h), **only after the user answers question 2**. If uncompressed W4 is ~68–70%, `.60` has zero room and closes forever; if it is ~85%+, `.60` holds a large unaddressed compression loss that would immediately supersede H1R counters.

---

#### Progress

#### Last six hours (03:45 → 09:45) and what the `0101-0345` choice established

The `0101-0345` choice (pool `step 383`, run crossover `385` and plain-code KL `387`) was executed cleanly and triggered a rapid chain of decisive ablations:

| Line | Runs / Files | What it established | What stays open |
|---|---|---|---|
| **State-head score (`steps 383, 385, 387, 388`)** | `r5083–r5086`, `r5101–r5104`, `r5109–r5113` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L8070-L8140)) | **Retired our head price on Qwen:** `Op - Og = -3.75 [-6.6, -0.9]` at 8K+16K `.50` (`-1.1 [-3.8, 1.6]` with 4K; `+0.15/+0.13` counters). Neither plan difference carried the gap alone (`385`). Plain-code KL ranked `Og` `1.70–2.20×` *worse* than `Op` (`387`), invalidating KL as a standalone answer proxy. | Whether `SP` earns content on state-heavy Falcon-H1R (`step 398`). |
| **Exchange rate & full `Og` table (`steps 384, 386, 389, 390`)** | `r5105–r5108`, `r5114–r5129` | Exchange rate is **one-sided** (`Og - Oq = +2.4 [-0.9, 5.5]`, `Og - Oh = +4.5 [1.4, 7.6]`; counters flat, second-half hazard `0.88 [0.80, 0.98]` vs `Oh`). `Og` beats all 4 PM-KVQ forms at `.50` across 4K/8K/16K, and beats **none** of the `@5` forms at `.60` or `.70`. | Physical peak memory; PM-KVQ public-code pairing (`owed 43, 52`); uncompressed W4 ceiling. |
| **Decomposing the `.50` win (`steps 391, 393, 395–397`)** | `r5132–r5169` ([pool391.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/pool391.txt), [read393_50.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read393_50.txt), [p190.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p190.md)) | **Content (counters `.50`):** One-unit-at-a-time KV cutting explains nearly the whole gain (`Oa - Od = +2.52 [1.19, 3.82]`, slips `-0.55 [-0.90, -0.18]`); KV order (`-0.28`) and falling state (`+0.14`) add no content. **Main tasks:** `Og - Ob = +3.50 [0.7, 6.4]` (`.50`) and `+3.50 [0.0, 7.2]` (`8K .60`), **100% via ending sooner** on puzzles. | `steps 396, 397` (`Ow` sensitivity queue, `Oy` permuted KV heads) still running. |
| **Contribution 2 (`step 394`)** | `r5149–r5152` | **Killed** stalled-entry stochastic rounding (published `2612.29580` App. E and `(1-a)/2` threshold) on Qwen (`1.21–43.7×` nearest KL). Nearest+PW stays best on Qwen. | Whether stochastic rounding moves content on H1R (`step 398`). |
| **Second hybrid (`steps 392, 398`)** | `r5147–r5148`, `r5170–r5173` ([read392b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read392b.txt)) | Nemotron failed counters (`6–10%`, out). H1R parser bug fixed: uncompressed `44.0%` right (`93.5%` written), reopening H1R for content answers (`step 398` running). | `step 398` room and method arms. |

#### Three-day context (12-29 → 01-01) and root cause of the stall

From 12-29 to 12-31, the project built the coupled queue, exhausted head-order and surrogate search on Qwen, audited and rebuilt faithful baselines (`steps 355–368`), and discovered the Mamba-2 recursive rounding mechanism (`steps 345, 360, 363`). Yet by 01-01 morning, almost every proposed component of Contribution 1 (head score, exact exchange rate) and Contribution 2 (dither, RSR, write correction, once-in-9, rounding predictor, stalled-entry SR) had been retired or failed to move answers on Qwen.

**Root cause:** The project tried to separate fine state/KV scoring and state quantization on **one model (Qwen3.5-4B) where state is only 10–22% of `.50` memory and the main tasks collapse into a binary ending/reach readout**, while the one state-heavy hybrid with large KL signals (Falcon-H1R-7B) was locked out of the content benchmark by a parser mismatch since 12-31.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Line-format regex bug falsely excluded Falcon-H1R-7B from counters since 12-31 (`r5148`, [read392b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read392b.txt)):**
   - H1R wrote `Step 12. K: 3 + 4 = 7` instead of `12. K:`, causing the parser to drop 81–87% of lines and report `9.6%` (actually `44.0%`). This delayed cross-hybrid content testing by >24 hours and kept work trapped on Qwen.
   - *Why it could happen:* Task gates checked only aggregate `% right` without asserting a minimum parsed-line fraction or inspecting raw outputs on failure.
   - *One change:* Make every gate fail-open to a raw-output dump (2 texts) whenever `parsed_lines < 0.5 * expected_lines`, before any model is excluded.

2. **Hand-written summaries drifted from `results.jsonl` (`facts376.md` in `i28`; `facts31.md` in `i31`):**
   - `facts376.md` omitted step 305's loss of once-in-9 (`r4075, r3913, r3918`); `facts31.md` wrote that uncompressed counters were `+1.5–2` lines above `Og` (true for `G` once-in-9, false for every-write `Og`, which is `8.3` lines below `53.9`).
   - *Why it could happen:* `facts*.md` is compiled manually from memory/notes instead of generated from `results.jsonl` filtered by `(arm, codec, write_rule)`.
   - *One change:* Generate the numeric summary block of `facts*.md` directly from `results.jsonl` with explicit `(codec, write_rule)` columns.

3. **GPU time lost, disk-full launch refusals, and low-priority `.70` runs ([gpu_use.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/review/0101-0945/gemini/gpu_use.txt), [gpu_loss.json](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/gpu_loss.json)):**
   - **Utilization improved** after `step 381` (`cut381.py`, `r5069`: state cuts `155 → 31.9 ms/event`, busy `72.5 → 82.6%`): gs14 rose to **79% mean utilization** across `174.4` card-hours (`36.4` card-hours lost, down from `53.7`), and Slurm held **93%** across `21.1` card-hours (`1.4` lost). Remaining `k371c.sh` loss (`7.0/38.2` h, `82%`) is Python step-launch overhead (`~10–15%`), not worth blocking research on.
   - **Disk-full refusals hit twice** (`02:30` gs14 `/SSD < 20 GB` rejecting `r5017–r5029`; `07:43` `/data-store1` at `38 GB` delaying `step 392`). *One change:* Auto-prune `/SSD` files whose `md5` matches `/data-store1` in the launcher whenever free space `< 30 GB`.
   - **Avoidable spec/fill waste (~12–15 GPU-h):** `r5130, r5134, r5136, r5137` (`step 391` `Oa`) crashed on the `token >= 256` table check and re-ran as `Oc`; `4K/8K .70` (`r5007–r5016, r5090–r5099`) ran with retired `Op` and paper-pairing PM-KVQ (`owed 43/52` open) on a flat cell. *One change:* Run a 1-second spec invariant check in `mk*.py` before queuing, and hold low-priority `.70/.80` fills whenever a higher-priority mechanism or cross-hybrid test is ready.

---

#### Material Uncertainties

- **`steps 396 & 397` (`r5156–r5169`)** are unread; we do not yet know whether Qwen's puzzle-ending gain (`Og - Ob = +3.50`) survives new seeds, PM-KVQ sensitivity order (`Ow`), or within-K/V permutation (`Oy`).
- **`step 398` (`r5170–r5173`)** is unread; we do not yet know whether `P4–P8` lose `>= 3` points to uncompressed H1R (`44.0%`) on counters `.50`, nor whether `F5`, `G2`, `SP`, or `SS` improve content there.
- **Uncompressed W4 accuracy on Qwen 4K/8K/16K** is unmeasured (waiting on user question 2), leaving the `.60` headroom unknown.
- **PM-KVQ public-code vs paper pairing (`owed 43, 52`)** changes all 8K/16K `.60` and `.70` rival plans and remains unmeasured; **physical peak memory** (`D1`/`D3`) remains ledger-only for `Og` and all non-Qwen hybrids.
- **Budget:** E-0194 was raised to `1,700` GPU-h (`01-01 01:13`), leaving roughly ~150 GPU-h for closing D1 acceptance and cross-hybrid validation.

## D3 (direction)
- next: Let steps 396, 397, 398 finish; start no new Qwen main-task arm for a price, order or rate. Size the loss by part first: a CPU reading of r996 for the main-task ceiling at .60, and on counters (.50, .60; Qwen, then Falcon-H1R) the method against its KV cuts with the state held at 8 bit, its state cuts with KV held at 4 bit, and the state coded once in 9 writes at the same widths.
- why: Every fine part tested in three days returned nothing or an ending effect, because main tasks score ending (ended texts 95-100 % right, room inside reach 0-2 points against a bar of 3) and KL orders plans against answers. Counters measure content, show 7-8 lines lost to the uncompressed model, and that loss has never been split by part; idea authors were told it was 1.5-2.
- evidence: E-0194 log.md: r5085, r5120 (head price, rate); r5142, r5132, r5153, p190 (KV price +3.5 [0.7, 6.4], all ending, counters -0.28, +0.82); r5109 (KL 1.70 against answers); r4976 room50; r3917 (nothing lowered 53.1), 07:06 (uncompressed 53.9 vs 45.6 / 47.0); r4928 (PM-KVQ on 8-bit state 46.4 at .60; our state code +2.53 [0.90, 4.23]); r5144 (one at a time +2.52 [1.19, 3.82]); r996; ideas/i31/claude/facts.md item 3
- test: Counters, 100 texts a cap: lines right, lines both wrote and first-corruption hazard for the three diagnostic arms against the method; beside it, share of r996's second-seed texts ending inside each class's target length against the method's .60 rows; cost: CPU minutes for r996; about 5 GPU-h on Qwen (6 runs of 0.5-0.8 h), about the same on H1R after step 398's room line (reviewer's estimate)
- decide: if the state part is >= 1.9 lines above 0 and once-in-9 returns as much, then reopen contribution 2 on content, with its cost in puzzle endings told beside; if KV carries it, then allocation at head unit has at most about 2.6 lines and the user is asked about the 2-bit KV code or token position with these sizes; if r996 shows the uncompressed model ending clearly more texts than the method at .60, ask for the nothing-lowered row; otherwise close Qwen main tasks for method work and move the score tests to H1R

### D3: the reviewer's whole analysis (read it all before choosing)

#### Research review, 01-01 09:45 (blind reviewer: claude)

#### Recommendation

**Stop testing finer parts of the decision rule on Qwen's maths and puzzle cells. First measure where the loss is, part by part, on the one readout that measures content: the counters task.**

Let steps 396, 397 and 398 finish, since they are already on cards. Start no new Qwen main-task arm for a price, order or rate until the two observations below are in.

**Why.** In three days every fine part was tested in answers and returned nothing, "open", or "by ending":

- Our head price adds nothing (r5085, r5120).
- The exact exchange rate between state and KV is one-sided only (r5120).
- The rounding variants lose to nearest on Qwen (r4947, r5149).
- The KV price gives +3.5 [0.7, 6.4], all from texts that end, and nothing on counters (r5142, r5132, r5153).

The instrument explains this better than the ideas do:

- **Main tasks measure ending.** Ended texts are 95 to 100 % right in every arm. Inside the rival's reach, arms with a fifth more memory are not better (`room50.py`, r4976), and 400 rows detect about 4 to 6 points against a bar of 3.
- **KL on given texts orders plans against the answers** (r5109: 1.70 the wrong way).
- **Counters do measure content, and the room there is large.** Uncompressed is 53.9, nothing lowered is 53.1 (r3917), and the method is 45.6 at .50 and 47.0 at .60. That is 7 to 8 lines lost, against a bar of 1.9 and intervals of about ±1 for 0.5 to 0.8 GPU-h an arm.
- **That loss has never been split by part for the present method.** Round i31's authors were told the room was "1.5 to 2 lines" (`ideas/i31/claude/facts.md` item 3; corrected in the log at 07:06, after the answers were in).

**Two hints on file about where the 8 lines go:**

- **KV lowering alone may make most of it.** PM-KVQ on an untouched 8-bit state scores 46.4 at .60 (r4928), against 53.1 with nothing lowered. That arm cuts all units at once, so the figure is confounded.
- **The state code is the only part that ever showed content.** Our whole state code over the plain one gave +2.53 [0.90, 4.23] lines at .60 (r4928). The once-in-9 arm stood at 50.9 against 47.0, though those arms are not matched. Contribution 2 was then closed on main-task ending (step 376) and on held-width KL (step 394), the two readouts that cannot see content.

**Cheapest decisive test (about 5 GPU-h, plus one CPU reading).**

1. **CPU, free.** From r996's saved outputs (uncompressed, 2 seeds), class items by one seed and read the other. What share ends inside each class's target length, against the method's 66.8 at .60? This bounds the main-task ceiling without a new row; the uncompressed W4 row itself has waited on the user since 12-28.
2. **Counters, Qwen, .50 and .60, 100 texts.** Run the method against three diagnostic arms, reading lines right, lines both wrote, and first-corruption hazard:
   - its KV cuts with the state held at 8 bit;
   - its state cuts with KV held at 4 bit;
   - the method with the state coded once in 9 writes, at the same widths.
   
   The first two exceed the cap on purpose: they are ideal replacements, not rivals.
3. **The same split on Falcon-H1R**, once step 398's room line is read.

**What each outcome changes.**

- **The state part is 1.9 lines or more and once-in-9 returns as much:** contribution 2 reopens, judged on content, with its cost in puzzle endings (r3918: −10.1 on puzzles) told beside it.
- **KV carries it:** at the allowed unit the order is worth at most about 2.6 lines (shuffled KV units, facts item 4). The rest is the 2-bit KV code or token position, both barred by the user, so they get a sized question instead of more arms.
- **r996 shows the uncompressed model ends clearly more texts than the method at .60:** the main tasks have room there. It comes from the start codes or the cuts, and the nothing-lowered row separates them.
- **r996 shows no such gap:** Qwen's main tasks are closed for method work, and the effort moves to H1R.

**Against continuing.** Steps 396 and 397 can confirm a 3-point ending effect on puzzles. By the researcher's own reading (p190, point 2), that is told as finishing and credits nothing without content evidence, which the counters deny at both caps.

**Strongest unmeasured alternative.** A second hybrid where the state is a larger share of memory. Step 398's room line on H1R counters is the cheapest observation and is already running.

#### Progress

**Six hours.**

- The method became simpler and more honest: one queue, GGA+PW's published head cost, plain code.
- The table is complete at .50 and .60 (r5128): it leads every PM-KVQ form at .50 and has no lead over the 5-bit form at .60 or .70.
- On counters, cutting KV one unit at a time is worth +2.52 [1.19, 3.82] lines (r5144), the one content gain shown for allocation.
- Rounding is closed on Qwen (r5149).
- H1R was put back after a reader fault (r5148 corrected at 09:03).

**Three days.** The queue, the order search, once-in-9, the stored-path price and the rounding rule each produced a KL gain and no answers.

**The last review's chosen test** (the correction-free arm, then the rounding grid) settled that the counters lead is the schedule, not the code or the head score. It left the size and place of the remaining loss unmeasured.

**Root cause.** Tests are run on readouts that cannot show the thing tested, and the ceiling is not measured before the part is built.

#### Records missed, work bought twice, GPU time

- **A gap dissected before it was replicated.** Step 385's crossover (about 3 GPU-h) took apart a 6.2-point gap that stood on one pair of draws. The redraw gave 59.0 against 62.0, and the pooled loss became −1.1 [−3.8, 1.6]. It could happen because the 03:57 choice acted on one cell of a pooled rule. One change: a fresh draw before any cause arm.
- **Facts sheets written from memory.** The i31 sheet understated the counter room (1.5 to 2, not 7 to 8), and `facts376.md` missed step 305. One change: build each facts line from `results.jsonl` by arm.
- **H1R out for about 30 hours** because a gate reading "not written" was not checked against one text. The researcher has already recorded that lesson.
- **Launches refused twice by a full disk** (02:30 and 07:43 to 08:01). One change: a free-space preflight in the launcher.
- **`gpu_use.txt`:** 36.4 of 174.4 gs14 card-hours lost in 24 h. The largest item, `k371c.sh` (7.0), was repaired by step 381.

#### Uncertainties

- I did not check that r996's items cover the present classes; it also used 16-bit weights and the old prompt.
- The 46.4 figure mixes KV lowering with all-at-once cutting.
- Counters are the project's own diagnostic, one sample an arm.
- About 210 GPU-h were left at 06:54; at the present rate that is under two days.
- I opened no outside paper and ran no code.

