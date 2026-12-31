## Recommendation

**Finish the current state-storage experiment, then test whether the precision of buffered writes should itself be part of the dynamic allocation.** This is the strongest opportunity for the next six hours.

The project has found a credible score for choosing which recurrent-state heads to compress. On Falcon-H1R, replacing that score with an expensive measurement of individual heads gives almost nothing back. Meanwhile, about two thirds of the prediction error of the entire joint allocation appears to come from storing the state **before any reduction in its nominal eight-bit width**.

That changes where to look for a contribution. The allocation currently decides how many bits the state matrix deserves while leaving the representation of incoming updates largely fixed. If those updates dominate the damage, the allocator is missing an important decision.

There is a relevant published result that makes the next experiment substantially stronger. [PACE, Appendix D, Table 5](https://arxiv.org/pdf/2610.29545) already uses an INT8 update buffer and reports an enormous difference between compressing its two factors. On Qwen3.5-4B, its four-bit key and BF16 value configuration scored 78.2 on IFEval, against 13.9 with the precisions reversed. The authors attribute part of this asymmetry to key normalization. [GGA+PW](https://arxiv.org/pdf/2610.39931) instead stores the recent writes as FP8 vector pairs.

Consequently, switching from FP8 to INT8 is a useful control with published precedent. The more promising contribution is discovering **which parts of an update require protection as the matrix and KV cache lose precision, and whether the stored-path score can make that decision across recurrent architectures.**

## What changed in the last six hours

The previous review's two chosen tests are complete. They produced different answers to two important questions.

| Test | Result | What it establishes |
|---|---|---|
| Corrected Falcon-H1R, 8K, .50, stored-path score versus GGA head allocation | KL ratio .709 [.645, .746], eight of eight texts | The score transfers to Falcon after repairing the model computation. |
| Qwen3.5-4B counters, .50, GGA head order minus stored-path order | +0.41 percentage points [−0.50, 1.32] | The proposed score cannot deliver the targeted 1.5-point advantage here. |
| Falcon, measured individual state-head damage substituted for estimated damage | KL ratios .980 [.915, 1.019] and .999 [.973, 1.017] | More accurate individual measurements offer little demonstrated improvement on these schedules. |
| Falcon, measured individual KV damage | Rank correlations .994–.997 | The existing KV estimates are already very good for isolated cuts. |

Sources are `E-0194/log.md`, r4334, r4340, r4386 and r4383, and the 09:52 decision in `last.md`.

The Falcon repair was consequential. The missing embedding multiplier was restored, agreement reached approximately \(10^{-9}\) KL, the affected estimates were regenerated, and the original answer arms were withdrawn. The earlier explanation involving large gradient errors at ordinary widths was also withdrawn. At six, four and three bits the corrected estimates satisfy the project's magnitude test. Two-bit estimates still have a serious upper-tail problem, particularly for the most expensive heads (r4324–r4335, r4356).

The stronger control in r4361 also separated two sources of the gain. With the same assignment procedure on both sides, the stored-path score improved both the choice of heads and the distribution of widths. Their combined KL ratio was .728 [.664, .770]. This is genuine progress toward the user's first planned contribution.

What remains missing is an answer improvement attributable to that score.

### The answer experiments changed the question

On Falcon-H1R's 109 ZebraLogic puzzles, SP achieved 71.6%, GGA's score inside the same allocation achieved 77.1%, and the strongest tested fixed-state PM-KVQ arm achieved 67.0%. SP minus GGA was −5.5 points [−13.8, 2.8]. On KOR logic, the two scores tied at 53%.

There is a particularly useful explanation for the uncertainty. On **all 109 puzzles**, SP and GGA generated different text before their allocation decisions differed. The median first different token was 1,221, whereas the first different cut was at 5,894. Four uncompressed samples subsequently ranged from 70.6% to 78.9% (r4369, r4377).

These results provide observations of end-to-end performance under sampling. They cannot reliably attribute the observed differences to head selection. The proposed shared-prefix experiment in `owed.jsonl` #33 is the right correction.

The researcher also correctly withdrew the initial explanation that Falcon's weaker fixed-state answers were simply due to running out of memory. All 77 correct uncompressed puzzles fitted within P4's reach. Compression changed what the model wrote, and consequently how long it continued (r4352, 12:52 correction following p171).

On Qwen counters, the result is more favorable for the complete method. At .50 it scored 48.0% against 43.2% for the strongest tested PM-KVQ arm, a simultaneous advantage of 4.9 points [2.2, 7.4]. It retained 3.7 points [1.1, 6.2] on lines both methods wrote (r4404). This is worth preserving. The write procedures differ, and the rival broke format on 48 texts against ten for the proposed method. Attribution to allocation alone and equal measured peak memory remain open.

## Why the storage question is now the strongest one

The new experiments have begun locating the damage that a better score could actually remove.

On Falcon-H1R, r4398 divided the KL of the real 8K gradual schedule into the following contributions.

| Source | Share of total KL |
|---|---:|
| Initial eight-bit state and four-bit KV representation | 70.8% |
| Subsequent state reductions | 16.6% |
| Subsequent KV reductions | 12.1% |
| Interaction in this comparison | 0.5% |

Then r4419 found that the eight-bit state alone accounted for 94.8% [92.1%, 96.7%] of the initial representation's KL. Multiplying the two point estimates gives approximately 67% of total KL.

There are two important qualifications.

First, the eight traces include different kinds of text. On Falcon counters the initial representation accounted for only 7.6% of total KL. Second, Qwen's answer evidence is still inconclusive. The matched-engine comparison in r4413 found an initial storage cost of 1.20 points [−0.72, 3.18]. The additional 100 texts in step 344 are the previously specified final extension.

This is enough evidence to investigate a mechanism. It is insufficient to claim a common answer-level cause across hybrid models.

### The cheapest decisive experiment

Continue r4433–r4440 as specified in `code/mk345.py`. They already compare exact buffered writes, FP8 buffered writes with an exact matrix, INT8 writes, and the complete gradual queue using INT8.

Use the following sequence once they finish.

1. **Identify the source.** Read the exact-write and exact-matrix controls separately. Include the individual task classes and the absolute KL values alongside the pooled ratios. Follow the existing gate of at least a 10% reduction in whole-queue KL with the interval below one.
2. **Test the two update factors separately.** If buffered writes carry substantial damage, replay Falcon with only \(B\) exact and only \(u=\Delta t\,x\) exact. Cross FP8 and INT8 for the two factors at unchanged payload and scale storage. Compare the resulting four combinations on the original gradual schedule. Use the corresponding Qwen implementation, which already treats the factors differently (`code/hy345.py:69–75`, `code/meas317.py:22–29`). Check Nemotron with the same procedure.
3. **Test a decision the allocator can make.** Estimate the effect of each supported representation by replaying its stored error on calibration traces, using the existing SP calculation. Lock the chosen representation before evaluating fresh traces. Its comparator is the best uniform representation, including INT8. Where changing precision changes storage, require a legal exchange with matrix or KV bytes throughout the schedule.
4. **Buy answers only after the realistic queue improves.** On Qwen, use fresh counter texts if step 344 demonstrates relevant room. On Falcon, compare matched, coupled generations with an identical duplicate control. Report the answer effect, format failures, reach, measured peak and decoding speed separately.

The second step is valuable even if uniform INT8 wins easily. It determines whether there is a general allocation problem beyond adopting a published storage remedy. Falcon's grouped \(B\) vectors and per-head \(u\) vectors also make their storage costs different. A fair comparison must account for sharing.

The existing step 345 array is budgeted at 4.8 GPU-hours. Step 341's eight jobs typically occupied about 0.3–0.4 GPU-hours each. A further batched factor comparison on Falcon should be feasible for roughly another 3–5 GPU-hours, followed by smaller transfer tests. These are estimates. The experiment should fit the window with parallel cards.

## What the preceding three days explain

The user's warning on December 28 remains the right standard for evaluating the result.

> "우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"

The project has repeatedly found large advantages over the complete rival system without finding a correspondingly large advantage from its own allocation decisions.

- **December 28.** At N8 .60, one change gained 13.5 points overall while gaining 49.5 on mathematics and losing 16.5 on puzzles. Format failures explained many puzzle losses (r3326).
- **December 29.** The joint method gained 11.1 and 7.7 points over PM-KVQ on the counter task at the two caps (r3594). This established a real problem worth solving, while leaving the source of the gain open.
- **December 30.** The whole-plan predictor and search produced ratios of .998 and 1.004 on fresh calibration data (r3823). Changing how often the matrix was rounded then produced a much larger effect. On 720-line counters, the new write rule gained 3.8 points [2.0, 5.8] over the old method, largely through keeping the output in format (`plan.md`, steps 299–305).
- **December 30–31.** Searching matrix widths and buffer lengths looked excellent on held final plans. Its advantage contracted to a KL ratio of .979 on real gradual 8K trajectories, and the counter gain was only 0.05 points [−0.99, 1.09] (r4042, r4072).
- **December 31.** Accounting for accumulated storage error finally improved head allocation over GGA on Qwen, Nemotron and Falcon. The matched Qwen counter experiment also established a setting where that improvement disappears (r4250, r4252, r4258, r4334, r4351, r4340).

The weakest link has been **choosing the decisions available to the search before establishing which physical source of error matters under actual generation**. Substantial effort went into predicting the best ordering of actions whose collective recoverable effect was uncertain.

The project is now much closer to correcting that. The strongest new idea follows directly from the measured initial-state damage and the published evidence about buffered updates. The project should exploit its ability to measure those effects under a shrinking memory budget, a condition the cited fixed-format comparisons do not resolve.

## What would make progress faster

### Carry existing evidence into the experiment before choosing a direction

Three recent corrections illustrate the same problem.

- The initial Falcon answer interpretation overlooked whether the correct uncompressed texts actually fitted the rival's memory limit. Partner p171 supplied the decisive check.
- Step 336 appeared to establish that all subsequent cuts together cost only 0.48 points. Partner p173 recovered an earlier comparable set with a 2.62-point loss. Pooling the existing 200 texts gave 1.63 [0.73, 2.50], reopening the question at 14:59.
- The prior investigation in `prior/k97/answer.md` had already identified PACE's buffer-length experiments. Its recorded comparison concentrated on write periods and matrix widths. Appendix D's strong asymmetry between the buffered factors is directly relevant to today's decision. I found no evidence that this result informed step 345's design.

The researcher acted on the first two corrections. The durable change is to require each proposed experiment to assemble the closest existing matched results and the relevant published ablations **before** fixing what a negative result will close. For the present question, that means carrying the PACE factor comparison and both existing counter cohorts into the decision.

### Make comparable generation a property of the engine

The SP and GGA answer runs r4369–r4370 used 1.43 GPU-hours together. They exposed the divergence problem, which is useful, but further independent runs would be expensive evidence about the score. The project's estimate is 22 seeds per side to resolve three points in that setting (r4377).

Implement the already agreed shared-prefix fork and identical duplicate control once in the generation engine. Save the first different memory action and the first different generated token automatically. This will serve every later score comparison. For a codec that differs from the first write, couple sampling from the beginning and retain the duplicate control.

### Address the measured GPU bottleneck

The user's newest question is especially relevant.

> "GPU utilization 이 왜 낮은 거지 근본적인 원인 및 해결책이 없나?"

The 15:45 measurement gives a substantially better answer than the utilization average alone.

- Preparing 100 prompts of 6,655 tokens each took 361 seconds with the card reported at 0% utilization. The same prompts are processed again for each arm.
- The proposed method decoded 10,497 steps in 2,360 seconds, or 4.45 steps/s, against 14.6 for PM-KVQ. The recorded estimate attributes approximately 1,640 seconds of the difference to serialized precision changes. That attribution still needs a timed intervention because the methods differ elsewhere.
- Between precision changes, batches of 34–100 rows achieved 85–95% utilization. One Python thread was consuming approximately one CPU core (`log.md`, 15:45).

The root cause supported by these measurements is repeated host-side work and many small operations at synchronized memory transitions. Step 346's proposed prompt reuse and batched precision changes address it directly.

The best verification is a four-way timing comparison with the original engine, prompt reuse alone, batched cuts alone and both together. Require identical generated tokens and stored codes. Report prompt time, time spent changing precision, ordinary decoding time, peak memory and end-to-end tokens/s. Reuse only the common exact prompt state, with arm-specific encoding applied afterward.

`gpu_use.txt` reports 160 observed gs14 card-hours over 24 hours, averaging 65% utilization, with 25% classified as slow. That is about 40 observed slow card-hours across the day, some of which include legitimate loading and measurement. It does not establish 40 wasted hours in this review window. The listed sustained slow spells end before this window, and `code/gpuwatch.log` shows several cards above 90% at 15:39.

Slurm's recorded expected starts at 06:26 were 20:52 or later. I found no later Slurm placement in the reviewed r4324–r4440 job records. Recheck availability when preparing each independent array and submit overflow where the expected start helps. There is insufficient evidence to assign a specific loss of GPU-hours to Slurm availability this afternoon.

Keep this engineering work parallel and bounded, as the user requested.

## Why this direction beats the alternatives

**Continuing the current course unchanged** would complete steps 344 and 345, then carry uniform INT8 to the other models if it wins. That is worthwhile. The additional factor comparison makes it substantially more informative because it distinguishes an available published improvement from a new decision the joint allocator could make.

**The strongest unmeasured alternative** is to estimate the damage of a cut from the state and KV cache that have already been compressed, as recorded in `owed.jsonl` #25. An excellent isolated-cut score can still make systematically wrong exchanges later in the sequence. The corrected pooled counter result means this possibility remains live.

Its cheapest useful observation is to save an actual compressed prefix immediately before several decisions where SP and its rival disagree. Fork that prefix into two feasible, equal-byte exchanges, keep the subsequent tokens fixed, and measure which choice causes less downstream error. Include an identical fork. Choose disagreements on calibration data and judge whether their ordering transfers to unseen texts. If the existing score repeatedly chooses the more damaging exchange and the paired corrections yield a meaningful whole-queue improvement, redirect the search toward conditional prices.

I would put that experiment second because Falcon's measured initial state damage is considerably larger, and its directly measured individual-cut schedules already closely match SP. If exact buffered writes and improved matrix storage fail to recover appreciable error, the compressed-prefix experiment becomes the first choice.

The remaining acceptance conditions still matter. Equal physical peak memory, throughput, the strongest fixed and progressive rivals, and the attribution of the write rule remain unsettled (`owed.jsonl` #1, #2, #12, #13). None of the present diagnostic results establishes the final benchmark claim. I found no demonstrated defect that invalidates the running steps 344 or 345 for their stated diagnostic purposes.

```review
direction: {next: "Finish steps 344 and 345, then split the two buffered update factors and test whether stored-path replay can choose their representation under the same evolving state and KV budget.", why: "On Falcon-H1R the initial eight-bit state accounts for roughly two thirds of whole-queue KL, while substituting measured isolated-cut damage barely improves the current score. PACE already uses an INT8 buffer and finds sharply asymmetric sensitivity between its factors. The opportunity is to identify and allocate protection where it matters across hybrid architectures.", evidence: "E-0194 r4340 SP/G2 .709 [.645,.746], r4334 W-G +0.41 [-0.50,1.32] counter points, r4386 measured schedule/SP .999 [.973,1.017], r4398 initial codes .708 of KL, r4419 state .948 of initial KL, r4413 matched-engine starting cost +1.20 [-0.72,3.18]. PACE 2610.29545 Appendix D Table 5. code/mk345.py and code/meas317.py.", test: "Read the exact-write and exact-matrix controls in r4433-r4440. If writes matter, compare exact B alone, exact u alone and the four FP8/INT8 combinations under the unchanged gradual schedule. Transfer to Qwen and Nemotron, then compare a calibration-selected representation against the best uniform representation on fresh texts at equal bytes. Use coupled generation and measured peak for the answer comparison.", cost: "Step 345 already budgeted at 4.8 GPU-hours. Approximately 3-5 additional GPU-hours for the batched Falcon factor comparison, followed by smaller cross-model checks. Run the engine timing and parity work in parallel.", decide: "If whole-queue KL falls at least 10% with the interval below one, establish which factor earns it and whether allocation beats uniform INT8 on fresh traces. If uniform INT8 accounts for the gain, adopt it as a rival and withhold a new-method claim. If the matrix dominates, test its codec at the initial width. If neither repair gives substantial recovery, prioritize equal-byte exchanges from already compressed prefixes under owed #25."}
blockers: []
```