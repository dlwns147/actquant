# Recommendation

**Continue step 317, but make the decisive comparison whether the search can beat a simple rule for trading state bits against write-buffer space.** This is the best opportunity in the next six hours to improve both the allocation method and the state quantizer.

The strongest new finding is that three-bit state with three buffered writes can preserve much more information than two-bit state with eight buffered writes at almost the same storage cost. The important question now is how much of that opportunity requires a new score, and how much a simple change to the available formats captures.

There is an immediate obstacle. The new engine failed both its mixed-period unit test and its generation smoke test at 21:45, after the last research log entry. The independent held-plan comparison can proceed while these are repaired.

## What changed in six hours

The user's latest direction at 20:29 establishes three priorities.

> "일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행"

The first two now have a common experimental opportunity. The third could be the ability to adapt the representation of recurrent state as memory pressure increases, provided that adaptation demonstrably beats simpler alternatives.

The underlying target remains better long-output answers at equal measured peak memory, with fixed W4 weights. Accuracy is the verdict. The score must follow from how compression changes the model's computation. The restrictions on token-level allocation, changing published baselines and using a write queue in every state codec still matter.

Sources are `CHARTER.md` §1.1, `RESEARCH.md` Queue and `process/goal_sources.md`, particularly December 28 08:18–08:28, December 29 15:1x–23:41 and December 30 20:29.

### The previous review's chosen experiment

The researcher chose longer counters, an exact-state reference and subsequently the write period of each head. That was a productive choice.

| Experiment | Result | What it establishes |
|---|---|---|
| Step 300e, r3905–r3912 | With periodic writes, KL fell to .783 of X at 4K and .654 at 8K. Repricing reduced it further to .723 and .634 of X. | Periodic writes and repricing improve fidelity on actual gradual schedules. |
| Step 304, r3901–r3903 | 720-line uncut reference scored 51.1%, below the required 55%. Fill gained 3.1 points over X. | The original test failed its reference requirement. Its apparent gain warranted an independent check. |
| Step 305b, r3915–r3917 and r3926 | On 100 new texts, uncompressed 54.1%, X 44.9%, G 48.7%. G gained 3.8 [2.0, 5.8] points. | A real improvement on long structured output. Most of it came from maintaining the requested format and writing more usable lines. |
| Step 305a, r3913–r3921 | At N8 .50, X 58.2%, fill alone 55.5%, repriced fill 54.8%. At .60, repriced fill lost 4.5 points. | The fidelity improvement did not improve the main benchmark. The .60 puzzle loss was 10.1 points. |
| Step 308, r3973–r3975 | Multiplying K prices by four, all KV prices by four, or all KV prices by .25 changed the score by +.62, −.72 and +.60 points. | No demonstrated gain from these changes. Two upper confidence bounds still exceed two points. |

Sources are `experiments/E-0194/log.md` at 15:50–18:36 and 20:35–21:06, `read300e.txt`, `grade304.txt`, `grade305.txt` and `grade308.txt`. All subsequent experiment paths refer to E-0194 unless specified.

The previous review's reference-window correction was applied through `code/pairsx.py`. Partner p151 also identified the more consequential issue of measuring fill against X's own rounded reference. The exact-state rerun resolved that issue.

The new result deserves a precise interpretation. Step 305b shows that periodic writes help maintain structured output. Partner p153 found that 81% of the extra correct lines came from lines only one arm wrote readably. On mutually readable lines the advantage was 529 of 54,799, about one point. The evidence for better recall remains weaker.

Step 308 now gives a useful scale for subsequent experiments. The remaining 5.4-point loss against the uncompressed model divides into 3.18 [0.41, 6.13] points on shared lines and 2.21 [1.43, 2.98] in reach and form. Assigning the entire remaining loss to state compression would be premature.

### The most important result arrived at 20:58

Step 317a, r3995–r3998, measured a much more consequential difference than the recent searches over allocation order.

| State format | Whole-state KL, millinats per token |
|---|---:|
| Two bits, eight slots | 158.9 |
| Three bits, zero slots | 37.6 |
| Three bits, three slots | 19.1 |
| Three bits, eight slots | 12.9 |

Inside X's final plans, replacing two bits and eight slots with three bits and three slots reduced total KL to .897 [.871, .928] at 4K and .862 [.826, .901] at 8K. Merely reducing the slots while retaining two bits increased KL to 1.128 and 1.140.

That last control matters. The benefit comes from spending the recovered bytes on a better representation. Shortening the buffer alone is harmful.

There are three qualifications.

* These are eight calibration texts, fixed plans and a common replay window. The result has yet to survive actual transitions.
* The original exchange exceeded the old plan by 28,120 bytes at 4K and 23,400 bytes at 8K because two value heads share a key. The 21:05 correction and `code/sched317.py` address this for subsequent searches. The original result is approximate evidence, with no exact equal-memory verdict.
* The proposed inverse-period error law failed. Three-bit damage at period one was 2.9 times that at period nine. The claimed mechanism would predict nine. The measured relationship is promising, but its explanation is open.

Sources are `read317.txt`, `code/mk317.py`, `log.md` 20:58–21:06 and partner p156.

[PACE](https://arxiv.org/abs/2610.29545) already describes periodic rounding, buffering intervening updates and retaining selected heads at higher precision. [PM-KVQ](https://arxiv.org/abs/2505.18610) establishes progressive KV compression. The project's `prior/k97` correctly narrows the opportunity to deciding how the state format changes together with KV under a growing memory demand. That distinction now has to earn its value experimentally.

## Why progress has been slow

**The main problem has been choosing what the score is allowed to change, followed by testing a convenient measure of damage before establishing whether it predicts an important decision.**

The last three days give a consistent account.

1. **December 28 established that gradual compression can help, but also that extra reach can conceal damage.** X beat PM-KVQ on fixed eight-bit state by 23.5 points at N8 .50. Against the stronger mean-six-bit GGA+PW combination the lead was 12.8 points. At .60 the advantage over the stronger combinations was unresolved. More directly, step 207's variable queue V gained 384 tokens but lost seven points by X's own length limit at N8 and 9.2 at N16. The pooled loss was 3.3 points. This was an early warning against equating freed bytes with improved answers. See r3018–r3021, r3100–r3108 and r3185–r3219.

2. **December 29 identified what the benchmark was rewarding.** Altering slow heads and forgetting produced large gains on some tasks but damaged puzzles and depended on when thinking ended. The user correctly questioned generality. The counter experiments supplied an independent content test. Step 269 showed X beating the strongest measured progressive rival by 11.1 and 7.7 points at .50 and .60. Step 295 subsequently showed that holding X's own final widths from the start costs 56.2 and 22.5 points. Timing demonstrably matters, although this comparison leaves the optimal timing unresolved. See r3285–r3325, r3463–r3470, r3570–r3593 and r3829–r3830.

3. **December 30 showed limited returns from rearranging familiar choices.** Steps 294 and 298b tried 81 alternative schedules without finding a three-percent improvement in whole-path KL. The whole-plan predictor had previously beaten the gradient score at the final state by 23% in step 236b and 15.9% in step 240b. Its actual trajectories in step 243 were worse, including in the late quarters examined again after p149. These results explain why the current ordering is hard to beat. They do not establish that every possible predictor or search is exhausted.

The overlooked opportunity was already present in the December 28 queue experiment. The value of a buffer slot depends on what it does. Under the old write rule it primarily changed how much recent information was pending. Under fill it also determines how often the state is rounded. That changes the marginal value of a bit. The new evidence justifies reopening the queue question despite step 207's negative result.

The research process has improved during this window. Rounds i13–i17 and partners p151–p156 supplied genuinely different explanations, several of which were tested or corrected immediately. The remaining weakness is converting them into comparisons that distinguish the proposed mechanism from an inexpensive remedy.

## The next six hours

### 1. Repair the engine while the held-plan experiment runs

At 21:45, `jobs.jsonl` records r4013 as failed after 0.1178 GPU-hours. Its output shows two distinct failures.

* **Mixed-period correctness.** The old path and uniform period nine passed. In the mixed test, stored matrices changed without a fold. The 99th percentile relative output error was 3.1, and the comparable post-fold matrix error was 1.2. The first failures occur at write zero, before the later width changes. Trace the first differing head immediately before and after the first write, including its period, pending counter, code, scale, phase and fold decision. Check the reference and kernel separately. The evidence does not yet identify which is wrong. See `runs/r4013/log.txt:9–27` and `code/test317.py:95–155`.
* **Generation cannot start.** `code/pkv179k.py:120` constructs the capacity-estimation table without the write-rule argument. `code/joint317.py` defaults to `each`, so this path enters the older `joint207` validator, which rejects the new slot counts. Pass the row's write rule through the capacity estimator using the same constructor as the execution path. The failure occurs before any new kernel launches. See `runs/r4013/log.txt:83–105`.

The held-plan experiment uses a different implementation and can continue. A failing mixed-period engine cannot establish the real-queue result.

### 2. Turn the current experiment into a comparison of methods

Keep the frozen step 317d comparison and its thresholds. Add one inexpensive control before reading its results.

| Arm | Decision it tests |
|---|---|
| G | Current gradient prices with eight slots everywhere |
| S | Simple replacement of eligible two-bit pairs by three bits and three slots |
| Shared period ratios | Use the existing per-head width prices and one measured period multiplier per width, with the exact pair byte ledger |
| Full search | Separately measured damage for each head, width and period, competing with KV |

The third arm is the missing comparison. `code/fc317b.py` already forecasts most of the apparent opportunity using common ratios. At .50 it predicts .81 and .88 of G's cumulative KL at N4 and N8. That forecast uses approximate head accounting and assumptions about the two-bit price. Feed its common-ratio model into the corrected pair solver and evaluate it alongside the full search. The question is whether the substantial extra calibration buys anything.

Use the same legal moves and prices for KV in the two searches. Report calibration GPU-hours, CPU planning time, changes in selected formats, measured KL, and the resulting reach. A relatively inexpensive score that captures the same gain would directly satisfy the user's efficiency objective.

There are two necessary details.

* `code/mk317h.py` already includes P1+, which retains at least one slot. `code/read317h.py` makes its decisions using the unrestricted arm, and `code/mk317e.py:96` permits zero slots. Until the outstanding user decision changes the requirement, use the positive-slot arm for the operational recommendation. Report the unrestricted result separately.
* S is presently constructed independently at each held time. For actual generation, test that the same head never returns from two bits to three because its partner became eligible later. A simple legal control can reserve the three-bit format when a pair first approaches the two-bit boundary, with its extra bytes paid immediately. Verify its entire path before calling the comparison matched.

The frozen held-plan thresholds remain useful. At .50 require the full search to reach at most .92 of G's KL at both lengths, with upper bounds below one, and avoid more than a two-percent regression at N4 .60. Report separately whether it beats S and the common-ratio control. Failure to distinguish two arms statistically leaves their difference unresolved.

### 3. Make the next positive result answer the user's question

A held-plan success should buy a real-queue replay against the exact-state reference at N4 and N8 .50. Use the common predeclared span and report the early, middle and late results. Before scaling up, require a meaningful advantage over the stronger simple control across actual transitions. I suggest three percent whole-path KL with a paired upper bound below one at N8, alongside no clear N4 regression.

Then run fresh 720-line counters at .50 with G, the strongest simple control and the selected search. Use matched seeds and report separately:

* Correct lines out of all 720.
* Correctness and new recall errors on mutually readable lines.
* Format loss, termination and the contribution of additional reach.

A two-point advantage over the strongest simple control with a paired interval above zero is a reasonable proposed decision threshold. State explicitly which component generated the gain. The 3.18-point estimate of remaining shared-line loss makes a two-point content gain ambitious.

For the benchmark proposal, I would retain **MATH and ZebraLogic for natural long answers, KOR-Bench Logic for independent published reasoning, and the counters as the diagnostic for sustained structured output**. The user retains the final choice.

KOR Logic passed on fresh reference items with median length 6,186 tokens. At .50 X scored 51.9%, G 54.8% and the uncompressed model 57.7%. At .60 X scored 59.1%. Neither cap established a lead over all strong progressive rivals. The subset both methods finish is selected by their own behavior, as i16 correctly pointed out. Use the planned common-length forced-answer check only after validating its prompt on the uncompressed model.

The broader screening was productive. LiveCodeBench, GPQA, BBEH and Reasoning Gym had poor completion under the tested conditions. Hanoi had virtually no usable reference performance. LongGenBench required an additional judge the user questioned. Further broad task screening is a lower priority during this window. See r3927–r3935, r3943–r3979, r3972 and r3980–r3994.

### 4. Establish whether the apparent memory saving is usable

This is particularly important because the same issue occurred in step 207.

`code/fill317.py:1–6` explicitly retains the eight-slot physical ring while charging a shorter logical queue. It can also retain more pending writes than the newly charged slot count until the next write. The earlier engine still allocated the deployed queue beside the fill ring, recorded at 15:07 and again as owed at 19:47.

That implementation is useful for testing the numerical policy. It cannot demonstrate the claimed measured peak saving. Build a small allocation test that physically reuses the released space for KV, charges transitional storage and metadata, and records peak allocated memory and tokens per second alongside G. Do this before a large equal-memory benchmark campaign. A policy that needs its old storage while spending the freed bytes elsewhere has a different feasible frontier.

## Why this direction wins over the alternatives

**Continuing the current step unchanged** is close to the right choice. Its weakness is that beating G and a single fixed swap could still leave the expensive per-head period estimates unnecessary. The common-ratio comparison is cheap enough to settle this before another round of price calibration.

**The strongest competing research direction is a learned whole-trajectory predictor with repeated refitting**, as the user suggested on December 30 at 05:47. It remains owed in `RESEARCH.md`. The previous predictor learned primarily from random cuts and improved final plans while hurting intermediate ones. The missing observation is whether a predictor trained on reachable trajectories can rank decisions near the actual allocation boundary.

The cheapest useful test is to reuse the real replay records from steps 243, 294 and 298b. Hold out entire schedule families and texts, train on earlier schedules, and assess whether the predictor chooses a better measured trajectory than the gradient score. If it repeatedly ranks a materially better held-out schedule first, particularly after the format menu changes, advance to prospective refitting. If the existing data contain no materially better schedule, offline ranking cannot establish an improvement. Sample new legal bit-period exchanges instead.

I would give that direction priority if the simple format control captures the full search's benefit and the new menu exposes substantial unexplained trajectory errors. At present, step 317 has the larger directly measured opportunity.

The paired state-versus-KV exchange proposed in i15 is another useful diagnostic, especially if simpler controls fail. Step 308 did not resolve whether individual exchanges are mispriced. Compare equal-byte exchanges on the same prefixes using the change in log probability of recalled values, with correctness reserved for evaluation. This is more informative than another global price multiplier.

## What would make progress faster

The clearest avoidable costs came from a common cause. The tests were being assembled after the decision that released them, and the runtime checks did not cover all paths that would execute.

* The original eight step 300b replays consumed about **2.43 GPU-hours** using a reference unsuitable for the central comparison. The exact-state replacement took about **2.61 GPU-hours**. `pairsx.py` fixes the window. Add a common reference specification that also checks whether the compared arms share the reference's rounding rule and requires an exact reference for codec comparisons.
* Step 306 initially put 653 items on one card. It was stopped after 14 minutes with only 36 completed and replaced by shards. Earlier attempts hit missing data and CUDA failures. At 18:36 the general copy-back script cost another 17 minutes and damaged two local copies before restoration. The selective copy-back fix is already in place. Make sharding and a one-item data/device check part of preparing a benchmark run.
* The log records all cards waiting at 16:49, no prepared replacement when LongGenBench ended at 19:26, and five free gs14 cards at 20:47. The researcher subsequently improved this by starting period pricing ahead of the final step 317a reading. Maintain two prepared branches for consequential decisions, with the blind review and launch conditions agreed before the current run finishes. Stage the independent held-plan, packed-memory and benchmark preparation work alongside the engine repair.

`gpu_use.txt` reports 65.8 observed gs14 card-hours over 24 hours, 61% average utilization, 2% idle and 27% slow. Slurm contributed another 5.1 observed card-hours. The sample misses 185 E-0194 runs and does not establish how much of the slow work was avoidable. In particular, the slow periods in r3973–r3975 occurred during long generation, where utilization alone is a poor estimate of waste.

The priority is reducing time to a decisive comparison. The pending period-price jobs already represent several GPU-hours. The common-ratio control could show whether much of that expense can be eliminated from the eventual method.

The recent partner findings were generally applied. The remaining consequential gap is that the known distinction between logical and physical storage still has no completed implementation test, despite the earlier step 207 experience.

```review
direction: {next: "Finish step 317 with a legal positive-slot search, the simple three-bit swap and a common-ratio period-price control. Repair the mixed-period engine in parallel, then compare actual trajectories and fresh long-output answers.", why: "Trading buffer storage for state precision has a measured opportunity larger than recent changes of allocation order. The common-ratio control establishes whether expensive per-head period calibration improves the decision.", evidence: "E-0194 r3995-r3998, read317.txt: three bits and three slots 19.1 versus two bits and eight slots 158.9 millinats per token, held-plan total KL ratios .897 and .862 before exact pair accounting. r3905-r3912 and r3913-r3921 show that large KL gains can still lose answers. grade308.txt leaves 3.18 points of shared-line loss.", test: "Use the corrected pair ledger and legal moves for G, S, common-ratio search and full search on the same held texts. Apply the frozen 317d thresholds, then require a real-queue improvement over the stronger simple control and test fresh 720-line counters at .50 with recall, form and reach separated.", cost: "Estimated 2-3 GPU-hours for held plans including the added control, 3-6 for paired real-queue replay, and 2-4 for initial fresh generation, plus engine repair and a physical allocation check. These are estimates from r3995-r3998, r3905-r3912 and r3973-r3975.", decide: "If full pricing beats both simple controls on real trajectories and gains at least two points on fresh counters with the paired interval above zero, advance to published tasks and equal measured peak comparisons. If a simple control captures the gain, adopt it and save calibration cost. If the held gain disappears in trajectories, investigate transition error and refit a whole-trajectory predictor before further order searches."}
blockers:
  - {claim: "The mixed-period implementation has failed its numerical correctness test, so its generation results cannot yet support the method.", evidence: "E-0194/runs/r4013/log.txt:18-27 reports stored matrices moving without a fold from write zero, output relative error 3.1 at the 99th percentile and mixed unit FAIL.", fix: "Trace the first differing head at write zero against the reference, correct the discrepancy and require the mixed-period unit test to pass."}
  - {claim: "The generation smoke test cannot construct the new fill schedule because capacity estimation uses the old write-rule validator.", evidence: "E-0194/code/pkv179k.py:120 omits the write rule, code/joint317.py:17-23 defaults to each, runs/r4013/log.txt:83-105 fails at token 750 before any kernel launch.", fix: "Pass the row's write rule into the capacity-estimation table constructor and rerun the generation smoke test."}
  - {claim: "The current implementation cannot demonstrate an equal measured peak memory saving from reducing the write buffer.", evidence: "E-0194/code/fill317.py:1-6 retains eight physical slots and can temporarily retain more pending entries than charged. log.md 19:47 records the additional old queue allocation.", fix: "Keep numerical replays explicitly provisional. Reclaim the released storage physically, account for pending writes during transitions, remove unused queue storage and measure peak memory before claiming an equal-memory gain."}
```