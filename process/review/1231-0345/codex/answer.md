# Recommendation

**Use the next six hours to find out whether the joint allocation score makes the right decisions on Nemotron when most state heads must operate at two bits.** Keep the cross-architecture investigation running. Correct the timing of memory release in its gradual replay, then test the score against a progressive allocation using GGA’s existing head prices and against directly measured, equal-byte exchanges between state and KV.

This is the most promising opening in three days. On Qwen, the gradient score was sufficiently good that extensive searches found little improvement. Nemotron presents a substantially different problem. Its measured two-bit state damage is **0.701 nats per token against a forecast of 17.05**, and its .50 memory cap forces approximately three quarters of all state heads down to two bits by the end of the puzzle traces. The error is now large precisely where the allocator has to make decisions.

The main question is whether the error changes those decisions. A correction that merely makes the forecast numerically accurate could leave the allocation unchanged.

This follows the user's latest instruction, at 02:27:

> "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"

It also serves both principal goals from December 30 at 20:29, an effective and efficient joint score and search, and a better state quantization method for dynamic mixed precision. The final standard remains better long-output answers at equal measured peak memory (`CHARTER.md` §§1.1, 1.4, `RESEARCH.md` Queue, `process/goal_sources.md`).

## What changed in six hours

The last review's chosen direction, D2 and D3 in `last.md`, was carried through. It answered an important question about the proposed state format and eliminated an apparent opportunity for demonstrating content preservation on KOR-Bench.

| Investigation | Evidence | What changed |
|---|---|---|
| Joint search over state bits and write-buffer slots | `r4017–r4029`, `r4042–r4060` | Held plans gave KL ratios of .704 and .646 against fixed eight-slot G at N4 and N8 .50. Actual gradual queues gave **.902 and .979**. The improvement largely arrives too late. |
| Cheap period pricing | `r4065–r4068`, `r4088–r4100`, `pace317b.txt` | One pricing pass and the square-root period law approximately reproduce full pricing up to G’s end. The additional span is worse at N4 by 5.2%. PACE’s RMS interpretation performs almost equally well. |
| Forced answers on identical KOR logic histories | `r4033`, `r4053`, step 320 | Uncompressed 57.0%, X 58.2%, G 58.7%. Uncompressed minus X −1.2 [−3.6, 1.2] points. The proposed four-point content loss on these histories is excluded. Differences in freely generated thinking remain open. |
| State and KV damage measured separately | `r4084`, `r4095` | At N4/N8, KV cuts account for .664/.663 of G’s KL, state cuts .177/.096, the original eight-bit state .156/.264. Aggregate interaction is .003/−.023. This supports approximate additivity on Qwen. |
| Natural answers using the new format | `r4075`, 02:53 | N4 .50 G 58.0%, deferred extension L 61.8%, joint search Q 65.8%, old X 64.2%. Q−X +1.5 [−4.2, 7.2]. Every finished answer is correct. The demonstrated gain of L over G comes from reach. |
| New 720-line counters | `r4070–r4072`, 03:05 | Uncompressed 53.9%, G 48.0%, L 48.5%, Q 48.1%. Q−G +0.05 [−0.99, 1.09]. The predicted meaningful content gain is excluded. Uncompressed still leads G by 3.8 [1.3, 6.7] points on lines both wrote. |
| KOR logic static comparisons | `r4101–r4108`, 02:48 | X beats static allocation by 44.7 points at .50 and 11.1 points at .60, predominantly through completion. Its advantage over the strongest progressive rivals remains unresolved. |
| Cross-architecture transfer | `r4110`, `r4115`, `r4116`, `r4120`, `r4127` | Nemotron passes the natural puzzle gate. Both smaller Falcon variants fail the long-answer gates. Periodic folding transfers at six and four bits. The absolute state price fails badly on Nemotron. |

All experiment paths below are relative to `experiments/E-0194/` unless otherwise indicated.

**The previous decision was productive.** The bits-and-slots search genuinely improves the numerical allocation over the plain swap on gradual queues, Q/S .921 and .963. Its practical value is much smaller than the held-plan experiment suggested. The decision to retire it for content is justified. Keep the deferred extension as a candidate for additional reach, pending physical storage reuse. I would stop spending cards on more Qwen period-price variants.

The intermittent engine failure from the last review also received a credible explanation. `r4064` reproduced reuse of an obsolete layout cache in the unit test and passed six rounds with that reuse corrected. `r4021` saw no unexpected movement in 2,626,549 observations across all 24 layers. Physical storage reuse and measured peak remain outstanding under owed item 13.

## Why the new model changes the research problem

The most informative result is in `code/read322b_nemo4b.txt`.

| State width | KL rounding every write | KL folding once in nine | Forecast for once in nine | Measured / forecast |
|---|---:|---:|---:|---:|
| 8 | .0151 | .0032 | .0028 | 1.12 |
| 6 | .0506 | .0176 | .0361 | .49 |
| 4 | .2539 | .1005 | .6575 | .15 |
| 3 | .6019 | .5027 | 3.1508 | .16 |
| 2 | .7866 | .7010 | 17.0517 | .04 |

The codec result is valuable. The benefit of avoiding repeated rounding transfers from GatedDeltaNet to Mamba-2 at moderate precision. It becomes much weaker at three and two bits. The published [ReplaySSM paper](https://arxiv.org/abs/2610.13778) already establishes periodic checkpointing on both architectures and explores separating output and recurrent-update precision. The project correctly identified that prior work in the 03:21 entry. Periodic folding alone cannot distinguish this method.

The score result is more interesting. Repeating the forecast with the judging texts’ own gradients gives essentially the same failure. Corpus mismatch is insufficient to explain it.

There are at least three competing explanations.

1. **Large simultaneous errors make the quadratic approximation overstate actual damage.** Single heads might still be ranked correctly, and the marginal effects of the cheap heads actually selected by the allocator might remain accurate.
2. **The state price measures errors along the exact trajectory, while repeated low-bit storage changes the trajectory itself.** The matrix reaching a later fold can be very different from the matrix used to price that fold.
3. **The relative price of state and KV changes with the degree of compression.** A good ranking within either memory can coexist with a poor exchange rate between them.

`code/hy322c.py:52–62,130–138` and `code/sol322b.py:7–13` show what is currently estimated. State errors are evaluated at exact folds, then their squared effects are added. The replay also includes an initial encoding after the prompt and FP8 pending writes. The price does not directly model those terms.

The distinction matters because the actual plans are extreme. On puzzle `zebra|zebra|e140-6x3-475`, J starts with 381 of 2,016 state heads at two bits and ends with 1,457 there. On `cnt|13` the corresponding counts are 811 and 1,652 (`plan322_nemo4b.json`). The two-bit regime is a central part of the deployment problem.

The project has a rare opportunity here to derive a more general rule from a failure that is large enough to measure.

## The cheapest decisive test

### 1. Finish the current measurements, with one correction

Retain `r4135–r4142` for their single-cut ranking evidence. The chosen tests of 40 state heads and 24 KV units, the shuffle, and the state/KV price multipliers are useful. The addition of PF and GS after partner p162 was particularly important. Comparing against a fixed eight-bit state that cannot reach an answer on Nemotron would have given away the result.

Correct the timing of the state reductions before treating the gradual comparison as an equal-cap result.

`code/sol322b.py:23–35` credits the newly selected state width immediately when a KV block overflows. `code/hy322c.py:45–49,158–163` changes the requested width immediately but recodes the stored state only at the next ninth write.

There is a concrete example in `E-0191/specs/rq322_nemo4b_1.json`, arm J. The first state reductions are scheduled at generated token 64. The previous fold is after 63 writes and the next is after 72. The initial state still occupies 17,452,544 bytes. Under the project's own ledger, eight four-bit KV blocks and the reserved window bring that to 24,006,144 bytes, **555,392 bytes over the 23,450,752-byte cap** until the state is actually recoded. This calculation uses `code/sol322.py:10–19`, the model configuration, the 960-token prompt and `plan322_nemo4b.json`.

Schedule state reductions at the last fold before space is needed, or explicitly budget the intervening storage. Check the charged widths against the widths actually stored at each transition. Preserve existing single-cut results and rerun only affected gradual arms.

This is separate from the outstanding packed-engine measurement. Even a provisional numerical replay should follow a feasible byte schedule.

### 2. Put the strongest simple score in the same search

Build a progressive competitor using the GGA coordinate-wise state cost already saved in the `gg_` arrays by `hy322c.py`. Keep the same KV prices, codec, available widths, cap, fold timing and greedy search.

Normalize the GGA state cost using calibration measurements only. In a second control, give it J’s state-byte budget at every transition and let it choose which state heads to lower. That comparison isolates head selection without requiring its absolute scale to be correct.

The current PF comparator holds the state fixed. GS holds both memories fixed. H deliberately destroys the ranking. A victory over all three could still be explained almost entirely by progressive lowering with a conventional score.

This distinction is established by earlier work. Step 295 found that X beat its own final plan held from the start by **56.2 points at .50** on counters (`r3830`). Step 164 correctly ordered 91% of 128 exchanges on fresh Qwen texts, yet a fixed staged rule made the same choices (`r2376`, December 27 21:53). Those records make the progressive GGA control indispensable for deciding what the new score contributes.

### 3. Measure the decisions that can actually change

On four independent calibration traces, take two points along the feasible Nemotron queue, one early and one after most of the low-bit reductions. At each point fork the same stored history into small, equal-byte alternatives.

- Compare lowering a set of state heads with lowering KV instead.
- Compare the state heads selected by J with equal-byte replacements selected by GGA.
- Include a control that uses the existing queue unchanged.
- Measure the paired change in exact-reference KL over the subsequent 256–512 tokens, retaining the ordinary folds and subsequent budget requirements. Record the immediate and later parts separately.

Select exchanges near the actual allocation boundary before seeing their measured outcomes. Use aggregates of heads where individual changes are smaller than replay noise. Include both puzzle and counter traces, and report them separately.

This builds on the exchange experiment proposed in `ideas/i15/codex/answer.md` and the existing step 164 machinery. The new information is the high proportion of low-bit heads on Mamba-2 and the corresponding breakdown of the whole-state prediction.

**My proposed decision rule** is to require at least a 10% reduction in paired gradual KL against J, with the upper interval below one on unseen texts, before paying for a new scoring method. For the preliminary forks, require a repeatable preference reversal worth that scale of improvement in aggregate. An inconclusive four-text result gets one expansion.

Use the outcomes as follows.

| Observation | Next action |
|---|---|
| Single-cut ranks and actual exchange preferences hold, despite poor absolute forecasts | Retain the score for ordering. Derive a separate model of aggregate damage and proceed to natural puzzle answers against the strongest progressive competitor. |
| Within-state ranking holds, but the state/KV exchange reverses as more heads reach two bits | Estimate marginal state and KV costs from a small number of reachable compressed plans. Fit a correction conditional on compression level and validate on new trajectories. |
| GGA matches J under the same state-byte schedule | Simplify the state score. Concentrate the research on the joint exchange rate and the state codec. |
| Both scores fail even within the state, and measured exchanges reveal a material opportunity | Reopen the user's learned-predictor proposal using reachable plans, with refitting on the neighborhoods the search actually visits. |
| No feasible exchange gives meaningful improvement | Move to the low-bit state codec experiment below. Further order search has little demonstrated value in that regime. |

I estimate **2–4 additional GPU-hours** for the initial corrected queue comparisons and sampled forks if the alternatives are batched and histories shared. This is an estimate from the running replay rates, including 351–410 seconds for the first completed 3,072-token single-cut batches in `r4136–r4138`. A full replay from the prompt for every fork could cost substantially more. Build the progressive GGA control while the current rank jobs finish.

## Why this beats the alternatives

### Continuing step 322 unchanged

The current investigation is well chosen. It is already doing more to expose the limits of the method than another Qwen score sweep would have done.

However, the current ranking test samples evenly across the full distribution of forecast costs and takes each unit alone to two bits from an exact context (`code/mk322b.py`). The queue needs to order **incremental reductions in an already compressed context**. Those are different measurements. The existing test can diagnose broad failure, but a pass cannot establish that the score is useful at the allocation boundary.

The progressive GGA control and local exchanges are the shortest additions that close that gap.

### Strongest unmeasured alternative — change what gets repeatedly quantized

The most promising competing method is to preserve a small, explicitly priced part of the recurrent update at higher precision for the heads that accumulate the most two-bit error.

ReplaySSM’s separate output and update checkpoints give a concrete published reason to test this. A complete higher-precision shadow matrix would be too costly at the current cap. The worthwhile observation is whether preserving a small amount of update information on a selected subset of heads beats simply raising those heads’ bit widths for the same bytes.

First measure the mechanism cheaply. On the same selected Nemotron two-bit heads, compare ordinary recursive quantization with an **oracle that reconstructs each fold from the exact recurrent trajectory**, while still quantizing the state used for reads. Keep the rest of the model and text fixed. Price the oracle as a diagnostic only.

If that removes at least half the excess KL attributable to the selected heads, there is a reason to develop a compact update-preservation codec and compare it against buying three-bit heads. If it removes little, the immediate two-bit representation is the stronger target. The next codec should then address its scaling or quantization levels.

I estimate under one GPU-hour for a small batched version. I rank this second because the present whole-state result does not establish that the heads actually selected for two bits suffer the same damage as the entire state. The proposed exchange test will tell us which heads and which error regime deserve that work.

### A learned whole-plan predictor immediately

There is now a better case for reopening this than there was yesterday. `score_history.md` §E already identified the possibility that first-order errors become unreliable when most heads are low precision.

Nevertheless, random-cut fitting achieved .914 rank correlation and still produced plans with 339% more KL at one intermediate budget (`r3378`, `r3394`). Refitting retained a 15.9% end-plan improvement but hurt a six-megabyte plan by 18.2% (`r3434`). Real queues were 4.1–6.1% worse (`r3442`). Step 294 subsequently found no reproducible three-percent improvement using the large family of alternative orders (`r3803`, `r3811`, `r3823`).

The user’s proposed repeated refitting on search-selected plans remains genuinely untested. The exchange experiment is the cheapest way to establish whether this new architecture supplies sufficiently better plans for a predictor to learn.

## Three-day interpretation and the cause of slow progress

The project has accumulated stronger evidence than the current state page makes apparent.

- **December 27–28** established a workable joint allocation and a meaningful advantage over static plans and progressive KV on a fixed state at tight caps. Much of that advantage was longer reach. The comparison with the best progressive rival at .60 was frequently unresolved.
- **December 29** established that gradual lowering and state-head identity matter on a structured long-output task. It also showed that better predictions of random plans can produce worse real schedules. Deliberately accelerating forgetting raised some completion rates while damaging puzzle formatting and other long-output behavior.
- **December 30** exhausted several plausible changes to the Qwen order, identified repeated state rounding as a major fidelity loss, and demonstrated that lower KL does not necessarily raise natural accuracy at a binding cap.
- **December 31 so far** has separated the small practical value of adjusting buffer slots from its impressive final-plan result, and identified a new failure of the score on another recurrent architecture.

**The main bottleneck has been the distance between the experiment used to choose an idea and the decision that idea must improve.** A held final plan makes a late reduction look as important as one used throughout generation. A whole-state two-bit perturbation includes expensive heads the search protects. A random-plan predictor can score well while being inaccurate near the choices of the best queue. A common-history answer can be insensitive to changes in freely generated reasoning.

The project has recognized each of these problems separately. The durable change is to make the first test of a proposed score an improvement over the strongest simple rule **at the reachable decisions where the two disagree**. Whole-state forecasts, final plans and broad rank correlations remain useful explanations. They should trigger a larger experiment once that smaller comparison has shown room.

For evaluation, I would retain Qwen MATH and ZebraLogic for natural long reasoning, KOR logic as an independent completion-sensitive task, and the interleaved counters for sustained structured content. On Nemotron, use ZebraLogic for natural answers. Its 40.4% accuracy, 99% completion and median 7,058 tokens barely meet the gate (`r4110`). The counters there are useful for numerical replay only. Falcon-H1-1.5B-Deep and Tiny-R provide additional transfer checks on fidelity, with no current basis for claims about their answer accuracy (`r4115`, `r4116`). The Falcon-H1R-7B gate started at 03:46 (`r4143`).

The new-model experiments use BF16 weights. They establish transfer of a mechanism under that setting. Generality under the charter's fixed deployment quantization and equal measured peak still needs confirmation. The shared version of the codec should also be retested on Qwen without its architecture-specific corrections, as proposed in `ideas/i19/mine.md`.

## What would make the next six hours faster

**Use one preflight that follows the entire actual schedule.** It should build every spec before submission, check the byte ledger at every transition against the active stored representation, and run one real-length example through the intended batch and diagnostic settings.

Several delays share that cause.

- `r4034–r4041` launched after the spec generator had already stopped on a one-token ledger error. `r4043–r4049` were then stopped after about 300 steps because the fold probe made every step four to six times slower. The latter occupied at most roughly 0.6 card-hours between 22:47 and 22:52. The subsequent selective probe was a sensible correction.
- Step 318 initially reused old spec names twice (`r4076–r4083`, 00:29). The jobs were withdrawn before computation. Reserve the complete experiment namespace as part of spec creation.
- The 300-token smoke did not expose the price pass's memory requirement after the 6,656-token counter prompt. `r4119` ran out of memory and the price jobs were replaced by `r4127–r4130`. The chunked implementation resolves that particular problem. A maximum-prompt, full-length, one-draw preflight would have found it before submitting all shards.
- The same preflight would have caught the current release-before-fold issue. This is the most consequential case because it changes which plans are feasible.

**Use the existing result files to check the maximum available gain before setting the gate.** Partner p160 found that the uncompressed model supplied only 508 additional correct lines out of 72,000 in the extension, worth about .71 points. The +1.5-point whole-task threshold was therefore out of reach for L through extension alone. The lead corrected the interpretation at 01:18. Make this calculation part of the experiment specification, alongside the paired comparison, so it happens before submission.

**Prepare the next independent test while the long jobs run.** The exchange arms, progressive GGA control and the small exact-update diagnostic can now be prepared independently of the final rank verdict. At 23:57 three gs14 cards were free because all prepared answer work depended on one gate. By 02:23 the researcher had improved this by launching the missing KOR static comparisons during the remaining answer jobs. Slurm's reported earliest start at 00:29 was 22:50 that evening, so moving those jobs to gs14 was reasonable.

The supplied `gpu_use.txt` records 103 gs14 card-hours over 24 hours, 57% average utilization, 2% idle while held and 33% slow. Slurm contributed 5.1 observed card-hours. These measurements miss 92 E-0194 runs and cannot establish how much capacity was recoverable. The long generation jobs `r4070`, `r4072` and `r4075` account for conspicuous slow periods. Their existence alone does not prove waste. The new Nemotron logs also explicitly report a slower PyTorch fallback for causal convolution updates (`r4136/log.txt`). Benchmark a supported fast implementation for numerical agreement and time on one trace before making it the general runner.

The consequential earlier records were mostly read and acted upon, particularly partners p157–p162, the KOR forced-answer proposal and the PACE correction. The remaining missed application is the old finding that a conventional rule can make the same decisions as a sophisticated score. That is why the progressive GGA comparison belongs in step 322 now.

## Remaining uncertainty

At the review cutoff I found no completed aggregate result for the Nemotron rank or gradual-queue comparison. The whole-state failure is established. Its effect on the preferred allocation is still unknown. The .50 Nemotron test also covers only 4,096 generated tokens, shorter than the median successful puzzle trace, so a favorable result warrants an additional replay at the actual answer horizon before a large natural-generation campaign.

```review
direction: {next: "Finish the Nemotron transfer test with feasible fold timing, a progressive GGA-price competitor in the same queue, and paired equal-byte state–KV exchanges on reachable compressed histories.", why: "Nemotron forces most state heads to two bits, where the current forecast is about 24 times the measured damage. Determine whether this changes allocation decisions before fitting a new predictor or changing the codec.", evidence: "E-0194/code/read322b_nemo4b.txt, r4120 and r4127: measured/forecast .49 at 6 bits, .15 at 4, .04 at 2. plan322_nemo4b.json: 1457/2016 puzzle state heads end at 2 bits. r2376: a fixed staged rule matched 128 scored exchanges. r4042: held N8 .646 became gradual .979. r4072: Q-G +0.05 [-0.99,1.09] points.", test: "On four calibration traces fork matched histories early and late into equal-byte state versus KV reductions and J versus GGA head choices. Compare subsequent 256–512-token KL. Validate any improvement on unseen full gradual trajectories with the corrected ledger, including PF and GS and the existing rate controls.", cost: "Estimated 2–4 additional GPU-hours with batched forks and shared histories. Under one more GPU-hour for the exact-update codec diagnostic if needed.", decide: "If exchange preferences reverse and a correction lowers unseen gradual KL by at least 10% with the upper interval below one, advance that correction to natural Nemotron puzzles and Qwen transfer. If GGA matches J, simplify the score. If ordering holds despite the level error, retain it and model aggregate damage separately. If no useful exchange exists, test whether recurrent error feedback is the limiting two-bit mechanism."}
blockers:
  - {claim: "The running Nemotron gradual replay credits state bytes before the stored matrix is recoded, so it cannot establish that its current schedules obey the fixed cap.", evidence: "E-0194/code/sol322b.py:23–35 and code/hy322c.py:45–49,158–163. E-0191/specs/rq322_nemo4b_1.json schedules J state cuts at token 64, between folds at 63 and 72. The initial stored widths plus eight KV blocks and the reserved window exceed the project's 23450752-byte cap by 555392 bytes under code/sol322.py:10–19.", fix: "Move state reductions to the last fold before the bytes are needed, or charge the intervening storage. Assert feasibility using active stored widths at every transition and rerun affected gradual arms. Keep unaffected single-cut rank results."}
```