# Research review 1231-0345 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-31 03:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1231-0345 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>] --blocker B1="<done: how it was resolved | what will be done: it is owed until then>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: The running Nemotron gradual replay credits state bytes before the stored matrix is recoded, so it cannot establish that its current schedules obey the fixed cap.
- evidence: E-0194/code/sol322b.py:23–35 and code/hy322c.py:45–49,158–163. E-0191/specs/rq322_nemo4b_1.json schedules J state cuts at token 64, between folds at 63 and 72. The initial stored widths plus eight KV blocks and the reserved window exceed the project's 23450752-byte cap by 555392 bytes under code/sol322.py:10–19.
- fix: Move state reductions to the last fold before the bytes are needed, or charge the intervening storage. Assert feasibility using active stored widths at every transition and rerun affected gradual arms. Keep unaffected single-cut rank results.

## D1 (direction)
- next: Finish the Nemotron transfer test with feasible fold timing, a progressive GGA-price competitor in the same queue, and paired equal-byte state–KV exchanges on reachable compressed histories.
- why: Nemotron forces most state heads to two bits, where the current forecast is about 24 times the measured damage. Determine whether this changes allocation decisions before fitting a new predictor or changing the codec.
- evidence: E-0194/code/read322b_nemo4b.txt, r4120 and r4127: measured/forecast .49 at 6 bits, .15 at 4, .04 at 2. plan322_nemo4b.json: 1457/2016 puzzle state heads end at 2 bits. r2376: a fixed staged rule matched 128 scored exchanges. r4042: held N8 .646 became gradual .979. r4072: Q-G +0.05 [-0.99,1.09] points.
- test: On four calibration traces fork matched histories early and late into equal-byte state versus KV reductions and J versus GGA head choices. Compare subsequent 256–512-token KL. Validate any improvement on unseen full gradual trajectories with the corrected ledger, including PF and GS and the existing rate controls.; cost: Estimated 2–4 additional GPU-hours with batched forks and shared histories. Under one more GPU-hour for the exact-update codec diagnostic if needed.
- decide: If exchange preferences reverse and a correction lowers unseen gradual KL by at least 10% with the upper interval below one, advance that correction to natural Nemotron puzzles and Qwen transfer. If GGA matches J, simplify the score. If ordering holds despite the level error, retain it and model aggregate damage separately. If no useful exchange exists, test whether recurrent error feedback is the limiting two-bit mechanism.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Use the next six hours to find out whether the joint allocation score makes the right decisions on Nemotron when most state heads must operate at two bits.** Keep the cross-architecture investigation running. Correct the timing of memory release in its gradual replay, then test the score against a progressive allocation using GGA’s existing head prices and against directly measured, equal-byte exchanges between state and KV.

This is the most promising opening in three days. On Qwen, the gradient score was sufficiently good that extensive searches found little improvement. Nemotron presents a substantially different problem. Its measured two-bit state damage is **0.701 nats per token against a forecast of 17.05**, and its .50 memory cap forces approximately three quarters of all state heads down to two bits by the end of the puzzle traces. The error is now large precisely where the allocator has to make decisions.

The main question is whether the error changes those decisions. A correction that merely makes the forecast numerically accurate could leave the allocation unchanged.

This follows the user's latest instruction, at 02:27:

> "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"

It also serves both principal goals from December 30 at 20:29, an effective and efficient joint score and search, and a better state quantization method for dynamic mixed precision. The final standard remains better long-output answers at equal measured peak memory (`CHARTER.md` §§1.1, 1.4, `RESEARCH.md` Queue, `process/goal_sources.md`).

#### What changed in six hours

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

#### Why the new model changes the research problem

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

#### The cheapest decisive test

#### 1. Finish the current measurements, with one correction

Retain `r4135–r4142` for their single-cut ranking evidence. The chosen tests of 40 state heads and 24 KV units, the shuffle, and the state/KV price multipliers are useful. The addition of PF and GS after partner p162 was particularly important. Comparing against a fixed eight-bit state that cannot reach an answer on Nemotron would have given away the result.

Correct the timing of the state reductions before treating the gradual comparison as an equal-cap result.

`code/sol322b.py:23–35` credits the newly selected state width immediately when a KV block overflows. `code/hy322c.py:45–49,158–163` changes the requested width immediately but recodes the stored state only at the next ninth write.

There is a concrete example in `E-0191/specs/rq322_nemo4b_1.json`, arm J. The first state reductions are scheduled at generated token 64. The previous fold is after 63 writes and the next is after 72. The initial state still occupies 17,452,544 bytes. Under the project's own ledger, eight four-bit KV blocks and the reserved window bring that to 24,006,144 bytes, **555,392 bytes over the 23,450,752-byte cap** until the state is actually recoded. This calculation uses `code/sol322.py:10–19`, the model configuration, the 960-token prompt and `plan322_nemo4b.json`.

Schedule state reductions at the last fold before space is needed, or explicitly budget the intervening storage. Check the charged widths against the widths actually stored at each transition. Preserve existing single-cut results and rerun only affected gradual arms.

This is separate from the outstanding packed-engine measurement. Even a provisional numerical replay should follow a feasible byte schedule.

#### 2. Put the strongest simple score in the same search

Build a progressive competitor using the GGA coordinate-wise state cost already saved in the `gg_` arrays by `hy322c.py`. Keep the same KV prices, codec, available widths, cap, fold timing and greedy search.

Normalize the GGA state cost using calibration measurements only. In a second control, give it J’s state-byte budget at every transition and let it choose which state heads to lower. That comparison isolates head selection without requiring its absolute scale to be correct.

The current PF comparator holds the state fixed. GS holds both memories fixed. H deliberately destroys the ranking. A victory over all three could still be explained almost entirely by progressive lowering with a conventional score.

This distinction is established by earlier work. Step 295 found that X beat its own final plan held from the start by **56.2 points at .50** on counters (`r3830`). Step 164 correctly ordered 91% of 128 exchanges on fresh Qwen texts, yet a fixed staged rule made the same choices (`r2376`, December 27 21:53). Those records make the progressive GGA control indispensable for deciding what the new score contributes.

#### 3. Measure the decisions that can actually change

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

#### Why this beats the alternatives

#### Continuing step 322 unchanged

The current investigation is well chosen. It is already doing more to expose the limits of the method than another Qwen score sweep would have done.

However, the current ranking test samples evenly across the full distribution of forecast costs and takes each unit alone to two bits from an exact context (`code/mk322b.py`). The queue needs to order **incremental reductions in an already compressed context**. Those are different measurements. The existing test can diagnose broad failure, but a pass cannot establish that the score is useful at the allocation boundary.

The progressive GGA control and local exchanges are the shortest additions that close that gap.

#### Strongest unmeasured alternative — change what gets repeatedly quantized

The most promising competing method is to preserve a small, explicitly priced part of the recurrent update at higher precision for the heads that accumulate the most two-bit error.

ReplaySSM’s separate output and update checkpoints give a concrete published reason to test this. A complete higher-precision shadow matrix would be too costly at the current cap. The worthwhile observation is whether preserving a small amount of update information on a selected subset of heads beats simply raising those heads’ bit widths for the same bytes.

First measure the mechanism cheaply. On the same selected Nemotron two-bit heads, compare ordinary recursive quantization with an **oracle that reconstructs each fold from the exact recurrent trajectory**, while still quantizing the state used for reads. Keep the rest of the model and text fixed. Price the oracle as a diagnostic only.

If that removes at least half the excess KL attributable to the selected heads, there is a reason to develop a compact update-preservation codec and compare it against buying three-bit heads. If it removes little, the immediate two-bit representation is the stronger target. The next codec should then address its scaling or quantization levels.

I estimate under one GPU-hour for a small batched version. I rank this second because the present whole-state result does not establish that the heads actually selected for two bits suffer the same damage as the entire state. The proposed exchange test will tell us which heads and which error regime deserve that work.

#### A learned whole-plan predictor immediately

There is now a better case for reopening this than there was yesterday. `score_history.md` §E already identified the possibility that first-order errors become unreliable when most heads are low precision.

Nevertheless, random-cut fitting achieved .914 rank correlation and still produced plans with 339% more KL at one intermediate budget (`r3378`, `r3394`). Refitting retained a 15.9% end-plan improvement but hurt a six-megabyte plan by 18.2% (`r3434`). Real queues were 4.1–6.1% worse (`r3442`). Step 294 subsequently found no reproducible three-percent improvement using the large family of alternative orders (`r3803`, `r3811`, `r3823`).

The user’s proposed repeated refitting on search-selected plans remains genuinely untested. The exchange experiment is the cheapest way to establish whether this new architecture supplies sufficiently better plans for a predictor to learn.

#### Three-day interpretation and the cause of slow progress

The project has accumulated stronger evidence than the current state page makes apparent.

- **December 27–28** established a workable joint allocation and a meaningful advantage over static plans and progressive KV on a fixed state at tight caps. Much of that advantage was longer reach. The comparison with the best progressive rival at .60 was frequently unresolved.
- **December 29** established that gradual lowering and state-head identity matter on a structured long-output task. It also showed that better predictions of random plans can produce worse real schedules. Deliberately accelerating forgetting raised some completion rates while damaging puzzle formatting and other long-output behavior.
- **December 30** exhausted several plausible changes to the Qwen order, identified repeated state rounding as a major fidelity loss, and demonstrated that lower KL does not necessarily raise natural accuracy at a binding cap.
- **December 31 so far** has separated the small practical value of adjusting buffer slots from its impressive final-plan result, and identified a new failure of the score on another recurrent architecture.

**The main bottleneck has been the distance between the experiment used to choose an idea and the decision that idea must improve.** A held final plan makes a late reduction look as important as one used throughout generation. A whole-state two-bit perturbation includes expensive heads the search protects. A random-plan predictor can score well while being inaccurate near the choices of the best queue. A common-history answer can be insensitive to changes in freely generated reasoning.

The project has recognized each of these problems separately. The durable change is to make the first test of a proposed score an improvement over the strongest simple rule **at the reachable decisions where the two disagree**. Whole-state forecasts, final plans and broad rank correlations remain useful explanations. They should trigger a larger experiment once that smaller comparison has shown room.

For evaluation, I would retain Qwen MATH and ZebraLogic for natural long reasoning, KOR logic as an independent completion-sensitive task, and the interleaved counters for sustained structured content. On Nemotron, use ZebraLogic for natural answers. Its 40.4% accuracy, 99% completion and median 7,058 tokens barely meet the gate (`r4110`). The counters there are useful for numerical replay only. Falcon-H1-1.5B-Deep and Tiny-R provide additional transfer checks on fidelity, with no current basis for claims about their answer accuracy (`r4115`, `r4116`). The Falcon-H1R-7B gate started at 03:46 (`r4143`).

The new-model experiments use BF16 weights. They establish transfer of a mechanism under that setting. Generality under the charter's fixed deployment quantization and equal measured peak still needs confirmation. The shared version of the codec should also be retested on Qwen without its architecture-specific corrections, as proposed in `ideas/i19/mine.md`.

#### What would make the next six hours faster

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

#### Remaining uncertainty

At the review cutoff I found no completed aggregate result for the Nemotron rank or gradual-queue comparison. The whole-state failure is established. Its effect on the preferred allocation is still unknown. The .50 Nemotron test also covers only 4,096 generated tokens, shorter than the median successful puzzle trace, so a favorable result warrants an additional replay at the actual answer horizon before a large natural-generation campaign.

## D2 (direction)
- next: Finish r4131-r4142 (Nemotron rs322/rq322 and Tiny-R) and the Falcon-H1R-7B gate, then diagnose and fix the Mamba-2 6x-25x state-price blow-up (Contribution 1) and test Hadamard-at-fold / fine-group state quantization at 4/3/2-bit (Contribution 2) before running Nemotron answer benchmarks.
- why: The user's 02:27 goal requires a method that holds across hybrid architectures. Step 318 retired (bits, slots) for content on Qwen3.5-4B, while Step 322b immediately exposed that our first-order quadratic Fisher price over-predicts Mamba-2 state KL by 6x-25x (collapsing J/J4/Jq into nearly identical schedules on puzzles) and that Mamba-2's 3b/2b state codec loses 0.50-0.70 nats/tok where .50 cap forces 1,457+ heads to 2-bit.
- evidence: goal_sources.md:466-467; log.md 03:05 (r4072 Q-G +0.05 [-0.99, 1.09], Q-L -0.40); readfa320b.txt (r4053 U-X -1.2); read322b_nemo4b.txt (r4120 3b/2b fill .503/.701 nats/tok; r4127 meas/forecast 8b 1.12, 6b .49, 4b .15, 3b .16, 2b .04); plan322_nemo4b.json (zebra J/J4/Jq start 8b 885/885/887, end 2b 1457/1503/1457).
- test: 0 GPU-h CPU split of single-head (rs322) vs whole-state (r4120) over-prediction + bounded Fisher transform on pr322b_*.npz; 0.5 GPU-h codec test of Hadamard-at-fold and fine-group min-max at 4/3/2-bit P=9 on Nemotron 8 set-A texts (+0.2 GPU-h check on Qwen); 0.5 GPU-h rq322 rerun with calibrated state/KV rate and winning codec vs PF/GS.; cost: ~1.2 GPU-h after r4131-r4142 finish (0 GPU-h CPU diagnosis + 0.7 GPU-h codec test + 0.5 GPU-h calibrated rq322).
- decide: if rs322 rank >= 0.60 and the calibrated price + winning codec brings 6b/4b/3b forecast within [0.5, 2.0] and beats PF by >= 10% KL (CI < 1) on Nemotron, advance to ZebraLogic answers on Nemotron (and Falcon-H1R-7B if gated) alongside closing owed #2/#13 physical peak; if Hadamard/group-fold cuts Nemotron 4b/3b/2b KL >= 25% without hurting Qwen, adopt it as the unified state codec; if rs322 single-head rank < 0.60 on both Nemotron and Tiny-R, drop first-order Fisher pricing for cross-hybrid allocation and pivot to finite-difference or surrogate trajectory scoring.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish the running Step 322b/c jobs (`r4131–r4142`) and the Falcon-H1R-7B gate, then diagnose and fix the cross-hybrid breakdown just exposed on Mamba-2 (`r4127`)—both the 6×–25× state-price blow-up (Contribution 1) and the 3-/2-bit state-codec collapse (Contribution 2)—before running any Nemotron answer benchmarks.**

#### Why this is the best way forward
1. **The goal just shifted to cross-hybrid generality (`goal_sources.md`, Dec 31 02:27), and the first non-GDN model immediately exposed a real failure of our method.**
   - On Qwen3.5-4B (GatedDeltaNet), the last six hours retired `(bits, slots)` for content (`r4072`: `Q - G = +0.05 [-0.99, 1.09]`, `Q - L = -0.40 [-1.44, 0.65]`) and confirmed KOR-Bench Logic has no content gap within common reach (`r4053`: `U - X = -1.2 [-3.6, 1.2]`).
   - On **Nemotron-3-Nano-4B (Mamba-2, 21 recurrent × 96 heads + 4 attention layers)**, `fold once in 9` passes at 6-bit/4-bit (`0.35`, `0.40`, `r4120`)—though the periodic-flush buffer itself is published ([ReplaySSM, arXiv:2610.13778](https://arxiv.org/abs/2610.13778))—while **our first-order Fisher/gradient price fails its level by 6×–25×** (`r4127`, [read322b_nemo4b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read322b_nemo4b.txt)): measured/forecast whole-state KL is **1.12 (8b), 0.49 (6b), 0.15 (4b), 0.16 (3b), 0.04 (2b)** (`17.05` nats/tok forecast vs `0.701` measured at 2-bit).
2. **This inflation silently breaks the state-vs-KV exchange rate in the running real-queue test (`rq322`).**
   - Because forecast state KL (`1.3–37` nats/tok on puzzles, [r4127/log.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/runs/r4127/log.txt#L18-L25)) dwarfs KV KL (`~0.025` nats/tok) by 100×–1,500×, [plan322_nemo4b.json](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan322_nemo4b.json) gives **nearly identical schedules for `J`, `J4` (KV × 4), and `Jq` (KV × 0.25)** on ZebraLogic puzzles (`start_s` 8-bit: `885 / 885 / 887`, 2-bit: `381 / 381 / 380`; end KV 2-bit: `64 / 62 / 64`). Rule 3 (`J4`/`Jq`) therefore cannot detect a miscalibrated state/KV exchange rate on Nemotron when the state price is inflated 6×–25×.
3. **At the same time, Mamba-2's 3-/2-bit state codec is a 30× larger bottleneck than on GDN.**
   - On Nemotron-3-Nano-4B, whole-state `fill` already costs `0.101` nats/tok at 4-bit, `0.503` at 3-bit, and `0.701` at 2-bit (with `fill` saving almost nothing at 3b/2b: ratios `0.835` and `0.891`, [read322b_nemo4b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read322b_nemo4b.txt#L5-L6)), yet `.50` cap forces **1,457–1,652 of 2,016 heads to 2-bit** ([plan322_nemo4b.json](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan322_nemo4b.json)). Unlike GDN's delta-rule normalized state, Mamba-2's additive recurrence accumulates strong channel/subspace outliers (as documented in Quamba2 and BASS/HARP), which [hyb322c.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/hyb322c.py#L14-L19)'s rank-1 `r*c` scale factorization cannot absorb. Fixing this with a **hardware-friendly, architecture-general transform applied only at the periodic fold** (e.g. online Hadamard rotation along `V`/`N`—the same `D H` transform already in our KV codec—or fine group scales) directly advances Contribution 2 across both hybrid families.

#### Cheapest decisive test (~1.0–1.5 GPU-h after `r4131–r4142`)
1. **0 GPU-h (CPU, immediately when `r4131–r4142` finish):**
   - Compare `sum(single-head measured KL)` from `rs322` against `sum(single-head forecast)` and against whole-state KL (`r4120`), on both Nemotron-3-Nano-4B and Falcon-H1-Tiny-R-0.6B.
   - This separates **(i) single-head quadratic Taylor blow-up** (if individual heads already over-predict by >3×, test a bounded/damped per-fold transform such as `log(1 + 0.5 dJ^2)` on the saved `pr322b_*.npz` files) from **(ii) multi-head saturation across 2,016 heads** (if single-head levels hold while the whole-state sum saturates).
2. **~0.5 GPU-h (Nemotron 8 set-A texts, `hyb322c.py`):**
   - Test **Hadamard-rotated periodic-fold state quantization** (`D H` on `V`, and on `N`, applied only at the `P = 9` fold) and **fine-group asymmetric min-max** (group 32 along `N` or `V`, equal bytes) against `hyb322c.py`'s current `r*c` codec at 4-, 3-, and 2-bit `P = 9` (and check the winner on Qwen3.5-4B's 8 calibration texts, ~0.2 GPU-h).
3. **~0.5 GPU-h (Nemotron 8 set-C texts, `rq322`):**
   - Re-run `rq322` with the calibrated state price (or wider KV multiplier `×16 / ×64` if single-head levels hold) and the winning state codec, comparing `J` vs `PF` (strongest fixed-state progressive KV that reaches 4,096) and `GS`.

**Decision rule:**
- If single-head rank (`rs322`) passes (Spearman ≥ 0.60) **and** the bounded/calibrated price brings whole-state 6b/4b/3b forecast within `[0.5, 2.0]` (or separates `J` from `PF` by ≥ 10% KL with CI < 1 at calibrated KV/state rate), advance to **ZebraLogic answers on Nemotron-3-Nano-4B** (and Falcon-H1R-7B if its gate passes) alongside closing Qwen's owed physical-peak check (`owed #2/#13`).
- If Hadamard-at-fold or fine-group quantization cuts Nemotron 4b/3b/2b whole-state KL by ≥ 25% without hurting Qwen3.5-4B, adopt it as the unified cross-hybrid state codec (Contribution 2) before answer runs.
- If single-head rank itself fails on both Nemotron and Tiny-R (`Spearman < 0.60`), stop using first-order Fisher prices as a cross-hybrid score and pivot to direct finite-difference / surrogate trajectory scoring on the same architectures.

#### Comparison with continuing as-is and strongest unmeasured alternative
- **Vs. continuing Step 322 as-is (going to Nemotron ZebraLogic answers right after `rq322`):** Premature. Even if `J` beats `PF` in `rq322`, `J4`/`Jq` had almost no leverage on puzzles due to the 6×–25× state-price inflation, and 1,457+ heads at 2-bit (`0.70` nats/tok KL) risk collapsing ZebraLogic accuracy for a codec reason rather than an allocation reason. Spending ~1.0–1.5 GPU-h to fix price calibration and test rotated/grouped fold quantization first avoids wasting an answer campaign on a broken operating point.
- **Vs. returning to Qwen3.5-4B for `owed #1` (`fill` rivals, waiting on user Q4) or `owed #2/#13` (physical peak):** Both remain required before any final equal-memory claim on Qwen3.5-4B, but the user's 02:27 directive explicitly prioritized cross-hybrid generality now; fixing the Mamba-2 score and codec first ensures we only build the packed physical-reuse engine once for the unified method.
- **Strongest unmeasured alternative:** **Online Hadamard rotation applied only at the `P = 9` state fold** (folded directly into step 2 above, ~0.5 GPU-h). By contrast, reviving the **learned whole-trajectory predictor** (user 12-30 05:47, in [RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md) Queue) is **not worth buying now**: on Qwen3.5-4B, 81 alternative orders were within 1.1% of `X` (Steps 294/298b) and state+KV cuts are additive to 3% (`r4095`). It only becomes worth buying if `rs322`/`rq322` shows first-order ranking or additivity failing on Mamba-2.

---

#### Progress

#### Last six hours (Dec 30 21:45 → Dec 31 03:45) and what `1230-2145` (`D2 D3`) established
The researcher executed `D2 D3` thoroughly and resolved all three blockers (`B1` traced to stale `id(layout)` cache in the unit test only, `r4064`; `B2` fixed in `joint317.py`, `r4016`; `B3` kept provisional and owed as `#12/#13`), then pivoted cleanly to cross-hybrid testing after the user's 02:27 directive:

| Line / Step | Runs & Files | Result | What it settled / left open |
|---|---|---|---|
| **317d held plans (`G, S2, C2, P1+, Cl`)** | `r4017–r4029`, `r4062–r4068` ([read317h.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read317h.txt)) | `P1+ / G` `.704` (N4), `.646` (N8); `P1+ / S2` `.866 / .821`; `P1+ / pair` `1.000` (0 slots add nothing); law `(9/P)^.5` matches head prices on held end plans (`1.012 / .995`) | **Settled:** Positive slots (`≥1`) suffice; `(9/P)^.5` matches PACE's RMS factor `sqrt(1/(1-a^(2P)))` (`p160`, `pace317b.txt`). |
| **317e / 318b / 318n real queues** | `r4042–r4060`, `r4084–r4100` ([read317e.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read317e.txt), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6644-L6666)) | `Q / G` `.902` (N4), `.979` (N8) (missed `≤.92` gate); `Q / S` `.921 / .963`. Split of `G`'s KL (4K/8K): uncut 8b `.156/.264`, state cuts `.177/.096`, KV cuts `.664/.663`, interaction `+.003/-.023`. | **Settled:** Held end plans overstate gradual gains; state + KV cuts add within 3% on Qwen; KV carries 66% of `G`'s real-queue KL. |
| **318 answers (4K main + 100 new counters)** | `r4069–r4075`, `r4092–r4094` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6681-L6688)) | 4K main: `G` 58.0, `L` 61.8, `Q` 65.8, `X` 64.2 (`L-G +3.8 [2.0, 5.8]`, `Q-X +1.5 [-4.2, 7.2]`). Counters: `U` 53.9, `G` 48.0, `L` 48.5, `Q` 48.1 (`Q-G +0.05 [-0.99, 1.09]`, `Q-L -0.40 [-1.44, 0.65]`). | **Settled:** `(bits, slots)` **retired for content**; slot release is reach only (`L`), and joint slot search `Q` is not credited over deferred extension `L`. |
| **320 KOR forced answers & 321 static KOR** | `r4033`, `r4050–r4053`, `r4101–r4108` ([readfa320b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/readfa320b.txt), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6680)) | Forced answer: `U` 57.0, `X` 58.2, `G` 58.7 (`U-X -1.2 [-3.6, 1.2]`). Static KOR: `X` 51.9 vs 7.2 (`.50`, `+44.7`), 59.1 vs 48.1/37.0 (`.60`, reach only). | **Settled:** KOR Logic has no content room within common reach at `.50`; D1(a) holds on KOR as reach. |
| **322 cross-hybrid (Nemotron-3-Nano-4B, Falcon-H1)** | `r4109–r4142` ([read322b_nemo4b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read322b_nemo4b.txt), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6689-L6715)) | Uncompressed gates: Nemotron PASS (ZebraLogic 40.4%, 7,058 tok); Falcon-1.5B & Tiny-R FAIL (KL only); Falcon-H1R-7B fetching. Nemotron `fill` PASS at 6b/4b (`.35/.40`); **price level FAIL** (`.49/.15/.16/.04`). | **Left open (running):** `rs322` rank & `rq322` real queues on Nemotron (`r4135–r4142`), Tiny-R KL (`r4131–r4134`), Falcon-H1R-7B gate. |

#### Three-day arc and root cause of what holds the work back
- **Dec 28–30:** Built `X` (one greedy queue over state and KV heads), showed gradual beats static (`+22.5/+56.2` on counters, `+44.7` on KOR `.50`), closed 81 alternative orders on Qwen3.5-4B, and found that `fill` (periodic folding) cuts real-queue KL by 28–37%—yet `(bits, slots)` gave no content gain in answers because KV already dominates Qwen's real-queue KL (66%) and end plans are held briefly.
- **Root cause of the stall:** **For three days, method design was tuned to a single architecture's small-perturbation regime (Qwen3.5-4B GDN, where 4-bit state KL is `~0.003` nats/tok and the quadratic Fisher score happens to stay calibrated), while leaving both cross-architecture generality and physical memory closure deferred.** Moving to Mamba-2 immediately turned a flat, ceiling-bound Qwen problem into two concrete, high-leverage research problems: (1) first-order quadratic pricing breaks down by 6×–25× when state perturbations leave the small-error regime, and (2) raw Mamba-2 states lose 30× more KL at 4b–2b than GDN states.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Pre-flight launch faults caused ~20 failed/cancelled/killed jobs (~0.8 GPU-h direct + queue churn):**
   - `r4030` crashed at line 1 (import cleared `sys.argv`), `r4034–r4041` (8 jobs) failed immediately on an off-by-one ledger index (`p + L`), `r4043–r4049` (7 jobs, ~0.33 GPU-h) were killed after ~300 steps when the fold probe slowed steps 4–6×, `r4061` failed on wrapper recursion, `r4076–r4083` (8 jobs) were cancelled for reusing existing spec names `fT`/`fW`, `r4111`/`r4119` OOM'd on Nemotron, and `r4114` was withdrawn for a wrong first token ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6540-L6695)).
   - *Why it could happen:* 4- to 8-way batches were launched without a launcher-enforced check for spec existence, unused output names, or a 1-text timing/VRAM smoke.
   - *One change that ends it:* Make the launch wrapper refuse batch submission unless all spec files exist, no target output file exists, and a 1-text/10-step timing+VRAM smoke has passed for any new script.
2. **Post-hoc control and room fixes caught by partners (`p157`, `p158`, `p160`, `p162`, ~0.9 GPU-h rerun):**
   - `r4022–r4025` (arm `C`, ~0.4 GPU-h) used judging-text prices and had to be replaced by `C2` (`r4026–r4029`, `p157`); Step 318 counters set a `+1.5` bar for `L` when the 384 added tokens held only `+0.71` points of room (`p160`); Step 318b (`r4095–r4096`) had to be added because `r4084–r4087` lacked the uncut `fill` baseline (`p160`).
   - *Why it could happen:* Spec makers (`mk*.py`) did not assert train/test disjointness, reachable point headroom, or rival reach before submission.
   - *One change that ends it:* Add a 10-line CPU pre-flight check to every `mk*.py` asserting disjoint calibration/test IDs, rival reach > 0, and headroom > decision bar.
3. **GPU utilization and PyTorch fallback slowdowns ([gpu_use.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/review/1231-0345/gemini/gpu_use.txt)):**
   - `gs14` logged 103.0 card-hours in 24h at 57% mean utilization (2% idle, **33% slow**, up from 27%). Beside single-sequence decoding (`r4067–r4075`), Mamba-2 runs (`r4127/log.txt`, `r4136/log.txt`) fall back to slow reference PyTorch implementations because `causal_conv1d` and `mamba_ssm` are not active in the container.
   - *One change that ends it:* Enable/install the fused `causal_conv1d` and `mamba_ssm` kernels in the container before running full Mamba-2 answer benchmarks.
4. **Equal measured peak (`owed #2, #12, #13`) and `fill` rivals on Qwen (`owed #1`, waiting on user Q4):** Still open; acceptable to hold while fixing the cross-hybrid score/codec, provided no equal-memory claim is made until physical memory reuse is measured.

---

#### Material Uncertainties

- **Running Step 322b/c jobs (`r4131–r4142`) are not yet complete:** Whether single-head rank (`rs322`) passes Spearman ≥ 0.60 on Nemotron-3-Nano-4B, whether `J` beats `PF` on real queues (`rq322`), and whether Falcon-H1-Tiny-R-0.6B shows the same 6×–25× price blow-up are not yet on file.
- **Falcon-H1R-7B gate is pending:** Only Nemotron-3-Nano-4B has passed an uncompressed long-output answer gate (and barely: ZebraLogic 40.4% vs 40% bar). If Falcon-H1R-7B also fails, long-output answer verdicts on non-GDN hybrids will be limited to Nemotron ZebraLogic unless another reasoning hybrid is fetched.
- **Single-text KL repeat noise:** `r4088` established 5–7% per-text repeat noise from batch composition (<1% over 40 texts); 8-text ratios in `rq322` should be interpreted with that variance in mind.

## D3 (direction)
- next: Finish step 322 b/c, but read the real queues on Nemotron-3-Nano-4B as KL a token over time per arm; then locate the 3- and 4-bit state damage under once-in-9 (one Mamba layer at a time, four decay quartiles) and compare one-shot relative error of the state matrices with Qwen's on CPU; make the low-bit Mamba-2 state the line for contribution 2 and choose caps on that family by the CPU ledger (.60 to .80) so the state is not forced to 2 bit
- why: On Nemotron the state is most of the memory and costs about 3 bits more than on Qwen for equal damage; at 3 and 2 bit rounding once in 9 barely helps, so the loss is the representation, not accumulation; cap .50 puts 72 to 82 % of heads at 2 bit in our queue and in the static rival alike, where the first-order price is 6 to 25 times too high; on Qwen state cuts are only .10 to .18 of the KL, which is why three days of state-codec work bought no answers
- evidence: code/read322b_nemo4b.txt (r4120, r4127): once-in-9 KL .0032/.0176/.101/.503/.701 at 8/6/4/3/2 bit, ratio to every write .21/.35/.40/.84/.89, measured/forecast 1.12/.49/.15/.16/.04; plan322_nemo4b.json: J end 1,449 to 1,652 of 2,016 heads at 2 bit, PF 1,449 to 1,648, P8 reach 0; Qwen 3b+8s .0129, 2b+8s .159 (read317.txt); r4095 state cuts .177/.096 of G; r4072 Q-G +0.05 [-0.99, 1.09]; r4075 Q-X +1.5 [-4.2, 7.2]
- test: KL a token of J's last quarter from r4135 to r4142 against Qwen's 16 to 27 m nats; single-layer and decay-quartile cuts at 4 and 3 bit on 8 texts; per-head relative error at 3 and 4 bit, Nemotron against Qwen; cost: 0 GPU-h for the reading, about 1 to 1.5 GPU-h for the cuts (my estimate from r4120), CPU for the relative error
- decide: if 70 % or more of the damage sits in a tenth of the heads then the queue carries over, the floor comes from the prices and answers are run on Nemotron puzzles at the cap where J's end plan stays near Qwen's level; otherwise if relative error is far above Qwen's, test state codecs (scales, outliers, grid, or longer queue on fast heads) against the present one in the same harness, and if it is like Qwen's, state a floor a family and tell the user .50 is out of reach there

### D3: the reviewer's whole analysis (read it all before choosing)

#### Research review 1231-0345 (blind reviewer: claude)

#### Recommendation

**Keep step 322 (other hybrid families), but read it for the absolute damage each plan leaves and make the low-bit Mamba-2 state the main line for contribution 2.** The step's first numbers already show where a general method breaks, and it is neither the queue nor the rounding period.

**The finding that matters** (`code/read322b_nemo4b.txt`, r4120 to r4127; Qwen figures from last.md's quote of `read317.txt`). Whole state at one width, rounded once in 9 writes, nats a token:

| Width | Nemotron-3-Nano-4B | Qwen3.5-4B | Nemotron, once-in-9 / every write |
|---|---|---|---|
| 8 bit | .0032 | not read | .21 |
| 6 bit | .0176 | not read | .35 |
| 4 bit | .101 | not read | .40 |
| 3 bit | .503 | .0129 | .84 |
| 2 bit | .701 | .159 | .89 |

- **Nemotron needs about 3 more bits for the same damage.** Its 6-bit state costs what Qwen's 3-bit state costs.
- **At 3 and 2 bit the loss is not accumulated rounding.** Rounding less often barely helps there (.84, .89), so one rounding alone already destroys the content. The fold-once rule cannot fix that; the representation has to.
- **The cap of .50 forces exactly those widths.** In `plan322_nemo4b.json` our queue J starts at a mean of 3.9 bit (counter texts) or 5.8 bit (puzzle texts) and ends with 72 to 82 % of the 2,016 state heads at 2 bit. The static rival PF ends at nearly the same plan (1,648 against 1,652 heads at 2 bit). PM-KVQ on an 8-bit state holds 0 tokens.
- **The price's failure on level is consistent with this.** Measured over forecast is 1.12 at 8 bit, then .49, .15, .16, .04 from 6 to 2 bit. A first-order price has no ceiling while the KL flattens near .7 nats. The 6-bit miss (KL only .018) is not explained by that; it is high on four of the eight texts and not on the other four.

**Why this is the opportunity and not only a failure.** On Qwen the state is small: state cuts were .10 to .18 of G's real-queue KL (step 318 b, r4095), and three days of state-codec work bought KL but no answers. On Nemotron the state is most of the memory, so a state quantizer that wins back 1 to 2 bits at 3 to 4 bit moves the whole frontier. That is the model on which contribution 2 can be shown, and a 3-bit gap is a concrete target.

**The cheapest decisive test (about 1 to 1.5 GPU-h, my estimate from r4120's .4 h for 10 arms on 2 texts).** Three readings, the first free:

1. **Read the running real queues (r4135 to r4142) as KL a token over time, per arm**, beside the frozen ratios. Qwen's usable end plans sat at 16 to 27 m nats a token (r4017). If J's last quarter on Nemotron is above about .1, cap .50 is not an operating point on this family, and J / PF compares two broken models.
2. **Where the 3- and 4-bit damage sits.** Cut one Mamba layer at a time to 4 and 3 bit under once-in-9, plus four arms by decay quartile. E-0186 put the damage of every-write rounding in fast heads of layers 0 and 1; nothing says where it sits under once-in-9.
3. **Codec or sensitivity (CPU, on dumped states).** The one-shot relative error of a head's matrix at 3 and 4 bit on Nemotron against Qwen, same codec.

**What each outcome changes.**
- **Damage in a few layers or heads (70 % or more in a tenth of them):** the queue already protects them, the method carries over, and the floor comes out of the prices. Run answers at the cap where J's end plan stays under the Qwen level (.60 to .80 by the CPU ledger, all settled caps).
- **Damage spread, relative error far above Qwen's:** the codec is the gap (scales, outliers, grid). That is contribution 2's test on this family: candidates in the same harness against the present row-and-column scale.
- **Damage spread, relative error like Qwen's:** Mamba-2 is simply more sensitive, with no erase to ask for lost content again. The general method then has a floor a family set by price, and the user is told that .50 is not reachable there.

**Against continuing unchanged.** The frozen plan's branch for a failed price is "price horizon and size of the error against first order, on the failing heads". That studies the score in a regime where the model is already broken. The rank test and the real queues are worth finishing; the next build should not be a better price for 2-bit Mamba states.

**Against the strongest alternative, returning to Qwen for owed 1, 2, 13 (rivals under fill, measured peak).** They are needed before any equal-memory claim, but they cannot change what is built next, and the user's 02:27 word puts generality first.

**Strongest alternative nobody has measured.** For fast-decaying Mamba-2 heads the last few writes are nearly the whole state, so a longer write queue with a coarse or absent matrix may beat any matrix codec. That is step 317's (bits, slots) format, retired on Qwen for content and never priced on Mamba-2; ReplaySSM publishes the buffer itself. Reading 2 buys the observation: if the fast quartile carries the damage, price slots there before any new codec.

**One caution on models.** Falcon-H1R-7B was fetched at 03:29 because no small model with attention in every layer passes the answer gate. The user asked for small models and objected to the 9B jump on 12-30 13:44. KL-level generality on the two small Falcons plus answers on Nemotron and Qwen answers the 02:27 word without it. Tell the user before spending cards on 7B.

#### Progress

**Six hours (21:45 to 03:45).** The last choice (D2 D3) was run in full and gave clear answers.

| Step | Runs | Result | Settled or open |
|---|---|---|---|
| 317 d, held plans | r4017 | (bits, slots) at .704 / .646 of G; beats the plain swap and the common ratio | Passed, but held end plans overstate |
| 317 e, real queues | r4042 | Q / G .902 / .979; gate of .92 at both not met | Gain sits in the last 128 to 500 tokens |
| 318, main 4K .50 | r4075 | G 58.0, L 61.8, Q 65.8, X 64.2; Q − X +1.5 [−4.2, 7.2] | Reach only; nothing beats X |
| 318, counters | r4072 | Q − G +0.05 [−0.99, 1.09] | Format retired for content |
| 318 b, split | r4095 | State and KV damage add within 3 % in total | Supports one queue; not text by text |
| 318 n, law | r4088 | (9/P)^.5 prices as good as direct ones up to G's end | One pricing pass suffices; exponent matches PACE's, no claim |
| 320, forced answer | r4053 | U − X −1.2 [−3.6, 1.2] on KOR logic | KOR cannot show content loss |
| 321, static rivals | r4101 | X +44.7 at .50, +11.1 / +22.1 at .60 | Holds as reach |
| 322 a, gates | r4110, r4115, r4116 | Only Nemotron passes, on puzzles at 40.4 % (bar 40) | Falcons for KL only |
| 322 b | r4120, r4127 | Once-in-9 passes; price level fails | See above |

The unit-test failure behind last review's B1 was traced to a stale index cache in the test only (r4064); the engine is clean (r4021).

**Three days.** 12-28 built X and the baseline table. 12-29 showed right = ended and built the counters. 12-30 closed the order search and found the write rule. 12-31 closed (bits, slots) and opened other families.

**What the last direction left open.** Rivals under fill on the counters (owed 1, waiting for the user) and equal measured peak (owed 2, 12, 13). G still trails X on the main tasks (−6.2 [−12.5, 0.0]).

**Root cause of the stall: the problem was too small on the model it was studied on.** At .50 on Qwen the answers measure where the text ends, and the state is a minor share of the damage. No state codec or cut order could show there, however good. The ideas were not the weak link. The user's 02:27 word removes that limit, since Nemotron's state is 3.3 times larger against its KV (i19, Codex) and its low-bit damage is 3 bits worse.

#### Records missed, work bought twice, GPU time

- **Step 318's counter bar could not be met by reach, and this was computable before launch.** Partner p160 showed at 01:18 that the 384 added tokens hold +.71 points against a bar of +1.5; the runs had started at 00:23. About 6 GPU-h, though the main-task and content readings were still worth having. The cause is that a decide round's bar is frozen without its room line, which the 01:18 entry itself records as a standing rule broken. One change: the launch command refuses a bar without the largest attainable effect beside it.
- **About ten launches died on the lead's own scripts**, each costing minutes of cards and 5 to 20 minutes of clock:
  - r4030 (argv emptied by an import) and r4061 (wrapper recursion);
  - r4034 to r4041 (launched before the specs existed);
  - r4043 to r4049 (probe made a step 4 to 6 times slower);
  - r4076 to r4083 (spec names already on file);
  - r4111, r4112, r4119 (out of memory) and r4114 (wrong first token).
  
  One cause: arrays are queued without a one-row dry run. One change: the launcher runs one row of the first spec and checks name uniqueness before it queues the rest.
- **E-0186's Mamba-2 measurements were used.** Two of the three i19 answers cite them and the bars came from them.
- **GPU use.** gs14 shows 103 card-hours in 24 h at 57 % mean utilization, a third of it slow. The long slow spells are step 318's generation runs (r4070, r4072, r4075, one to two hours each). I cannot tell from the file whether that is shrinking batches or avoidable; 92 runs have no look on record.

#### Uncertainties

- r4131 to r4142 had no results on file at 03:36; reading 1 may already answer the regime question.
- The whole-state numbers overstate J's end plan, since the queue sends the cheapest heads to 2 bit first. That is why reading 1 comes first.
- The Qwen and Nemotron figures come from different texts and lengths; the "3 bits" gap is approximate.
- I searched for Q-Mamba and read only the search summary of its abstract (state and channel scales, 4-bit state on Mamba-2). PACE, ReplaySSM and 2611.38968 are cited from the project's files, not opened by me.
- I ran no code and wrote nothing.

Sources: [Q-Mamba, Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.551)


## The researcher's choice
{"review": "process/review/1231-0345", "time": "2026-12-31 03:51", "chosen": "own: First the running transfer test of step 322 made valid (state cuts at the fold before the bytes are needed) and widened by D1's rival: our state bytes with the published GGA head order. Read for free from it: sum of single cuts against the whole state (D2) and KL a token over time (D3). Then the low-bit Mamba-2 state codec at equal bytes (D2 and D3 agree): a Hadamard rotation at the fold and finer scales against the present row x column scale at 4, 3, 2 bit, with the per-layer / per-decay location of the damage beside it. D1's paired state against KV exchanges only if the ranks hold but J4 / Jq / JX move KL. No price correction is fitted before the ranks are read", "why": "B1 is right and fixed (sol322c.py). All three name the same new fact: at .50 about 3/4 of the state heads go to 2 bit, where rounding seldom no longer helps (.84, .89) and the first-order price is 6 to 25 x too high. The rank test already running tells single-head blow-up from saturation, so neither a predictor nor a damped price is built before it. A codec gain at 3 and 2 bit helps every plan and serves contribution 2", "test": "corrected rr322 on 8 texts: J / PF <= .90 and G2 / J; rs322 rank >= .60; then rotated / finer codec cuts whole-state KL at 3 or 2 bit by >= 25 % on Nemotron's 8 texts without loss on Qwen", "blockers": {"B1": "done: state cuts now at the last fold before the bytes are needed (sol322c.py), every plan checked token by token against the cap, 8 texts x 14 arms, none over; affected replays withdrawn or stopped and rerun (r4144 to r4151)"}}
