# Recommendation

**Repair the Falcon scoring pass, then establish whether the stored-path score improves actual long answers at equal memory.** This is the strongest direction for the next six hours. The project has its first credible improvement over GGA’s head selection on two recurrent architectures. A newly completed diagnostic identifies a serious problem in the evidence from the third.

At 09:42, r4323 established that Falcon-H1R’s own whole-text and token-by-token computations agree almost exactly. The project’s patched whole-text computation differs from the original model by **6.8–11.7 nats per token before any compression**. That changes the interpretation of almost every recent Falcon score experiment.

There is a specific likely cause. The pricing code passes raw token embeddings directly into the model. Falcon-H1 applies an embedding multiplier when given token IDs, and skips that multiplication when supplied embeddings directly. The generation engine already implements this multiplier.

- `E-0194/code/hy323p.py:165–168` supplies raw embeddings for pricing.
- `code/hy324h.py:61–68` and `code/hy326.py:19` repeat that choice.
- `code/eng323.py:111,143` explicitly accounts for the multiplier.
- The [Falcon-H1 reference implementation](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/falcon_h1/modeling_falcon_h1.py), lines 1083–1087, confirms the distinction.

Verify the installed model’s multiplier and isolate this difference first. The evidence establishes a broken comparison. The multiplier is my leading explanation, pending that test.

## The next six hours

1. **Restore exact-model agreement.** Repeat r4323 on its counter and mathematics texts with four combinations of the original and patched implementations and token IDs and correctly scaled embeddings. Compare logits before compression, including the first tokens and each quarter. Require FP32 agreement comparable to the original model’s own two paths. Check the actual gradient-enabled pricing pass as well.
2. **Recompute Falcon’s prices and compare the resulting decisions.** Regenerate the four calibration parts for Falcon-H1R, including GGA, the old score J, the stored-path score SP and KV prices. Check Tiny-R separately. Measure how many bytes change hands between heads and between state and KV, at each stage of the queue. Keep old results for any plans proved identical.
3. **Finish the natural-answer comparison with valid plans.** Use the existing 16K ZebraLogic and 8K KOR logic setup. Compare SP with G2 at identical state bytes and KV decisions, then with the best of P4, P5 and P6, which use progressive KV compression and fixed GGA+PW state allocations. Report paired accuracy, completion, memory exhaustion and accuracy after imposing the shorter competitor’s reach. Exclude calibration items from the held-out analysis.
4. **Only then decide whether a better score is needed.** If corrected SP wins against G2 and the strongest fixed-state competitor, prioritize replication and measured peak memory. If it improves distribution fidelity but leaves answers unchanged despite substantial recoverable accuracy, investigate which allocation decisions change answers. If the answer benchmark has little recoverable accuracy, move to a capable model and task combination with demonstrated room.

The original r4323 cost 0.042 GPU-hours. The four successful H1R pricing runs r4270 and r4272–r4274 took 1.37 GPU-hours together. A corrected six-arm answer comparison is budgeted at approximately 7.8 GPU-hours by the existing launch estimates, with savings for identical plans. This fits comfortably within six hours using the available parallelism.

# What changed in the last six hours

The user’s latest research questions were particularly clear.

> "그니까 왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?"

> "네모트론만 고려하고 있는게 아니지 근데?"

The answer has improved materially since those questions. There is now a plausible general scoring idea with evidence beyond a single model. The missing result is whether it delivers better answers.

### The previous review’s direction produced a useful discovery

The researcher corrected the premature release of state bytes by scheduling reductions at the preceding fold and checking stored widths token by token (`last.md`, 03:51 decision, `sol322c.py`). The corrected Nemotron results changed the explanation of the existing method’s success.

| Test | Result | What it establishes |
|---|---:|---|
| Nemotron, 4K, .50, J versus progressive KV with fixed state | KL ratio .189 [.160, .219] | A large advantage for the gradual joint schedule |
| GGA head order versus J at J’s state bytes | 1.02 [.92, 1.10] | The old head score earned little of that advantage |
| State and KV single-cut rank | .73 and .93 | The old score orders many cuts correctly despite large errors in magnitude |
| KV price multiplied by four or divided by four | 1.04 and 1.07 relative to J | No demonstrated large gain from changing the common rate |

Sources are `E-0194/log.md`, r4150 at 04:48 and r4168 at 05:23–05:33.

The important distinction was between the error from rounding an exact state once and the error actually present after many compressed writes. The latter can be replayed on calibration traces. The new score projects that accumulated error onto the gradients of future predictions.

This produced the strongest new result of the window.

| Model and setting | Stored-path head selection / GGA head selection, KL |
|---|---:|
| Qwen3.5-4B, 4K .50 | .756 |
| Qwen3.5-4B, 8K .50 | .902 |
| Nemotron-3-Nano-4B, 4K .50 | .779 |
| Nemotron-3-Nano-4B, 4K .60 | .893 |
| Nemotron-3-Nano-4B, 8K .50 | .881 |

These are comparisons at matched state bytes and KV cuts on eight unseen texts per setting. The Qwen tests cover puzzles only. On Nemotron at 4K .50, the one-shot FisherQuant-style calculation was substantially worse than stored-path replay, with SP/FQ of .506 [.451, .549]. This supports the proposed mechanism directly (`log.md`, r4250, r4252, r4258, 07:01–07:24).

The project also corrected an important earlier comparison at 06:32. A method previously described as GGA’s price was an older project score. The new Qwen comparison uses the actual GGA cost from `E-0128/results/p52/calib152.npz`. That correction strengthens the case for pursuing stored-path scoring.

### The codec result is valuable but architecture-dependent

The previous review’s proposed rotation test succeeded on Nemotron. At equal bytes, rotating the state’s read axis reduced whole-state KL to .435, .349 and .576 of the existing codec at four, three and two bits. The improvement survived gradual allocation, with ratios of approximately .71–.76 across three settings.

On Qwen, the rotated deployed codec instead produced 2.24 and 2.25 times the original KL on the 4K and 8K end plans. Choosing a separate basis per head on Nemotron offered no established improvement over rotating the whole model.

This is a useful conclusion for the user’s second contribution. A general method can select a codec from calibration evidence while using different bases on different architectures. A universal rotation is unsupported. The prior-work investigation already identified relevant published rotation methods and the possibility of opposite effects across architectures (`prior/k99`, `log.md` 04:35, r4157, r4175, r4250, r4258). I found no completed comparison establishing the independent benefit of the proposed finer scales.

### Falcon is promising, but the score experiment needs repair

The apparent Falcon-H1R result is striking. At 8K .50, SP/G2 was .624 [.526, .689] across eight texts, with SP also beating the three progressive-KV competitors on KL and reaching more tokens. Tiny-R instead gave SP/G2 of 1.100 [.998, 1.303] (`r4284`, `r4276`).

The generation and replay measurements remain observations of the particular schedules executed. The problem is attributing those schedules to scores computed on the intended model.

The diagnostic sequence makes that distinction unusually clear.

- **09:24, r4305.** Injecting the predicted storage error produced 470–920 times the measured codec damage on counters.
- **09:33, r4314.** Recomputing the error on the actual inputs received by each layer changed little. Feedback through preceding layers was insufficient to explain the discrepancy.
- **09:39, r4316.** Running the actual codec in FP32 reproduced the BF16 result. Ordinary numerical precision was insufficient to explain it.
- **09:42, r4323.** The original model’s cached and uncached computations agreed to roughly \(10^{-8}\) KL or better. Both patched modes disagreed substantially with zero injected error (`runs/r4323/log.txt`).

Consequently, the conclusion that Falcon requires a more sophisticated gradient estimator is premature. The apparent success of the original ranking and the apparent failure of more elaborate prices both need reassessment on the correct forward computation.

This affects the currently running answer comparison too. `mk326.py:6–11` loads the same price files for SP, J, G2 and the fixed-state GGA allocations used by P4–P6. The uncompressed reference remains useful. Retain generated answers as observations of their recorded plans, and regenerate the comparisons whose plans change.

# What the preceding three days tell us

The recurring obstacle has been identifying **which part of the method can still improve the user’s actual outcome**.

On December 28, a modification that improved aggregate accuracy by 13.5 points at N8 .60 simultaneously gained 49.5 points on mathematics and lost 16.5 on puzzles. Most of the inspected puzzle losses involved output formatting (`r3326`). On December 29, the joint method improved correctly recalled counter lines by 11.1 and 7.7 points over the strongest tested progressive-KV form, yet further changes to the relative KV price produced little gain (`r3594`, `r3609`).

On December 30, the team directly tested the user’s suggestion of learning a predictor over complete plans. It found that accounting for the age of each cut mattered, but the best proposed directions returned ratios of .998 and 1.004 on fresh calibration data (`r3799`, `r3803`, `r3811`, `r3823`). The search had little demonstrated room within that action set.

The subsequent state-format investigation supplies an equally important warning. Savings predicted from held end plans largely disappeared on gradual trajectories at 8K, where the KL ratio became .979. The final counter comparison gained only 0.05 points, with an interval of [−0.99, 1.09] (`r4042`, `r4072`).

This explains why I would prioritize the stored-path result. It makes a measurable improvement over a properly identified strong rival, survives gradual schedules and appears on two recurrent families. It addresses a known weakness in modeling repeated storage. Another broad search over existing price weights has a much weaker case.

It also explains why I would insist on natural answers now. On Nemotron’s original puzzles, the old joint score achieved 37.3% against P4’s 37.7% and the uncompressed model’s 39.2% (`r4216`). On fresh large puzzles, even the uncompressed model achieved only 3.9%, leaving 1.3 points of observed room above P4 (`r4262`). Neither setting is a convincing place to demonstrate a substantial answer improvement.

Falcon-H1R offers a better opportunity. Its uncompressed gate achieved 70.6% on ZebraLogic with a median of 9,823 generated tokens, and 53.0% on KOR logic (`r4143`). The limitations should remain visible. Only 78% of puzzles ended within 16K, below the original 85% target, and KOR’s median was 2,456 tokens. Report the classes separately.

# Where progress could be faster

**The weakest link this window was validating that a proposed explanation was being measured on the same model as the phenomenon it sought to explain.**

Round i22 reasonably investigated gradient nonlinearity given the evidence available at 08:20. The project’s prior-work check also correctly recognized that integrating gradients along a quantization displacement already had substantial precedent (`plan.md`, `prior/k102/answer.md`, `log.md` 08:46). The missing control was much cheaper than the investigation it could have redirected.

The code already contained the relevant architecture-specific behavior in `eng323.py`. The engine had its own parity tests, while the scoring programs had separate forward implementations and tests of individual mathematical operations. Those checks allowed an end-to-end discrepancy to survive. There is no need to infer that anyone deliberately ignored the engine record.

Make **zero-compression agreement against the original model a prerequisite for every new scoring implementation**, using one short trace before launching the full calibration array. Save the model revision, embedding convention, cache configuration and agreement results beside the price files. The pricing and generation programs should share the architecture adapter. This would also catch the kind of model-loading failure that caused seven FP32 attempts to fail at 05:31.

The avoidable cost is already material. The four successful H1R price jobs consumed 1.37 GPU-hours. Just six subsequent diagnostic parts, r4288–r4289, r4305–r4306 and r4314–r4315, consumed another 1.98 GPU-hours (`jobs.jsonl`). Some diagnostics were useful for localization, but their conclusions about the score are conditional on the broken forward computation. The eventual reference comparison cost about 2.5 GPU-minutes.

GPU throughput itself improved during the window.

- The Nemotron engine rose from 590 to 1,460 tokens/s at 48 rows, and measured GPU work rose from 55% to 98% of the step (`r4253`).
- Reusing the forward pass across eight gradient draws reduced Falcon pricing from 1,790 to 283 seconds per text (`r4270`).
- Host offloading left Falcon cards at 7–20% utilization. Layer recomputation replaced that approach at 08:56. The independent GPU watcher showed six cards at 93–99% at 09:43 (`code/gpuwatch.log`).
- Slurm overflow was attempted. At 06:26 the recorded expected starts were 20:52 through 00:24, so moving the pending work to gs14 was justified.

The 24-hour sample in `gpu_use.txt` still shows 134.1 gs14 card-hours at 59% mean utilization, with 30% classified as slow, and 9.4 Slurm card-hours at 78%. Sampling misses short runs and cannot establish how much of that time was recoverable. Continue the bounded engine work requested by the user. The largest immediate improvement in research throughput is to validate one small run before distributing the same assumption across every card.

# Strongest alternative and the decision after this test

The strongest alternative is to **measure which state–KV exchanges actually improve decisions along a compressed trajectory**, using the real codec as the reference. This is more informative than another gradient integral if the repaired score still ranks heads well but chooses the wrong state-to-KV trade.

The existing single-head measurements and price multipliers do not settle that question. The measured single-head competitor is already recorded as owed in `log.md` at 08:46. The relevant missing observation is whether two feasible, equal-byte alternatives from the *same compressed history* reverse the predicted preference.

The cheapest test would fork four calibration histories, once early and once late, at decisions where SP and GGA disagree. Spend the same bytes either protecting the selected state heads or protecting the competing KV blocks. Measure the next 256–512 tokens and the affected answer or recall positions. Include a directly measured state-head ordering wherever the existing measurements cover those heads. I estimate 1–3 additional GPU-hours with shared prefixes and batched alternatives.

If those exchanges consistently reverse SP’s choices and the resulting queue improves held-out gradual KL by at least 10%, advance the measured correction. If the decisions agree, further modeling of absolute damage is unlikely to be the best use of this window. If the score improves KL without improving answers in a setting with room, examine the decisions associated with actual answer losses before fitting another predictor.

For the immediate answer comparison, retain the existing three-point threshold and require a paired interval above zero for a success claim. A small point estimate with a wide interval remains unresolved. Even a successful Falcon result would still require the charter’s measured peak-memory comparison and confirmation under the intended fixed-weight deployment setting. The current byte ledger and teacher-forced KL establish neither by themselves.

```review
direction: {next: "Restore exact Falcon pricing parity, regenerate all affected prices and plans, then measure stored-path head selection and joint allocation on paired 16K ZebraLogic and 8K KOR answers.", why: "Stored-path replay beats GGA head selection on Qwen and Nemotron, but the strongest apparent Falcon transfer result uses a scoring pass that disagrees with the original model before compression. Repairing it can establish both generality and answer value within this window.", evidence: "E-0194 r4150, r4250, r4252, r4258: matched head-selection KL ratios .756 to .902 on Qwen and .779 to .893 on Nemotron. r4284: apparent Falcon ratio .624. runs/r4323/log.txt: native paths agree near 1e-8, patched paths differ by 6.8 to 11.7 nats/token. r4216 and r4262: little observed answer room on Nemotron.", test: "On the two r4323 traces cross native and patched forwards with token IDs and correctly scaled embeddings. Require zero-compression parity, regenerate SP, J, GGA and KV prices, compare plans, and run changed arms against G2 and the best P4/P5/P6 on held-out items at equal cap. Separate reach from accuracy within common reach.", cost: "About 0.1 GPU-hours for the first diagnostic, 1.4 GPU-hours for H1R repricing based on r4270 and r4272-r4274, up to 7.8 GPU-hours for six answer arms at existing estimates, plus corrected gradual replays. Parallel execution fits the six-hour window.", decide: "If corrected SP gains at least 3 accuracy points with a paired interval above zero against G2 and the strongest fixed-state rival, replicate and verify measured peak memory. If appreciable room remains but answers do not improve, test equal-byte state-KV exchanges on compressed histories. If the class has under 3 points of observed room, close that setting for score discrimination. If parity still fails, localize the first divergent layer before further pricing."}
blockers:
  - {claim: "The running Falcon answer arms cannot establish a comparison of correctly calibrated model scores because their source pricing pass has not reproduced the uncompressed model.", evidence: "E-0194/runs/r4323/log.txt: patched zero-error KL 6.8 to 11.7 nats/token versus native agreement near 1e-8. code/hy323p.py:165-168 and hy326.py:19 supply raw embeddings; eng323.py:111,143 applies the embedding multiplier. mk326.py:6-11 derives SP, J, G2 and P4-P6 from the affected price files.", fix: "Isolate the embedding multiplier with the native and patched token-ID controls, require exact-model parity on the actual pricing path, regenerate prices for all competitors, and rerun only plans that change. Preserve existing answers as observations of their original schedules."}
```