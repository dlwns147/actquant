# Research review 1231-0945 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-31 09:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1231-0945 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>] --blocker B1="<done: how it was resolved | what will be done: it is owed until then>" --blocker B2="<done: how it was resolved | what will be done: it is owed until then>" --blocker B3="<done: how it was resolved | what will be done: it is owed until then>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: The running Falcon answer arms cannot establish a comparison of correctly calibrated model scores because their source pricing pass has not reproduced the uncompressed model.
- evidence: E-0194/runs/r4323/log.txt: patched zero-error KL 6.8 to 11.7 nats/token versus native agreement near 1e-8. code/hy323p.py:165-168 and hy326.py:19 supply raw embeddings; eng323.py:111,143 applies the embedding multiplier. mk326.py:6-11 derives SP, J, G2 and P4-P6 from the affected price files.
- fix: Isolate the embedding multiplier with the native and patched token-ID controls, require exact-model parity on the actual pricing path, regenerate prices for all competitors, and rerun only plans that change. Preserve existing answers as observations of their original schedules.

## B2 (blocker: the running step may be invalid)
- claim: Falcon-H1R readings of steps 324 and 325, and possibly the prices behind the running step 326 plans (SP, J, G2 and the GGA+PW states of P4 to P6), come from a whole-text pass that is not the model, so 'price level too high', 'the score carries' and the step 326 comparisons cannot be read as they stand
- evidence: runs/r4323/log.txt lines 7-8: the model's own three paths agree to about 1e-8 nats a token; lines 11-14: the patched pass with no error injected is 6.8 to 7.0 and 10.3 to 11.7 nats a token from the model, modes cap and inj identical; hy324h.py:22-37 and hy323p.py:115-124 build the scan the same way
- fix: Run the zero-error pass of hy323p (price mode) and of patch2 against the model's own forward on the two texts, with Tiny-R and Nemotron as controls. If the price pass is off, retake the Falcon-H1R prices, rebuild the plans and rerun the affected arms of steps 323 Q and 326. Withdraw the level statements either way.

## B3 (blocker: the running step may be invalid)
- claim: Running Step 326 (r4317-r4322: Falcon-H1R-7B natural answers for P4, P5, P6, SP, G2, J) cannot answer its question because all six arms use schedules derived from pr322l_h1r7_0..3, which were computed on a broken forward pass with 6.97-11.7 nats/tok KL error against exact Falcon-H1R-7B, and mk326.py also leaks 4 calibration items per class into the answer set.
- evidence: runs/r4323/log.txt (exact-forward KL 6.97 on cnt|28, 11.7 on math|543 vs HF A/S 8.9e-10/-2.8e-9); code/mk326.py:6-16 (all 6 arms load pr322l_h1r7_0..3 and include sets A/B items); partner/p168.md #3.
- fix: Kill r4317-r4322 now; fix the embedding_multiplier / forward-pass parity bug in hy323p.py (verified by KL < 1e-4 in r4324); recompute pr322l_h1r7_0..3 and rq323_h1r7_a50; exclude info322_h1r7.json calibration items in mk326.py before launching clean Step 326.

## D1 (direction)
- next: Restore exact Falcon pricing parity, regenerate all affected prices and plans, then measure stored-path head selection and joint allocation on paired 16K ZebraLogic and 8K KOR answers.
- why: Stored-path replay beats GGA head selection on Qwen and Nemotron, but the strongest apparent Falcon transfer result uses a scoring pass that disagrees with the original model before compression. Repairing it can establish both generality and answer value within this window.
- evidence: E-0194 r4150, r4250, r4252, r4258: matched head-selection KL ratios .756 to .902 on Qwen and .779 to .893 on Nemotron. r4284: apparent Falcon ratio .624. runs/r4323/log.txt: native paths agree near 1e-8, patched paths differ by 6.8 to 11.7 nats/token. r4216 and r4262: little observed answer room on Nemotron.
- test: On the two r4323 traces cross native and patched forwards with token IDs and correctly scaled embeddings. Require zero-compression parity, regenerate SP, J, GGA and KV prices, compare plans, and run changed arms against G2 and the best P4/P5/P6 on held-out items at equal cap. Separate reach from accuracy within common reach.; cost: About 0.1 GPU-hours for the first diagnostic, 1.4 GPU-hours for H1R repricing based on r4270 and r4272-r4274, up to 7.8 GPU-hours for six answer arms at existing estimates, plus corrected gradual replays. Parallel execution fits the six-hour window.
- decide: If corrected SP gains at least 3 accuracy points with a paired interval above zero against G2 and the strongest fixed-state rival, replicate and verify measured peak memory. If appreciable room remains but answers do not improve, test equal-byte state-KV exchanges on compressed histories. If the class has under 3 points of observed room, close that setting for score discrimination. If parity still fails, localize the first divergent layer before further pricing.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Repair the Falcon scoring pass, then establish whether the stored-path score improves actual long answers at equal memory.** This is the strongest direction for the next six hours. The project has its first credible improvement over GGA’s head selection on two recurrent architectures. A newly completed diagnostic identifies a serious problem in the evidence from the third.

At 09:42, r4323 established that Falcon-H1R’s own whole-text and token-by-token computations agree almost exactly. The project’s patched whole-text computation differs from the original model by **6.8–11.7 nats per token before any compression**. That changes the interpretation of almost every recent Falcon score experiment.

There is a specific likely cause. The pricing code passes raw token embeddings directly into the model. Falcon-H1 applies an embedding multiplier when given token IDs, and skips that multiplication when supplied embeddings directly. The generation engine already implements this multiplier.

- `E-0194/code/hy323p.py:165–168` supplies raw embeddings for pricing.
- `code/hy324h.py:61–68` and `code/hy326.py:19` repeat that choice.
- `code/eng323.py:111,143` explicitly accounts for the multiplier.
- The [Falcon-H1 reference implementation](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/falcon_h1/modeling_falcon_h1.py), lines 1083–1087, confirms the distinction.

Verify the installed model’s multiplier and isolate this difference first. The evidence establishes a broken comparison. The multiplier is my leading explanation, pending that test.

#### The next six hours

1. **Restore exact-model agreement.** Repeat r4323 on its counter and mathematics texts with four combinations of the original and patched implementations and token IDs and correctly scaled embeddings. Compare logits before compression, including the first tokens and each quarter. Require FP32 agreement comparable to the original model’s own two paths. Check the actual gradient-enabled pricing pass as well.
2. **Recompute Falcon’s prices and compare the resulting decisions.** Regenerate the four calibration parts for Falcon-H1R, including GGA, the old score J, the stored-path score SP and KV prices. Check Tiny-R separately. Measure how many bytes change hands between heads and between state and KV, at each stage of the queue. Keep old results for any plans proved identical.
3. **Finish the natural-answer comparison with valid plans.** Use the existing 16K ZebraLogic and 8K KOR logic setup. Compare SP with G2 at identical state bytes and KV decisions, then with the best of P4, P5 and P6, which use progressive KV compression and fixed GGA+PW state allocations. Report paired accuracy, completion, memory exhaustion and accuracy after imposing the shorter competitor’s reach. Exclude calibration items from the held-out analysis.
4. **Only then decide whether a better score is needed.** If corrected SP wins against G2 and the strongest fixed-state competitor, prioritize replication and measured peak memory. If it improves distribution fidelity but leaves answers unchanged despite substantial recoverable accuracy, investigate which allocation decisions change answers. If the answer benchmark has little recoverable accuracy, move to a capable model and task combination with demonstrated room.

The original r4323 cost 0.042 GPU-hours. The four successful H1R pricing runs r4270 and r4272–r4274 took 1.37 GPU-hours together. A corrected six-arm answer comparison is budgeted at approximately 7.8 GPU-hours by the existing launch estimates, with savings for identical plans. This fits comfortably within six hours using the available parallelism.

#### What changed in the last six hours

The user’s latest research questions were particularly clear.

> "그니까 왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?"

> "네모트론만 고려하고 있는게 아니지 근데?"

The answer has improved materially since those questions. There is now a plausible general scoring idea with evidence beyond a single model. The missing result is whether it delivers better answers.

#### The previous review’s direction produced a useful discovery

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

#### The codec result is valuable but architecture-dependent

The previous review’s proposed rotation test succeeded on Nemotron. At equal bytes, rotating the state’s read axis reduced whole-state KL to .435, .349 and .576 of the existing codec at four, three and two bits. The improvement survived gradual allocation, with ratios of approximately .71–.76 across three settings.

On Qwen, the rotated deployed codec instead produced 2.24 and 2.25 times the original KL on the 4K and 8K end plans. Choosing a separate basis per head on Nemotron offered no established improvement over rotating the whole model.

This is a useful conclusion for the user’s second contribution. A general method can select a codec from calibration evidence while using different bases on different architectures. A universal rotation is unsupported. The prior-work investigation already identified relevant published rotation methods and the possibility of opposite effects across architectures (`prior/k99`, `log.md` 04:35, r4157, r4175, r4250, r4258). I found no completed comparison establishing the independent benefit of the proposed finer scales.

#### Falcon is promising, but the score experiment needs repair

The apparent Falcon-H1R result is striking. At 8K .50, SP/G2 was .624 [.526, .689] across eight texts, with SP also beating the three progressive-KV competitors on KL and reaching more tokens. Tiny-R instead gave SP/G2 of 1.100 [.998, 1.303] (`r4284`, `r4276`).

The generation and replay measurements remain observations of the particular schedules executed. The problem is attributing those schedules to scores computed on the intended model.

The diagnostic sequence makes that distinction unusually clear.

- **09:24, r4305.** Injecting the predicted storage error produced 470–920 times the measured codec damage on counters.
- **09:33, r4314.** Recomputing the error on the actual inputs received by each layer changed little. Feedback through preceding layers was insufficient to explain the discrepancy.
- **09:39, r4316.** Running the actual codec in FP32 reproduced the BF16 result. Ordinary numerical precision was insufficient to explain it.
- **09:42, r4323.** The original model’s cached and uncached computations agreed to roughly \(10^{-8}\) KL or better. Both patched modes disagreed substantially with zero injected error (`runs/r4323/log.txt`).

Consequently, the conclusion that Falcon requires a more sophisticated gradient estimator is premature. The apparent success of the original ranking and the apparent failure of more elaborate prices both need reassessment on the correct forward computation.

This affects the currently running answer comparison too. `mk326.py:6–11` loads the same price files for SP, J, G2 and the fixed-state GGA allocations used by P4–P6. The uncompressed reference remains useful. Retain generated answers as observations of their recorded plans, and regenerate the comparisons whose plans change.

#### What the preceding three days tell us

The recurring obstacle has been identifying **which part of the method can still improve the user’s actual outcome**.

On December 28, a modification that improved aggregate accuracy by 13.5 points at N8 .60 simultaneously gained 49.5 points on mathematics and lost 16.5 on puzzles. Most of the inspected puzzle losses involved output formatting (`r3326`). On December 29, the joint method improved correctly recalled counter lines by 11.1 and 7.7 points over the strongest tested progressive-KV form, yet further changes to the relative KV price produced little gain (`r3594`, `r3609`).

On December 30, the team directly tested the user’s suggestion of learning a predictor over complete plans. It found that accounting for the age of each cut mattered, but the best proposed directions returned ratios of .998 and 1.004 on fresh calibration data (`r3799`, `r3803`, `r3811`, `r3823`). The search had little demonstrated room within that action set.

The subsequent state-format investigation supplies an equally important warning. Savings predicted from held end plans largely disappeared on gradual trajectories at 8K, where the KL ratio became .979. The final counter comparison gained only 0.05 points, with an interval of [−0.99, 1.09] (`r4042`, `r4072`).

This explains why I would prioritize the stored-path result. It makes a measurable improvement over a properly identified strong rival, survives gradual schedules and appears on two recurrent families. It addresses a known weakness in modeling repeated storage. Another broad search over existing price weights has a much weaker case.

It also explains why I would insist on natural answers now. On Nemotron’s original puzzles, the old joint score achieved 37.3% against P4’s 37.7% and the uncompressed model’s 39.2% (`r4216`). On fresh large puzzles, even the uncompressed model achieved only 3.9%, leaving 1.3 points of observed room above P4 (`r4262`). Neither setting is a convincing place to demonstrate a substantial answer improvement.

Falcon-H1R offers a better opportunity. Its uncompressed gate achieved 70.6% on ZebraLogic with a median of 9,823 generated tokens, and 53.0% on KOR logic (`r4143`). The limitations should remain visible. Only 78% of puzzles ended within 16K, below the original 85% target, and KOR’s median was 2,456 tokens. Report the classes separately.

#### Where progress could be faster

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

#### Strongest alternative and the decision after this test

The strongest alternative is to **measure which state–KV exchanges actually improve decisions along a compressed trajectory**, using the real codec as the reference. This is more informative than another gradient integral if the repaired score still ranks heads well but chooses the wrong state-to-KV trade.

The existing single-head measurements and price multipliers do not settle that question. The measured single-head competitor is already recorded as owed in `log.md` at 08:46. The relevant missing observation is whether two feasible, equal-byte alternatives from the *same compressed history* reverse the predicted preference.

The cheapest test would fork four calibration histories, once early and once late, at decisions where SP and GGA disagree. Spend the same bytes either protecting the selected state heads or protecting the competing KV blocks. Measure the next 256–512 tokens and the affected answer or recall positions. Include a directly measured state-head ordering wherever the existing measurements cover those heads. I estimate 1–3 additional GPU-hours with shared prefixes and batched alternatives.

If those exchanges consistently reverse SP’s choices and the resulting queue improves held-out gradual KL by at least 10%, advance the measured correction. If the decisions agree, further modeling of absolute damage is unlikely to be the best use of this window. If the score improves KL without improving answers in a setting with room, examine the decisions associated with actual answer losses before fitting another predictor.

For the immediate answer comparison, retain the existing three-point threshold and require a paired interval above zero for a success claim. A small point estimate with a wide interval remains unresolved. Even a successful Falcon result would still require the charter’s measured peak-memory comparison and confirmation under the intended fixed-weight deployment setting. The current byte ledger and teacher-forced KL establish neither by themselves.

## D2 (direction)
- next: Freeze the state-head score at the stored-path price. Run one new answer arm on Qwen3.5-4B counters: W = queue G with state heads chosen by GGA+PW's own cost, same bytes, schedule and KV cuts, on the 100 new counter texts at .50. Before reading any further Falcon-H1R number, check the price pass and the patched whole-text pass at zero error against the model's own forward. No new price forms until both are read.
- why: The stored-path price beats GGA's head cost in KL on three of four hybrids, but no answer shows it, and puzzle answers cannot: their intervals are about 8 points and a rival with twice the KL tied on Nemotron. Counter lines give about 1 point, head order is known to matter there, and G and the uncompressed rows are on file. r4323 shows the Falcon-H1R patched pass is not the model.
- evidence: r4252 W/G 1.323, 1.109 (Qwen, KL only); r4250, r4258 S2/G2 .779, .893, .881 (Nemotron); r4276 SP/G2 1.100 [.998, 1.303] (Tiny-R); r4284 SP/G2 .624 (Falcon-H1R, prices unverified); r4216 J - P4 -0.5 [-9.3, 7.8]; r4072 Q - G +0.05 [-0.99, 1.09], uncompressed - G +3.8 [1.3, 6.7] on common lines; runs/r4323/log.txt lines 7-8 and 11-14
- test: W against G on right lines of the 100 new counter texts at .50, paired by text; cost: 1 to 2 GPU-h for W (estimate); minutes for the parity check; about 1.3 GPU-h to retake Falcon-H1R prices if the price pass shares the fault
- decide: if W - G <= -1.5 points with the interval below 0 then the score is shown in answers: add W to KOR logic and the main tasks, then Falcon-H1R; if W - G >= +1.5 with the interval above 0 then KL on given texts is not a sufficient verdict for head choice: find why before further KL-only score work; otherwise head order at this scale is worth under about a point: report the queue as the answer lever and the price as its fidelity part, stop score variants, and move to the KV share on Qwen and the low-bit Mamba-2 state

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1231-0945 (blind reviewer: claude)

#### Recommendation

**Freeze the state-head score at the stored-path price and settle it in answers with one new arm on Qwen's counters, and check the Falcon-H1R whole-text pass against the model before reading any more Falcon-H1R numbers.** Stop building further forms of the price until both are read.

The stored-path price (SP) is the state-head score that replays each head's own stored rounding. It now beats GGA+PW's published head cost in KL on three of four hybrids. No answer result supports it anywhere, and the answer tests bought so far cannot show it.

**Why Qwen's counters, and why one arm.** The arm is W: Qwen's current queue G with state heads chosen by GGA+PW's own cost, at the same bytes, schedule and KV cuts.
- **Power:** paired lines on the 100 new counter texts give intervals of about ±1 point (Q − G +0.05 [−0.99, 1.09], r4072). Puzzle answers give about ±8 (Nemotron J − P4 −0.5 [−9.3, 7.8], r4216).
- **Range:** head order matters there. Shuffled state heads cost 20 to 39 points (RESEARCH.md, step 269), and the uncompressed model leads G by 3.8 [1.3, 6.7] on lines both wrote.
- **Cost:** G and the uncompressed row are on file for those texts, so only W is new. My estimate is 1 to 2 GPU-h.
- **Not on file:** W exists only as KL on 8 puzzle texts (W / G 1.323 at 4K, 1.109 at 8K, r4252). I found no answer run of it; the "GGA price" in older Qwen checks was an older price of ours (log 06:32).

**What each outcome changes.**

| W − G on right lines | Next |
|---|---|
| ≤ −1.5, interval below 0 | First answer evidence for the score. Add W to KOR logic and the main tasks, then Falcon-H1R. |
| Within ±1.5, holding 0 | A head order 10 to 30 % better in KL is worth under about a point of content where order matters most. Report the queue as the answer lever and the price as its fidelity part. Move to the KV share on Qwen (2/3 of G's KL, r4095) and the low-bit Mamba-2 state. |
| ≥ +1.5, interval above 0 | KL on given texts is not a sufficient verdict for head choice. Find why before any further KL-only score work. |

**The Falcon-H1R check comes first because r4323 has ended and is not yet in the log.** It says the following (runs/r4323/log.txt):
- The model's own three paths agree to about 1e-8 nats a token: whole text, cached prompt then one pass, and token by token (lines 7–8).
- The project's patched whole-text pass with no error injected is 6.8 to 7.0 nats a token from the model on cnt|28 and 10.3 to 11.7 on maths 543 (lines 11–14). The two modes give identical numbers, so nothing was injected.
- That pass is the reference of steps 324 and 325 (hy324h.py:22–37, 72).
- The price pass builds its scan the same way (hy323p.py:115–124). The attention patch differs between the two files, so I cannot tell whether the prices share the fault.

What follows from it:
- **Void until re-measured:** "price 3 to 20 × too high on Falcon-H1R", the injection ratios, "closed equals open" and "price right in layers 0 to 4".
- **Provisional:** "the score carries" (SP / G2 .624, r4284) and the running answers of step 326. Their KL and answers come from the true step path and engine (engine against the transformers forward 4e-4, r4292 line 12). But the SP, old-price and GGA-cost plans, and the fixed GGA+PW states of the PM-KVQ rivals, come from prices of a pass not shown to be the model.
- **Not established by me:** that the fault is in the scan, or that Tiny-R and Nemotron are affected. On Tiny-R, injection matched the measured codec row (r4293), which suggests it works there.

#### Against continuing, and the strongest alternative

**Continuing step 326 (Falcon-H1R answers) as the deciding test.** Keep it running, but expect a tie. On Nemotron, PM-KVQ on a 4-bit GGA+PW state (P4) had twice our KL and answered level with us. The KOR half has little power: 84 of 100 answers end before the first cut (log 07:38). A tie there will say nothing about the score.

**Continuing the price-level line (steps 324, 325).** Its premise is now in doubt. The order test already showed that level is no gate for head order. What level does set is the state-against-KV rate. Measure that directly with KV price × 4 and × 1/4 arms on Falcon-H1R, as was done on Nemotron and Tiny-R; r4284 has no such arms.

**Strongest alternative nobody has measured: a queue from measured damage (owed 25, 28).** The cheapest observation is on Tiny-R, the one model where SP loses (SP / G2 1.100 [.998, 1.303], r4276). Take about 50 heads that SP and GGA order most differently, from the same lowered prefix at .60, and measure each marginal cut. That is about 0.5 GPU-h by my estimate. It tells "no room there" from "SP wrong there". I rank it second because it refines KL, which has not yet been shown to move answers.

#### Progress

**Six hours (03:45 to 09:45).** The last choice was carried out in full and produced the first real result on contribution 1.

| Step | Runs | Result |
|---|---|---|
| Blocker B1 fixed | r4144–r4151 | State cuts now at the last fold; 0 plans over the cap. |
| One queue on other hybrids, KL against PM-KVQ on GGA+PW | r4150, r4174, r4197, r4179 | Nemotron .189 (4K .50), .441 (4K .60), .089 (8K .50); Tiny-R .295 (4K .60). The frozen bar of .90 is met with wide margin. |
| Why the old price tied GGA's | r4168, r4202, r4211 | The Nemotron port priced the exact state's error. Replaying the store's own error gives rank .995 and 95 % of heads within × 2. |
| Head choice against GGA's cost, real queues | r4250, r4258, r4252, r4276, r4284 | Nemotron .779 / .893 / .881; Qwen 1 / 1.323 and 1 / 1.109; Tiny-R 1.10 (fails); Falcon-H1R .624 (provisional). |
| Rotated state basis | r4157, r4175, r4276, r4284 | Nemotron .435 / .349 / .576; Qwen 2.2 × worse; Tiny-R 1.41; Falcon-H1R .99. Published and not general. |
| Answers on Nemotron | r4216, r4262 | No room: uncompressed 39.2, ours 37.3, P4 37.7. Large puzzles: uncompressed 3.9 %. Closed. |
| Engine | r4253, r4292 | 2.5 to 3 × faster on Nemotron (1,460 to 2,471 tok/s); Falcon engine passes parity. |

The log also records at 06:25 that Qwen's price was already the stored-path one. SP is therefore a repair of the port, and r4252 is the first comparison of our Qwen price with GGA's real cost.

**Three days.** 12-28 and 12-29 built the queue and showed that gradual lowering beats fixed plans by 22 to 56 points. 12-30 closed the search over orders and found the fold-once write rule, which now holds on all four hybrids. 12-31 opened other families and found the stored-path price.

**What the last direction left open.** Contribution 2 has no general gain: the rotation helps one family and hurts two. The score has no answer evidence on any model.

**Root cause of the stall: the answer tests cannot see the lever being optimized.** Reach and schedule move answers by tens of points. Head order against GGA's moves KL by 10 to 38 %, and its effect on answers is unmeasured. Three new answer settings were bought tonight, all puzzle-type with ±8 intervals and outcomes set by where texts end. The ideas were good; the instrument was wrong for this question.

#### Records missed, work bought twice, GPU time

- **Falcon-H1R level work inside an unchecked pass.** r4275, r4288–r4291, r4305–r4308 and r4310–r4315 come to about 6 to 8 card-hours by the log's run budgets (my estimate), plus the lead's attention from 08:10 to 09:40. It could happen because the pass takes its own zero-error run as reference, so a broken pass is invisible. One change: every pass that replaces a model function prints its zero-error KL against the model's own forward on each text and stops above 1e-3. The engine test already does this.
- **Nemotron large puzzles.** Seven arms cost about 6 to 7 card-hours (estimate) and were closed by an uncompressed score of 3.9 %. The uncompressed arm alone would have closed it. Step 326 repeats the pattern: our arms started two minutes after the room arms. One change: compressed arms start after the room line is read.
- **Falcon-H1R price pass.** About 3 card-hours (estimate) ran at 1,790 s a text before the rewrite to 283 s (log 07:42). Since corrected.
- **Relaunches from memory and name faults.** r4135, r4192–r4201, r4160–r4167 in part, r4186, r4187, r4226, r4279, r4280 and r4271 cost minutes each. The cause is the one named in the last review: no one-row run at real length before an array.
- **Nearest prior work (owed 22).** QBitDelta's page shows me the title only as well; a search summary describes per-head bit allocation by output effect on Gated DeltaNet. It bears on the word "ours", not on the next test.
- **GPU use.** gpu_use.txt shows 134 card-hours in 24 h at 59 % mean utilization, 30 % slow, with 127 runs unseen. The pairing of runs and the new engine answer the user's 06:18 word in part.

#### Uncertainties

- My reading of r4323 rests on the code: with no heads switched on, the patched pass adds nothing. Two texts, one model.
- Whether W moves counter lines is unknown. The earlier codec change cut KL to about .7 and gave +1.3 [−0.3, 2.9] on common lines, so a tie is the likelier outcome. A tie is still a result.
- I ran no code and wrote nothing.

Sources: [QBitDelta, Research Square rs-12098009](https://www.researchsquare.com/article/rs-12098009/v1)

## D3 (direction)
- next: Kill running Step 326 (r4317-r4322), verify exact-forward parity (r4324/r4325), diagnose Tiny-R's SP/G2=1.10 on CPU, then cleanly re-price Falcon-H1R-7B, re-run its 8K .50 KL queue (rq323), and run the held-out 105-puzzle ZebraLogic 16K answer contest (P4-P6 room first, then SP vs G2).
- why: r4323 proved the Falcon-H1R-7B price pass had 6.97-11.7 nats/tok exact-forward KL error, invalidating pr322l_h1r7_0..3, rq323_h1r7, and all six running Step 326 arms. Stored-path pricing (SP) already beat GGA+PW in KL on Qwen (-24%/-10%) and Nemotron (-22%/-11%/-12%), and Falcon-H1R-7B ZebraLogic (70.6% uncompressed, 9.8K median tokens) is the only non-Qwen setting with enough accuracy and length to test SP in answers.
- evidence: runs/r4323/log.txt (cap/inj KL 6.97 cnt|28, 11.7 math|543 vs HF A/S ~1e-9); code/mk326.py:6-10; partner/p168.md; log.md r4252 (Qwen W/G 1.323/1.109), r4250/r4258 (Nemotron S2/G2 .779/.893/.881), r4276 (Tiny-R SP/G2 1.100, cnt|19 1.82 vs SPf/Gf 1.08), r4216/r4262 (Nemotron answers closed).
- test: 1) Verify KL(W, patched_exact) < 1e-4 on H1R/Tiny-R/Nemotron (r4324/r4325) + 0 GPU-h CPU check of SP vs SPf vs text-normalized SP on Tiny-R saved files; 2) Clean pr322l_h1r7_0..3 level check against r4203 + clean rq323_h1r7_a50 (SP/G2 <= .90, CI < 1); 3) Clean Step 326 on 105 held-out Falcon-H1R-7B puzzles (P4-P6 room >= 3, then SP - G2 >= 3, CI > 0).; cost: ~5.5-6.5 GPU-h total (~1.2 re-pricing + ~1.5 clean rq323 + ~3.0-3.5 held-out ZebraLogic 16K answers on eng323; 0 GPU-h for Tiny-R CPU check).
- decide: If clean H1R passes level, beats G2 in KL (<= .90, CI < 1) and wins held-out puzzles (>= +3 over G2, CI > 0, room >= 3), advance SP + joint queue to physical-peak closure (paged reuse in eng322d/eng323, owed #2/#13) and close owed #22/#28; if H1R KL fails or answers tie with >= 6 pts room, run Qwen 720-line counters G vs W (~1.5 GPU-h) to test SP in content answers and pivot main effort to Contribution 2 (cross-hybrid state codec) and the joint queue.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Stop the running Falcon-H1R-7B answer jobs (`r4317–r4322`, Step 326) immediately—all six arms use schedules built from a broken forward pass—then re-price Falcon-H1R-7B cleanly once `r4324`/`r4325` verify exact-forward parity, re-run its 8K KL queue (`rq323`), and run the held-out Falcon-H1R-7B ZebraLogic 16K answer contest (`SP` vs `G2` vs `P4–P6`).** In parallel (0 GPU-h on CPU), diagnose why `SP` lost to `G2` on Falcon-H1-Tiny-R-0.6B (`1.100`, `r4276`) using the already-saved price and queue files.

#### Why this is the best way forward
1. **A silent forward-pass bug invalidated the last two hours of Falcon-H1R-7B work and the six jobs running now.**
   - At `09:42`, `r4323` ([hy326.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/hy326.py)) proved that HuggingFace's unpatched cached forward (`A`) and token-by-token (`S`) match exact whole-text `W` to `~1e-9` KL, whereas **our patched forward (`hy324h.py:patch2`, identical to `hy323p.py:patch`) produces `6.97` nats/token (`cnt|28`) and `11.7` nats/token (`math|543`) KL against `W` with zero quantization** ([r4323/log.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/runs/r4323/log.txt)).
   - The researcher just launched `r4324`/`r4325` (`09:47`, `emb327.py`) to restore Falcon-H1's `embedding_multiplier` (bypassed when passing `inputs_embeds` in [hy323p.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/hy323p.py#L157)).
   - Meanwhile, **all six arms of Step 326 (`r4317–r4322`: `P4, P5, P6, SP, G2, J`) are still running on 6 of 8 gs14 GPUs** (ETA `10:55`, ~8.4 GPU-h) from [mk326.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk326.py#L6-L10), which loads `pr322l_h1r7_0..3` (computed with that 7–12 nat/tok forward bug) for `SP`, `J`, `G2`, and even `P4/P5/P6`'s GGA widths. The Falcon-H1R-7B KL queue result (`SP / G2 = 0.624`, [read323q_h1r7_a50.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read323q_h1r7_a50.txt)) also rests on those corrupted prices and must be re-run.
2. **Contribution 1 (stored-path head score) just broke through in KL on two architectures, and Falcon-H1R-7B is the only remaining non-Qwen model that can test it in answers.**
   - Replacing exact-state one-shot errors with the **stored-path codec recursion** (`SP`) beat GGA+PW's own head cost at equal state bytes and KV cuts on **Qwen3.5-4B** (`W / G = 1.323` at 4K .50, `1.109` at 8K .50, 8/8 each, `r4252`) and on **Nemotron-3-Nano-4B** (`S2 / G2 = 0.779` at 4K .50, `0.893` at 4K .60, `0.881` at 8K .50, `r4235–r4258`).
   - Nemotron's answer benchmarks are closed for scoring the head order: at .50 on 102 puzzles (`r4216`, [readan322.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/readan322.txt)), `U = 39.2%`, `J = 37.3%`, `P4 = 37.7%` (no room); on 76 fresh ≥25-cell puzzles (`r4262`, [readan323.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/readan323.txt)), `U = 3.9%`.
   - Falcon-H1R-7B is the only non-GDN hybrid with strong uncompressed long-output accuracy (`70.6%` on ZebraLogic, median `9,823` tokens, `r4143`) and a fast engine already verified (`eng323.py`, `1,197` tok/s at 128 rows, `r4292`).
3. **Resolving Tiny-R's `SP / G2 = 1.100` on CPU (0 GPU-h) guards generality before claiming the score.**
   - On Falcon-H1-Tiny-R-0.6B, `SP`'s whole-state level is calibrated (`0.72–1.57`, `r4225`), yet in real queues `SP / G2 = 1.100 [0.998, 1.303]` ([read323q_tinyr_a60.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read323q_tinyr_a60.txt)). The per-text ratios are `[1.82, 0.97, 1.10, 0.99, 1.10, 0.98, 1.01, 1.02]`, and under `SPf / Gf` (folds squared apart) `cnt|19` drops from `1.82` to `1.08`. A 0-GPU-h CPU check of whether unnormalized text averaging or cross-fold cancellation on `cnt|19` (a task absent from Tiny-R's calibration set B, [info322_tinyr.json](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/info322_tinyr.json)) explains that miss will tell us whether `SP` needs per-text normalization or fold-wise squaring (`SPf`) before re-running Falcon-H1R-7B.

#### Cheapest decisive test (~5.5–6.5 GPU-h total, fits within 6 hours on gs14)
1. **Parity gate (~0.1 GPU-h, running `r4324`/`r4325`) + CPU Tiny-R check (0 GPU-h):**
   - Confirm `KL(W, patched_exact) < 1e-4` on Falcon-H1R-7B, Tiny-R, and Nemotron.
   - On CPU, compare `SP`, `SPf`, and per-text-normalized `SP` on Tiny-R's saved `pr322l_tinyr` and `rq323_tinyr_a60` files to diagnose the `cnt|19` (`1.82×`) miss.
2. **Clean Falcon-H1R-7B prices + 8K .50 KL queue (~2.7 GPU-h):**
   - Re-run `pr322l_h1r7_0..3` with the fixed `hy323p.py` (~1.2 GPU-h at 283 s/text), check whole-state `measured / forecast` against `r4203` (`[0.5, 2.0]` at 6/4/3 bit), and re-run `rq323_h1r7_a50` (`SP, SPf, G2, J, P4–P6`, ~1.5 GPU-h).
3. **Clean Falcon-H1R-7B ZebraLogic 16K answers (~3.0–3.5 GPU-h, gated on step 2):**
   - Re-generate Step 326 specs excluding the 4 calibration puzzles (`105` held-out puzzles, per [p168.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p168.md); skip KOR or run it second since only 27/100 uncompressed KOR items exceed 4,096 tokens and 98.5% of Falcon's KL difference occurs after 4,096).
   - Run room first (`P4, P5, P6`), then `SP` and `G2` (plus `SPf` if CPU/KL shows fold-squaring beats sum-then-square).

**Decision rule:**
- If clean Falcon-H1R-7B passes the price-level check (`[0.5, 2.0]` at 6/4/3 bit) **and** beats `G2` in clean 8K KL (`SP / G2 <= 0.90`, CI < 1) **and** clears `>= +3` points over `G2` (CI > 0) with room `U - best(P4..P6) >= 3` on the 105 held-out puzzles, **advance Contribution 1 (`SP` + one joint queue) to final equal-measured-peak closure** (paged physical memory reuse in `eng322d`/`eng323` and Qwen `owed #2/#13`) and read QBitDelta (`owed #22`) + run `owed #28` (measured single-head KL rival).
- If clean Falcon-H1R-7B fails the KL gate (`SP / G2 > 0.90` or CI includes 1), or ties in answers despite `>= 6` points of room, **stop treating head ordering as an answer lever** and pivot to (a) Contribution 2 (state quantization under dynamic mixed precision) and (b) the joint state/KV queue (`SP / P4` is `0.19–0.48` across all three Mamba-2 models).

#### Comparison with alternatives
- **Vs. continuing Step 326 (`r4317–r4322`) as-is:** Invalid (Blocker B1 below). All six running arms use corrupted prices from a 7–12 nat/tok broken forward pass.
- **Vs. pivoting immediately to a new Mamba-2 state codec (Contribution 2):** Key-axis Hadamard rotation (`rcH`) is published (LinQuant, LoReS), hurts Qwen (`2.24×`, `r4175`) and Tiny-R (`1.413×`, `r4276`), and per-head basis selection (`SB / SR = 0.96`, `r4250/r4258`) did not beat one basis per model. Before inventing a new cross-hybrid state codec, we should finish the clean Falcon-H1R-7B score test that is only ~5–6 GPU-h away.
- **Strongest unmeasured alternative — testing `SP` vs `GGA` in answers on Qwen 720-line counters (`G` vs `W`) and/or the measured-single-head-KL rival (`owed #28`):**
  - On Qwen3.5-4B, `r4252` already proved `W / G = 1.323` (−24% KL, 8/8) at 4K .50 and `1.109` (−10% KL, 8/8) at 8K .50, and Qwen's 720-line counters already have proven room (`U = 53.9%`, `G = 48.0%`, `r4072`)—yet `W` (GGA head order at `G`'s state bytes under `fill`) has never been run in answers there.
  - **Cheapest observation that could change the direction:** Run `W` on the 100 new Qwen 720-line counters (~1.5 GPU-h on existing `r4072` harness, no new code) if Falcon-H1R-7B's clean KL gate fails or has `< 3` points of puzzle room; if `G - W >= +2` points on Qwen counters, Contribution 1 has a clean answer-level win on content even if Falcon puzzles are reach-dominated. (And `owed #28`, measured single-head KL per byte in the same queue, ~1 GPU-h, is worth buying once `SP` wins an answer contest, to verify `SP` isn't beaten by a simpler non-gradient single-head KL table.)

---

#### Progress

#### Last six hours (`03:45` → `09:45`) and what the last chosen direction (`1231-0345`) established
The researcher executed every piece of the `1231-0345` choice cleanly—fixing B1 (`sol322c.py`), adding GGA's head order (`G2`), testing rotated codecs, and diagnosing the Mamba-2 price failure—before losing the final two hours to the unverified Falcon-H1R-7B forward patch:

| Line / Step | Runs & Files | Result | What it settled / left open |
|---|---|---|---|
| **322b/c Nemotron (B1 fixed)** | `r4144–r4159`, `r4168–r4174`, `r4196–r4210` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6769-L6830)) | `J / PF = 0.189` (4K .50), `0.441` (4K .60), `0.089` (8K .50); FP32 single-cut rank `0.94` (BF16 floor removed `p163`'s "7× underpriced" artefact). Exact-error test (`fx322`) proved closed-loop re-rounding near the grid is `0.00–0.28×` open-loop. | **Settled:** Joint gradual queue crushes fixed-state PM-KVQ on Mamba-2; exact-state one-shot pricing fails because it ignores the stored state's own recursion. |
| **i20 Stored-path price (`SP`)** | `r4211–r4258`, `r4252` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6842-L6895)) | Nemotron single-cut rank `0.995` (held-out `0.992`, 19/22 within 2× vs 11/22 `J`, 8/22 `FQ`). Equal-byte head order `S2 / G2`: Nemotron **`0.779 / 0.893 / 0.881`** (4K .50 / 4K .60 / 8K .50); Qwen **`0.756 / 0.902`** (`W / G = 1.323 / 1.109`, 8/8 each, `r4252`). `FQ / J = 1.734`. | **Settled in KL:** Stored-path recursion (already present in Qwen's `price300.py`, discovered `06:25`) beats GGA+PW's head order on two families. **Open:** Tiny-R `SP / G2 = 1.100` (`r4276`), Falcon-H1R-7B clean rerun, and **any answer-level win over `G2`**. |
| **322d State codec rotation** | `r4157`, `r4175`, `r4250`, `r4258`, `r4276` | Key-axis Hadamard (`rcH`) cuts Nemotron KL (`0.435 / 0.349 / 0.576` whole-state; `SR / SP = 0.71–0.76` queues), **hurts Qwen (`2.24× / 2.25×`) and Tiny-R (`1.413×`)**. Per-head basis `SB / SR = 0.96` (n.s.). | **Settled:** Rotation is not general across hybrids (confirms LoReS `2611.01864`); per-head basis adds no significant gain over one basis per model. |
| **Nemotron answers** | `r4215–r4224`, `r4262–r4269` ([readan322.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/readan322.txt), [readan323.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/readan323.txt)) | 102 puzzles: `U 39.2`, `J 37.3`, `P4 37.7`, `G2 34.8`, `PF 4.4`, `GS 3.9`. 76 fresh ≥25-cell puzzles: `U 3.9%`, `SP 2.0%`. | **Settled:** Nemotron puzzles closed for scoring head order (no room over `P4` or uncompressed ceiling too low). |
| **Falcon-H1R-7B & Tiny-R** | `r4143`, `r4180–r4181`, `r4203`, `r4225–r4323` | `granite-4.0-h-micro` & `Falcon-H1-3B` fail gate. Falcon-H1R-7B ZebraLogic `70.6%` (median `9,823` tok, 78% end < 85% gate). `fill` passes on all 4 hybrids (`r4203`). **Falcon-H1R-7B price/path/queue runs (`r4270–r4315`, `r4317–r4322`) invalidated by `r4323` (`6.97–11.7` nat/tok exact-forward bug).** | **Blocked / Open:** Clean re-pricing, clean `rq323`, and clean Step 326 on Falcon-H1R-7B. |
| **Engine side line** | `r4177`, `r4227`, `r4253`, `r4292` | `eng322d` hit `1,460–2,471` tok/s (3× faster, 98% GPU busy, 883 ops); `eng323` hit `1,197` tok/s on Falcon-H1R-7B. | **Open:** Worst-case pool pre-allocation still prevents equal-measured-peak claims (`owed #2, #12, #13`). |

#### Three-day arc and root cause of where progress stalled
- **Dec 28–30:** Built `X` (one greedy queue over state and KV), proved gradual beats static (`+22.5/+56.2` on counters, `+44.7` on KOR .50), exhausted 81 order variants on Qwen, and found periodic folding (`fill`, −28–37% KL) while retiring `(bits, slots)` for content.
- **Dec 31 (`03:45–09:45`):** Moving across hybrid architectures immediately produced the project's first reproducible head-score win over GGA+PW (`−22%` to `−24%` KL at 4K .50 on both Nemotron and Qwen) by isolating stored-path codec recursion.
- **Root cause of the stall:** Two distinct bottlenecks now hold the work back:
  1. **No forward-pass parity gate on new models** turned a 1-line missing `embedding_multiplier` in `hy323p.py` into a 2-hour, ~25-run wild goose chase (`i22`, Steps 324–325) and tainted Step 326 (`r4317–r4322`).
  2. **The gap between KL wins and answer wins remains unbridged:** On Qwen, state cuts are only 10–18% of real-queue KL (`r4095`); on Nemotron, `P4` ties `J` in answers (`37.7` vs `37.3`) despite 2× higher KL; and on Falcon-H1R-7B, we still have no clean answer test. Until one clean answer benchmark shows `SP` beating `G2` (and `P4–P6` at equal measured peak), Contribution 1 remains KL-only.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Missing exact-forward parity check on Falcon-H1R-7B (`hy323p.py` / `hy324h.py` bypassing `embedding_multiplier`) — ~15–20 GPU-h lost + ~8.4 GPU-h currently burning in `r4317–r4322`:**
   - `r4270, r4272–r4274` (prices), `r4275/r4279` (scaled error), `r4280–r4285` (queues), `r4288–r4291` (path gradient), `r4295–r4308` (Fisher at 1/3), `r4310–r4316` (closed vs open), and running `r4317–r4322` (Step 326) all ran before `r4323` (`hy326.py`) checked `KL(W, patched_exact)` and found `6.97–11.7` nats/token.
   - *Why it could happen:* `hy323p.py`'s `test()` validates synthetic tensor math only, never verifying zero-quantization parity against the unpatched HuggingFace model on a real prompt+generation.
   - *One change that ends it:* Add an automatic **1-text, 128-token exact-forward parity assertion** (`KL(unpatched_HF, patched_zero_quant) < 1e-4`) at model load in `hy323p.py` (and every new-model harness) that aborts before any price or replay run if violated.
2. **Repeated OOMs, container-disk fill, and mid-flight rewrites (`~4–6 GPU-h` lost):**
   - Multi-process packing OOMs (`r4160–r4167` 3-on-1, `r4186–r4187`), 11-arm counter OOMs (`r4135`, `r4279`, `r4280`, `r4283`), 48 GB forward OOM (`r4226`), `hy322j` name-clash deaths (`r4192–r4201`), container root full (`r4271`), and `r4234/r4259–r4261` killed after ~1.5 h when `hy323p.py` made pricing 6.3× faster.
   - *Why it could happen:* Full multi-shard arrays are launched before a 1-row max-prompt-length smoke (checking VRAM, step speed, and disk).
   - *One change that ends it:* Require the launch wrapper to pass a 1-row max-prompt smoke (VRAM + tok/s + free disk) on any new script or model before fanning out shards.
3. **Calibration-item leakage into Step 326 (`mk326.py:6–16`, caught by [p168.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p168.md)):**
   - Four calibration items per class (first 3,072 tokens used in `pr322l_h1r7`) were included in `an326_*.json`.
   - *One change that ends it:* Assert disjointness from `info322_<model>.json` sets A/B inside `mk*.py` before writing specs.
4. **GPU utilization ([gpu_use.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/review/1231-0945/gemini/gpu_use.txt), [gpuwatch.log](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/gpuwatch.log)):**
   - Improved to **134.1 gs14 card-hours** at **59% mean utilization** (2% idle, 30% slow) and **9.4 Slurm card-hours** at **78%**. The `08:43–09:03` slow spells (`r4288–r4289`, 7–20% util) came from host-memory offload in `hy324.py` (fixed by recomputation in `hy324h.py`), and `eng322d`/`eng323` eliminated Python-thread bottlenecks (98% GPU busy). Note: `127` E-0194 runs have no look on record.

---

#### Material Uncertainties

- **`r4324`/`r4325` (`emb327.py`) have not yet completed:** While missing `embedding_multiplier` is the clear primary suspect for `r4323`'s 7–12 nat/tok error on Falcon-H1R-7B, if `r4324` still shows `KL > 1e-4`, the remaining mismatch in `hy323p.py:patch` (`mamba2_chunk_scan` or `eager_attention_forward`) must be isolated before re-pricing.
- **Clean Falcon-H1R-7B `SP / G2` is unknown:** The `0.624` ratio in `read323q_h1r7_a50.txt` came from corrupted prices; with clean prices, Falcon-H1R-7B could look like Nemotron/Qwen (`0.76–0.88`) or like Tiny-R (`1.10`).
- **Tiny-R `SP / G2 = 1.100` (`r4276`) is unexplained:** Until the 0-GPU-h CPU check runs, we do not know whether `SP` has a genuine cross-architecture flaw on parallel-attention Mamba-2 or an artefact of averaging unnormalized text scales / out-of-distribution `cnt|19`.
- **QBitDelta (`rs-12098009`, `owed #22`) body is still unread** and **equal measured physical peak (`owed #2, #12, #13`) is still open**; neither novelty of `SP` nor equal-memory answer claims can be finalized until both are closed.


## The researcher's choice
{"review": "process/review/1231-0945", "time": "2026-12-31 09:52", "chosen": "D1 D2 D3", "why": "All three found the wrong Falcon forward pass on their own; it was already repaired (embedding factor, KL 1e-9) and prices are being taken again, so D1 and D3 are one line and go on. D2 is taken beside it: head choice alone in answers on Qwen counters, G against GGA+PW's own head cost at the same bytes, where intervals are about 1 point and the head order is known to matter; Falcon puzzles alone would give about 8 points of interval. No new price form until both are read. Compressed Falcon arms start only after clean KL queues are read", "test": "Falcon-H1R 8K .50 queues on clean prices (SP / G2 <= .90, interval below 1), and W - G on right lines of the 100 new counter texts at .50 on Qwen (bar 1.5 points, interval off 0)", "blockers": {"B1": "done: factor put back in emb327.py, parity 1e-9 on H1R (r4324), Tiny-R and Nemotron 1e-9 (r4325); prices again r4326 to r4333 with the gate inside the price pass", "B2": "done: same repair; level statements, SP / G2 .624 and steps 324, 325 on H1R withdrawn in notebook, plan and to the user", "B3": "done: r4317 to r4322 ended unread 09:50; readan328.py tells rows with and without the calibration items"}}
