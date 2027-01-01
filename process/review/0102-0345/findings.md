# Research review 0102-0345 (1 of 1 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 01-02 03:00.
Reviewers: codex (the user stopped Gemini in every project (01-01): Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 0102-0345 <D1 | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>]` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Test late release of buffered state writes on the current every-write quantizer at .50, starting with saved-answer opportunity accounting and then matched continuations.
- why: The present schedule loses little on average inside its affordable length. An earlier matched intervention recovered correct answers by releasing state storage, but this mechanism was retired with a different rounding rule. The current codec still carries eight buffered writes.
- evidence: E-0194/log.md r4075 +3.8 [2.0,5.8] points from late release at 4K, r4072 +0.45 counter points, r5207 once-in-nine -7.25 at 8K, r5275 W4 inside-limit +1.78 [-1.17,4.72], r5372 equal-peak +5.53 [2.52,8.62], r5384 own-text divergence repeats the ranking error. code/d371.py, fc317b.py, mk179.py, mk318l.py, mk420.py. Seven buffered writes nominally release 1419264 bytes per request.
- test: After Codex and Claude jointly assess the design, compute eligible and reference-correct suffixes using the corrected per-item ledger on MATH, ZebraLogic and KOR logic. If sufficient, branch from identical every-write prefixes and compare eight fixed buffers, uniform late release and head-priced release. Verify actual memory reuse, peak, throughput and counter content.; cost: 0 GPU-hours for saved-file accounting. Estimated 1–3 GPU-hours for a continuation diagnostic if existing machinery transfers. Packed implementation and complete confirmation remain uncertain.
- decide: If the eligible-request ceiling is below three points, stop and run the early/late rounding crossover. If late release earns at least three points with a positive paired interval at equal measured peak, pursue dynamic state storage. Credit the search only if head-priced release beats uniform release at matched reach. Otherwise retain the simpler rule or close the route.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Make the state quantizer give memory back as generation approaches the limit.** Test whether the current method can release its eight buffered state writes progressively, while retaining its successful every-write rounding rule. Start with the saved answers and byte accounting. This is the strongest opportunity I see for contribution 2 in the next six hours.

The reason is unusually concrete. The current method has little demonstrated accuracy loss *within* the length it can afford. Its largest remaining loss comes from correct answers beyond that length. The project already has evidence that releasing state storage late recovers some of those answers. It retired that idea together with a different rounding rule that subsequently lost on the main tasks.

These two decisions deserve separating.

Keep W4, the existing widths, the .50 cap, individual memory limits and all three main tasks. Have Codex and Claude independently assess the proposed mechanism and each other's objections before implementation, as the user required on January 2 at 02:12–02:13.

#### What changed in the last six hours

The most useful research result is that **changing the text on which quantization damage is measured did not repair the score's two important ranking errors.**

| Question | Result | Consequence |
|---|---|---|
| Can the user's own early text improve allocation? | Steps 415–416, r5263. No repeatable advantage between two schedules by item. Pricing from a text's own history predicted 17–20% more damage than pooled prices. | There is little reason to invest in per-request recalibration using this information. |
| Does repeated encoding of buffered writes explain the state loss? | Steps 417–418, r5333, r5344, r5363. Keeping writes as written gave KL ratios of .896 and .950 under falling widths. Keeping the old grid gave .986. All three intervals included one. | Neither repair establishes a useful quantizer. The much larger benefit of folding once in nine remains unexplained. |
| Does measuring divergence on each plan's own generations solve the ranking problem? | Step 423, r5384, 03:44. Once-in-nine coding was closer to W4 by 2.05 [1.68, 2.43] millinats/token despite losing 7.25 answer points. The published state-head order was farther away by .59 [.35, .83] despite winning answers. | The new measurement reproduces the existing score's consequential mistakes. It adds no demonstrated ability to select a better schedule. |
| How much accuracy is visibly missing inside the current limit? | Step 422, r5275. Across MATH, ZebraLogic and KOR logic at .50, W4 alone led by 1.78 [−1.17, 4.72] points. Holding the starting codes led by 1.06 [−1.44, 3.59]. | A three-point improvement remains possible, but the observed average loss available to a better ordering is small. |

Step 423 did correctly order the three counter-content comparisons. That matters for the theory. It does not establish that regenerating calibration text earns anything over the cheaper existing score.

There is also an important limitation. Sampling used top-20 and top-.95 truncation. The measured log-probability difference is consequently an imperfect estimate of full reverse KL. Partner p207 caught this before the verdict, and owed 97 records the appropriate check. Keep that check before making a general claim against reverse KL. The present evidence is sufficient to deprioritize building a queue around it.

#### What the last chosen direction established

The supplied `last.md` records the December 31 decision. The project subsequently made three more decisions, culminating in `decisions.jsonl`, January 1 at 21:51. Both records matter.

The latest decision investigated shared memory and measured peak memory.

- The corrected shared-memory replay, `pool413b.txt`, found that sharing eliminated the individual memory stops affecting 28–43% of texts at .50. The ideal remaining-length allocation reduced exposure to compression substantially at 8K and 16K. This was a replay with lengths held fixed. The user had deferred this setting.
- The measured-memory work found a real discrepancy. At 4K, the old implementation occupied 24.87 GiB against 19.33 GiB for PM-KVQ despite equal accounting. The repaired implementation and lowered schedules established the comparison at actual peak.
- Step 420, r5372, 03:24, ultimately obtained **54.8% against 49.3%, a gain of 5.53 [2.52, 8.62] points**, across the three tasks at .50. The method's measured peak was no higher than the five-bit-state PM-KVQ comparison in every cell.

This is strong evidence for the combined method on Qwen3.5-4B. It also shows why longer affordable generation matters. The comparison does not identify a new score, prove that the current search is necessary, or establish a new state quantizer.

That distinction follows the user's latest instruction in `process/goal_sources.md`:

> "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임"

I would report the measured-memory result as validation of previous work and the score and quantizer findings as the research advances of this window. Neither requested methodological contribution gained a demonstrated new improvement in these six hours.

#### What three days of work have established

#### Contribution 1 — The strongest evidence concerns when to compress

The December 31 review correctly required a matched state-code control. Partner p180 then found that removing write correction alone still left two differences. Step 372 resolved this with the rivals' own nearest-rounding code.

At .50, r4928 obtained 45.4% correct counter lines against 42.1% for the strongest rival, with gains also on lines both wrote and fewer recall slips before the first program failure. At .60 the allocation advantage was unresolved.

Subsequent experiments identified a more specific mechanism.

- **Delay matters.** In r5175, lowering KV units individually as memory filled gained 2.68 [1.06, 4.25] counter points over lowering them in two batches. Changing which units were lowered at the two original times gave −.16 [−1.36, 1.01].
- **Fine ranking has weaker support.** In r5169 the KV ranking beat permutation by 3.81 points. Against the much stronger ordinary layer order, fresh draws gave only 1.25 [−1.4, 3.9] in r5165.
- **The joint schedule has a serious simple rival.** In r5263, dropping state to five bits when full and then lowering KV gained 4.12 points at 4K and lost 4.00 points at 8K against the joint schedule. The 4K advantage weakened considerably on fresh draws. Step 415 found no reliable way to choose between them by item.
- **The effect transfers imperfectly.** On Falcon-H1R, r5197 found a 3.97-point gain from delaying KV cuts in ordinary order, while the project's state-head score lost .92 points against GGA+PW despite favorable KL.

The credible contribution is a way to allocate memory gradually, with evidence that delaying damage preserves content. The stronger claim that the project's calibrated marginal prices are essential remains open.

Owed 93 is therefore important. Before crediting another score, compare against the simple executable schedule using published KV sensitivity and GGA+PW state order, without the project's price files. The previous decision reasonably deferred that run while no new score was ready.

#### Contribution 2 — The promising storage result was discarded with its unsuccessful companion

The cross-hybrid rounding investigation requested in `last.md` was productive.

Qwen favored nearest rounding across widths in r4947. At four bits, stochastic rounding incurred 23.9 times the KL under every-write coding. Nemotron also favored nearest at low widths. Falcon favored stochastic rounding strongly in KL, but its answer gain under the dynamic plan was 1.98 [−.10, 4.12] in r5240. The stored-error prediction passed its original numerical threshold in r5073 while losing to always choosing nearest on the decided Qwen and Nemotron cells.

The project appropriately withheld credit.

The subsequent state-code experiments also distinguish two mechanisms:

1. Better numerical reproduction of the state can reduce distribution error substantially.
2. That improvement can make natural generations run longer and reduce their chance of delivering an answer within the limit.

The cleanest example is r5207. Coding once every nine writes lost 7.25 [−11.8, −2.5] points at 8K .50 despite the large KL improvement. Across the tested cells, the difference among answers both plans finished was only +.68 [−.3, 1.8].

**The overlooked opportunity is in the storage occupied by those writes.**

On December 30–31, steps 317–318 investigated varying state precision and the number of buffered writes together. Step 318's simplest control kept the original schedule until memory filled, then released storage.

| Step 318, r4075, 4K .50 | Accuracy |
|---|---:|
| Eight buffered writes retained | 58.0% |
| Release storage when full | 61.8% |
| Joint search over widths and buffered writes | 65.8% |
| Older every-write method | 64.2% |

The late-release control gained **3.8 [2.0, 5.8] points** over its matched reference. It recovered 15 correct answers and lost none because the two shared their generated prefix. Joint search over storage and width remained unresolved against that simple control. The corresponding counter gain was only .45 points in r4072.

On January 1 at 02:07, owed 13 was dropped when the once-in-nine method was retired. Yet `code/joint371.py` and `code/d371.py` explicitly retain eight FP8 buffered writes in the current every-write method. The potential storage saving is consequently still present in the accounting.

I found no recorded test of late storage release on the current matched every-write method at the corrected measured peak. The old result does not establish that this combination works. It makes the question worth answering now.

#### The cheapest decisive test

#### 1. Determine the opportunity from saved answers first

Use the corrected schedules from steps 414 and 420, the exact ledger and the saved longer generations. Compute the final attainable token for each item if eight buffered writes could fall to four, two and one, with state and KV widths unchanged from the permitted menu.

`code/fc317b.py`, `code/mk179.py` and `code/mk420.py` give the relevant accounting.

- One buffered write costs 264 bytes per state head.
- There are 768 heads.
- Releasing seven writes would nominally return 1,419,264 bytes per request.
- A minimum-width KV block costs 589,824 bytes for 128 tokens.

That amounts to roughly 308 tokens continuously, or typically two to three additional blocks depending on the remaining space. The actual calculation must use each item's block boundary, retained metadata and existing slack.

Count correct longer-reference answers in precisely that interval, separately for each task and length. Also calculate the strict maximum possible gain from the number of eligible unfinished requests. Reference continuations estimate the opportunity and cannot establish a causal gain.

**Stop immediately** if even the eligible-request bound cannot support three points across the task set. If the reference estimate is small but the bound remains large, inspect actual continuations on a small matched sample before implementing a new search.

Cost is zero GPU-hours for the initial calculation.

#### 2. Test a transition that preserves the successful prefix

For requests still open at the current memory limit, retain the present method up to that point. Fold the oldest buffered writes into the state, preserve their chronological order and decay, and reclaim the released storage for the next KV block. Keep at least one buffered write initially. Step 317b exposed a severe instability without any buffer.

Compare three policies:

- Current eight-buffer method.
- Release buffers only as needed, using a common rule across heads.
- Release by head according to the predicted extra state error per byte recovered, using the existing period measurements where applicable.

The third policy is the contribution-1 test. The second is its strongest simple rival. Reuse the saved prefix exactly where possible, following `code/mk318l.py`. Generate only the additional suffix for the initial diagnostic.

Before a full claim, demonstrate that the state transition preserves the intended update, the allocator physically reuses the memory, and the transition itself fits the peak. Report added operations and measured tokens per second. The existing period-price measurements came from a different write rule, so revalidate them before using them to select heads.

The first GPU experiment should cost approximately 1–3 GPU-hours if the existing continuation machinery can be adapted. That is a planning estimate. Physical packing could take longer than the review window.

#### 3. Decide what was actually earned

- If late release gains three points with a positive paired interval at equal measured peak, the project has a credible dynamic state-storage contribution. Report how many new answers were actually correct and check counter content.
- If head-specific release also beats the common rule at matched reach, pursue the joint search contribution.
- If the common rule captures the gain, retain that simpler method and withhold credit for calibrated release prices.
- If the available suffix is too small or unreliable, close this route. Do not spend another round optimizing its distortion metric.

The existing literature check in the project already found that PACE's RMS period dependence matched the earlier fitted law almost exactly, .368 against .361 in corrected r4067. A new exponent would be a weak claim. The potential distinction is a memory-triggered state transition that actually returns storage during generation and improves answers under the same peak.

#### Why this comes before the current alternatives

**Continuing with J**, the proposed measure of how well a plan distinguishes its own final answer, is inexpensive if the saved-text implementation works. Its weakness is selection. The missing answers are precisely those for which a completed final answer may be unavailable. Step 406 found 96.8–100% accuracy among paired completions in the relevant comparisons. A score evaluated there can succeed while explaining little of the total difference.

I would authorize the small J screen only if it explicitly handles censored generations and can distinguish the disputed once-in-nine pair while retaining the correctly ordered controls. Keep the existing three-GPU-hour ceiling. Passing would justify a prediction test on independent schedules.

**The strongest unmeasured alternative is the early-versus-late rounding crossover** raised in the current i45 discussion. Step 419 found a −5.7 [−9.9, −1.5] point difference after the first state cut at 8K .50 among still-open generations. Its calculated crossover was a forecast from different histories. It did not actually switch rounding at a common state.

The cheapest causal observation is to branch from identical every-write prefixes at the first cut, with one branch continuing every-write coding and the other switching to once-in-nine. Measure completion, correct content and divergence separately. A substantial late loss would establish that the quantizer must account for the changing width regime. If it disappears, investigate the earlier accumulated history.

That experiment explains a measured failure and is my second choice. Releasing storage comes first because it offers a direct route to additional correct answers, supported by an earlier positive intervention. The crossover may explain why an inferior arm failed without improving the current one.

#### Why progress has been slow

The main bottleneck is **how candidate methods are selected after a diagnostic succeeds or fails**.

The project has repeatedly found large reductions in numerical error, spent time establishing them carefully, and subsequently discovered that they do not improve the requested outcome. Conversely, when a combined format failed, it retired a potentially useful independent mechanism within it.

Three changes would improve the next cycle.

1. **Separate the parts of each research decision.** Record the state representation, write frequency, buffered storage, release schedule and allocation score independently in the experiment summary. Step 318 and the January 1 deletion of owed 13 are the concrete reason. A negative answer on write frequency should leave a positive matched storage result available for reconsideration.
2. **Require an estimate of recoverable answers before improving a proxy.** Steps 407, 415, 416 and 422 supplied this information relatively late. Put the equivalent of `ceil422.txt` and the strongest simple rival into the facts supplied to each blind idea round. The earlier results support small average losses, with material uncertainty, rather than a universal three-point impossibility theorem.
3. **Make the existing solver and replay checks reusable.** Runs r5322–r5324 were void because replaying a finished list at a lower cap lost an attainable block and changed ordering. Partner p204 caught it seven minutes after launch. The corrected `mk414b.py` checks that an unchanged cap reproduces the original schedule and that the new one reaches the attainable limit. Those checks should live in the shared schedule builder.

GPU availability was secondary. `gpu_use.txt` estimates 27.8 lost card-hours across 136 observed card-hours in the last day, including 10.9 on `k371c.sh`, 1.9 on `k417.sh` and 1.4 on `k418b.sh`. These estimates include legitimate loading and measurement phases. The January 2 00:17 profile found that Python launched 24 layers token by token for five rows while occupying only 10 of 48 GB. The project already identified batching multiple texts as the remedy. Make that batching the default for future state replays, and reuse the existing grouped-cut implementation subject to its measured workspace charge. At 02:47 all eight local cards were busy.

The larger acceleration comes from buying fewer answers to questions whose outcomes cannot change the method.

The six-hour objective should be a clear verdict on whether the present state representation contains reclaimable memory worth three answer points, followed by a matched continuation if it does. That would directly address the user's two intended contributions without changing the task, lowering V below two bits, or relying on deliberately shortened reasoning.

