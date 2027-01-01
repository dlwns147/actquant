# Research review 0101-2145 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 01-01 21:00.
Reviewers: codex, claude (the user stopped Gemini in every project (01-01): Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 0101-2145 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>]` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Keep the fixed-memory accuracy target. At .50 combine Ot's simple state/KV schedule with published PM-KVQ sensitivity ordering and GGA+PW state ordering, removing both project prices together. Test KOR logic and 16K maths and puzzles first, with counters alongside. Prepare measured-peak checks on the current driver.
- why: The two separate ablations each retain the other project price. Their combined removal determines whether a genuinely new score is needed beyond gradual compression, which already explains most of the demonstrated benefit.
- evidence: E-0194 r5165 +2.31 [-0.4,5.0] over published KV sensitivity with the exchange rate retained. r5263 60.7/60.5/60.8 with the project KV ranking retained. r5175 delay +2.68, choice -0.16. r5240 simple gradual KV recovers 5.36 of 5.51 Falcon points. pool202.txt .50 common-reach lead over @5 +1.8 [-2.2,5.8].
- test: Build the combined control independently of project price files using mk396.py and mk406.py. Verify identical reach and cap. Compare paired graded answers, completion, common written lines and pre-failure recall. Freeze a three-point main-task threshold before reading results.; cost: Estimated 4-7 GPU-hours for the initial missing comparison, plus a short counter diagnostic and peak instrumentation. Shared-memory opportunity replay uses existing files and no GPU.
- decide: If Og gains at least three points with a paired interval above zero and the effect transfers, investigate the interaction of the two prices. If the upper limit is below three, adopt the simpler baseline and retire the necessity claim. If unresolved or completion-only, stop further order variants and calculate the opportunity from shared memory before proposing a setting change.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Keep the fixed-memory accuracy goal. Test whether the method still needs either of its own scores once the strongest simple allocation rule has both of them removed.** Start at .50 on KOR-Bench logic and the 16K main tasks. Use the existing results at 4K and 8K to interpret the outcome.

The project has established a useful result about *when* to compress. It has yet to establish that its own score or search is necessary to obtain that result. There is an inexpensive comparison missing from the last day's work that could settle this distinction.

I would make that comparison before accepting the proposed change to finding the least memory that preserves uncompressed accuracy (`process/asked.jsonl`, question 9). Changing the claim now would leave the user's central research question unanswered.

#### The decisive experiment

The current method, Og, makes three choices. It ranks state heads using GGA+PW, ranks KV units using the project's own price, and uses the project's exchange rate to decide between state and KV.

Two separate investigations have removed the last two choices **one at a time**.

| Comparison | What remained of the project's method | Result |
|---|---|---|
| Step 396, r5165 | State/KV exchange rate retained, KV ranking replaced by PM-KVQ sensitivity | Og ahead by 2.31 points [−0.4, 5.0] |
| Step 406, r5263 | KV ranking retained, exchange rate replaced by a simple schedule | 60.7 versus 60.5 and 60.8 across 4K and 8K |
| Missing comparison | Neither project's KV ranking nor exchange rate retained | Unknown |

This distinction matters. Two decisions can compensate for one another. Removing either separately can do little harm even when removing both would do substantial harm. The opposite is also possible. The entire benefit might survive with published scores and a simple schedule.

**Build the missing arm from existing code.** Take Ot's schedule from `code/mk406.py`, starting the state at eight bits and moving to GGA+PW's mean-five-bit allocation when memory first fills. Lower KV one unit at a time as needed, using the published sensitivity order implemented in `code/mk396.py`. Once KV reaches its floor, lower state heads in GGA+PW order. Keep the same state code, write frequency, prompts, caps, final reach and sampling conditions as Og.

Before dispatch, verify the state order independently of Og's saved tables. `mk404.py` currently takes the state sequence from Og. A control intended to remove both prices must be reproducible without either price file. Verify actual schedules and byte counts on every prompt.

Run KOR logic and 16K maths and puzzles first. They supply the missing task and length transfer tests without reopening the same 4K and 8K ordering experiments that i37 ended. Compare the existing Og rows with the new arm using paired items and the same task weights as step 409. Report graded accuracy, completion, accuracy when both finish, and the first decision where schedules differ. On the counters, use common written lines and recall slips before either program fails.

I estimate **4–7 GPU-hours** for the initial comparison, based on the step 404, 406 and 409 dispatches, subject to the longer 16K runtime. Run the independent cells concurrently. A 100-text counter comparison costs much less and can go alongside them.

I would freeze the following decisions before reading the outputs.

- **Og gains at least three points with a paired interval above zero, and the gain transfers beyond one class.** Pursue the interaction between the two choices. Complete the missing combinations on the winning conditions and identify the actual state-versus-KV exchanges responsible. A content gain on counters would strengthen the case considerably.
- **The simpler rule comes within three points with the upper confidence limit below three.** Adopt it as the working baseline. Retire both proprietary prices as necessary components under those conditions. This would be an important simplification of the research problem.
- **The difference remains uncertain or consists entirely of completion changes.** Keep the score claim open but stop spending on explanations of that difference. Move to the alternative below.

This is a test of whether a consequential research problem remains for the score. It does not establish that either score is optimal.

#### What changed in the last six hours

The most important progress was identifying what the current method actually buys.

#### The apparent accuracy advantage is mostly additional generation length

The completed three-task comparison includes MATH, ZebraLogic and KOR-Bench logic, as requested at 18:03. With equal weight per task, the descriptive results are as follows.

| Memory cap | Og | Strongest pooled PM-KVQ form, @5 | W4 alone | Og advantage over @5 |
|---|---:|---:|---:|---:|
| .50 | 56.7 | 49.3 | 62.7 | +7.4 [3.6, 11.1] |
| .60 | 64.0 | 61.1 | 62.7 | +2.9 [−0.7, 6.4] |

Sources are `E-0194/pool409.txt`, r5288, 20:39. These are ledger-memory comparisons on Qwen3.5-4B. The pooling was performed after individual cells were read.

The additional analysis at 21:34 materially changes the interpretation. At .50, counting Og's correct answers only within @5's own memory limit reduces its score to 51.0. Its remaining advantage is **+1.8 [−2.2, 5.8]**. Longer reach contributes 5.7 points (`pool202.txt`, r5285, p202).

There is an important exception worth protecting. The earlier 8K and 16K comparisons together gave 460 correct answers for Og against 411 for @5 within @5's reach. At 4K the count reversed to 189 versus 200, and on KOR it was 204 versus 207 (`partner/p202.md`). Pooling conceals this difference. It is one reason to test the missing simple rule on 16K and KOR before changing the goal.

At .60, Og is already close to the W4-only reference. The difference W4 minus Og is −1.3 [−4.3, 1.6]. The five-bit rival is also consistent with matching W4, at +1.5 [−1.5, 4.6]. The evidence does not establish that Og alone reaches the reference level.

The W4 runs were worthwhile as a diagnostic. They locate the remaining opportunity. They provide no new allocation method.

#### The most promising explanation for the score failed to replicate cleanly

Step 404 found an interesting reversal. Og won at 8K, while starting from a five-bit state and lowering KV first won at 4K. Step 406 then distinguished keeping the state at eight bits while memory was free from the subsequent order of compression.

The fresh draws reduced the apparent effects to +2.0 and −2.5 points. Across four draws, Og, Ol and Ot averaged 60.7, 60.5 and 60.8. When both answers ended, their accuracy differed by less than half a point (`read406.txt`, r5263, 17:30).

The decision to stop pursuing a remaining-time price was sensible. The older record independently supported caution. In step 161, fixed delay weights correctly ranked 180 of 240 exchanges, against 176 with variable horizons. On the 18 disagreements the variable horizon lost 7–11 (`partner/p198.md`, `exch161.txt`).

The conclusion should remain specific. The tests weaken the case for a more elaborate exchange rate. They leave the combined removal of both prices unresolved.

#### State quantization produced a useful negative result and one unresolved mechanism

The most informative new measurements were steps 405 and 410.

**Step 405 isolated the representation of pending writes.** On 100 Qwen counter texts, with no width reductions, the ordinary every-write rule scored 46.0, keeping the raw pending inputs while still updating the matrix every write scored 48.5, and rounding once in nine writes scored 49.5.

The raw-input change gained 2.53 points, with the simultaneous interval [−0.27, 5.24]. It delayed loss of the requested program by 66 lines [34, 99]. The gain before either program failed was only +1.1 [−0.2, 2.4] (`read405.txt`, `lost405.txt`, r5253).

This is evidence that repeatedly re-encoding pending inputs affects the stability of long generation. The fraction of the quality loss attributable to that operation remains uncertain.

**Step 410 tested a genuinely different solution.** It tried to capture the matrix's rounding residual in the stored pending writes without additional memory. The local squared error fell, but the principal correction increased downstream KL to 1.544 [1.240, 1.924] of the plain code. None of the tested alternatives passed (`read410.txt`, r5290).

That failure is scientifically useful. A code that reconstructs the state matrix more accurately in aggregate can produce less accurate model outputs. The observation that one value channel carries roughly half the squared error is a possible explanation. The two-text diagnostic and its infinite normalized values in several cells leave the mechanism unconfirmed (`r5300`, `r5301`, p201).

Step 412's additional scale fitting also remains unresolved. Two extra fits gave .798 [.613, 1.039] of the original KL and eight gave .787 [.571, 1.084]. A single counter text accounted for much of the magnitude. Keeping the published codec was the right decision (`read412.txt`, r5314).

#### What the previous review's chosen direction established

The previous choice was well executed in its most consequential parts.

- **Correction-free allocation.** At .50, O without the write correction still beat all four PM-KVQ forms. The subsequent fully plain control removed dither and read-shaped rounding too. It retained +3.32 points [0.90, 5.81] against the strongest rival and +2.90 [0.34, 5.39] on common lines. Its first-error result was sensitive to one text. At .60 the plain allocation advantage was unconfirmed (r4866, r4869, r4928).
- **Falcon head ordering.** With uniform stochastic rounding and matched width counts, the stored-path score achieved .835 [.772, .963] of GGA's KL. The coupled puzzle experiment subsequently yielded only +0.5 accuracy points [−5.0, 6.0] (r4925, r4985). A real prediction improvement survived the control. Its answer value remains unknown.
- **Cross-hybrid rounding.** Qwen favored nearest rounding at every held width tested under both write frequencies. At every write, stochastic rounding raised KL by factors of 1.58, 2.64, 23.9, 25.9 and 12.9 at 8, 6, 4, 3 and 2 bits. This sharply distinguishes Qwen from Falcon (r4947). The proposed stored-path predictor got 9 of 11 decided cells right, while always choosing nearest got all 11 in that evaluation (r5073). The full proposed selector, published-mask and exact-scale comparison was discontinued at i29. The general explanation for the architecture reversal therefore remains open.

Most importantly, subsequent controls located the source of the .50 counter advantage. Delaying KV reductions until each is needed earned +2.68 [1.06, 4.25] points and +3.21 [1.80, 4.60] on common lines. Changing which units went down while keeping the timing matched earned −0.16 [−1.36, 1.01] (`read399_when.txt`, r5175).

Falcon independently supports the same interpretation. Under stochastic rounding, the joint schedule gained 5.51 points over P4s. A fixed four-bit state with gradual KV lowering already recovered 5.36 of them (`read403.txt`, r5240).

**The strongest replicated discovery is that the timing of KV compression matters for preserving long generated content across two hybrid architectures.** The project should retain this discovery while being careful about novelty. [Downshift](https://arxiv.org/abs/2612.18060) already adapts the KV precision of running requests to memory pressure. Its serving objective, precision range and action granularity differ. Simply delaying KV compression cannot carry the project's novelty claim.

#### Why progress has been slow

The preceding three days reveal a recurring problem in how the project chooses its next experiment.

On December 29, adding forgetting or changing when slow state heads lost precision produced large accuracy changes, often through completion. On December 30, the project tested approximately 80 real queues without finding a three-percent KL improvement over its existing search. Rounding once in nine writes then gave a much larger improvement. On December 31, the stored-path score and stochastic rounding produced strong KL gains on another architecture.

The January 1 answer experiments overturned much of the implied ranking.

- The project's head ordering beat GGA+PW on fixed-text KL, yet lost 6.2 accuracy points at 8K in r5083. The matched KL ratio favored the project's order by a factor of 1.70 on long texts in r5109.
- Rounding once in nine writes reduced long-text KL to .386 of every-write rounding in r4999. On the main generation tasks it lost three points pooled, including 7.25 at 8K .50 in r5207.
- The new residual correction reduced state error while increasing KL in r5290 and r5300.

The research is encountering **two successive failures of its prediction targets**. Aggregate state error can misrank codecs, and reference-text KL can misrank generated-answer methods. At the same time, the practical benefit of simple delayed compression has grown clearer.

The root cause is that the project continues to assess individual ideas against a moving composite method. It has rarely asked how much remains once all successful simple replacements operate together. The strongest existing evidence against the present scores is distributed across separate controls. Each individual negative result has prompted another explanation of the original method.

The concrete process change I would make is to maintain **one executable, simplest competitive baseline**. Whenever a simpler published choice survives a matched comparison, incorporate it into that baseline and measure the residual opportunity before opening another method round. Require each new score or codec to identify the actual decisions it changes against that baseline and the answer loss those decisions could plausibly recover.

This would implement the intent of `prompts/gap.md` and the user's January 1 18:59 request more directly than another unrestricted round of ideas.

#### The strongest alternative

**Investigate joint allocation across requests sharing a fixed memory pool.** This is the most promising way to create a genuinely consequential allocation decision if the simple single-request rule survives.

The reason is structural. At the present .50 cap, almost every useful unit eventually reaches its minimum width. At .60, the existing answers are already close to W4 alone. Across requests of different realized lengths, the decision changes. A short request may release memory before another request needs a costly state or KV reduction. A good allocator could exploit this without changing the allowed head-level units.

There is already evidence of useful variation. `room76.txt` reports that fresh uncompressed draws end inside the .50 limit for 70.6%, 76.4% and 83.4% of items in the three length classes. These differ substantially from the draws used to select the items. A scheduler that assumes the original selected length is reliable would make poor decisions.

The cheapest observation costs **zero GPU-hours**. Replay the saved completion lengths and exact block ledgers under a shared pool within each length class, preserving the sum of the current per-request caps. Compare:

1. Independent caps.
2. Immediate reuse of finished requests' memory, with equal treatment of the remaining requests.
3. An oracle that knows the saved completion lengths and can avoid unnecessary compression.

Include the same allocation flexibility for the PM-KVQ control. Count correct saved answers whose required lengths become feasible, the number of avoided state and KV reductions, and when memory pressure actually occurs. Use several fixed arrival permutations and report sensitivity to them.

This is a conditional opportunity calculation. Different compression trajectories can change the answers and lengths, so it cannot establish an accuracy gain.

If simple sharing eliminates nearly all pressure, the scope for a new score is small there too. If the oracle recovers at least three additional points beyond simple sharing and there are recurring state-versus-KV decisions, present that evidence to the user before changing the serving setting. The corresponding research question would be how to price irreversible state and KV reductions against uncertain future releases of memory.

This ranks second because the user has yet to select that setting, and the active single-request comparison still has one consequential missing control. The existing proposal to change the target to minimum memory ranks third. Two cap measurements cannot identify the minimum, and the @5 rival has yet to be shown worse than the reference at .60.

#### Time, evidence and execution

The latest utilization record is encouraging. `gpu_use.txt` records 150.0 gs14 card-hours at 82% mean utilization and 14.9 Slurm card-hours at 88% over the preceding day. The previous review reported 68% on gs14. Estimated lost card-hours fell from 53.7 to 27.1 there. These estimates include legitimate loading and other low-utilization phases, and the sample misses 214 E-0194 runs.

Three changes would improve turnaround further.

1. **Move the opportunity calculation ahead of implementation.** Step 411 was stopped after p201 corrected the proposed one-bit saving. Keeping scales and the pending queue saves 2,048 bytes per head. Even all 768 heads buy only 384 tokens. The measured opportunity from 256 additional tokens was 4.75, 1.25 and 0.50 points on the three existing .60 trajectories. The original arithmetic was accepted before checking the executable ledger. Make the byte calculation and saved-answer count an automatic part of each proposed format experiment. The correction also preserves the distinction between an opportunity estimate and a proven ceiling.

2. **Reuse the fast replay implementation.** `k410.sh` ran near 39% utilization and `k412c.sh` near 38%. Both were treated as one-off diagnostics, yet both performed recurrent replay through Python on adjacent experiments. Put the shared replay loop below future codec experiments and benchmark the first long text before dispatch. By contrast, r5069 already reduced state-cut time from 155 to 31.9 milliseconds and raised step utilization from 72.5% to 82.6% with output parity. The measurement at r5001 also showed that eliminating apparent upload waits gained only 1.6%. The engineering priority should follow those measurements.

3. **Separate a pending change of goal from work needed under either goal.** The GPUs were intentionally released around 20:55 after step 412. There is no evidence of a large preventable allocation delay in this six-hour window. There was still useful preparation available. Both the present accuracy claim and the proposed least-memory claim require measured peak. Step 276d measured the earlier X implementation at 14.62 GiB against 14.54 GiB for @5 at 4K with 100 texts (r3699). That result predates the current plain-code driver and cannot certify Og. Port `mem276d.py` to the current driver and its strongest rival, measure the actual allocation through transitions, and obtain separate uninstrumented throughput measurements. Start at 4K .50, where a few blocks have the largest answer impact. Charge any excess to the schedule before validating accuracy. Truncating existing answers alone cannot reproduce earlier compression decisions.

The original-code audit also made real progress. The asymmetric state codec and PM-KVQ solver were checked against their originals. GGA+PW remains a paper reconstruction, and the public PM-KVQ layer pairing differs in six .60 cells (`pair368.txt`, owed 91). None of those pairing differences affects .50. This supports prioritizing .50 for the next scientific test.

I found no consequential evidence that the researcher deliberately disregarded a prior result. The main missed opportunity was combining the controls already obtained in steps 396 and 406. It is a problem of applying the evidence together.

The project has made a defensible advance in understanding gradual compression. It has yet to demonstrate a novel score, a superior dynamic state codec, or the required advantage at equal measured peak memory. The next six hours should determine whether the first of those remains necessary in the current setting.

## D2 (direction)
- next: Size the shared-pool setting on the idle cards with the existing engine: a CPU pool simulation on saved W4 lengths gives each text a cap curve at .60 of pooled bytes; run arm E (equal ratio from the first token) and arm H (bytes by true remaining length, oracle) on 8K maths, 8K puzzles and KOR logic. Run owed 91 beside it. Put the result to the user with question 9.
- why: The one-text setting has no room for a score or state code: .60 is level with uncompressed state and KV, .50 is the 2-bit floor, and three order rules are level. In one text all units share one remaining length, so order is second order; in a pool remaining length differs by orders of magnitude and the state dominates young texts. Question 9's advised claim change yields no score and is not exclusive against PM-KVQ on @5.
- evidence: pool409.txt: W4 - method -1.3 [-4.3, 1.6] at .60, +6.0 [2.8, 9.1] at .50, method - @5 +2.9 [-0.7, 6.4], W4 - @5 +1.5 [-1.5, 4.6]; read407.txt: room -1.17 [-4.08, 1.75], cuts +0.83 [-1.96, 3.67]; r5263: 60.7 / 60.5 / 60.8; step 399 WHEN +2.68, WHICH nothing; step 295 +22.5 / +56.2; r4463 static 54.5; read410.txt; pool202.txt +1.8 [-2.2, 5.8]; CHARTER G-31; goal_sources 12-28 10:46; arXiv 2612.18060 abstract
- test: W4 alone - E and H - E, right at target length, paired items, 200 x 2 draws on maths and puzzles, 208 x 2 on KOR logic, bar 3 points; cost: about 6 to 8 GPU-h plus a CPU table maker; owed 91 about 3 GPU-h (reviewer's estimates)
- decide: if H - E >= 3 with the interval above 0 then ask the user to bring the pool forward and build the batch cap with Downshift's rule as rival and an estimated remaining length; if W4 alone - E < 3 then the pool is closed and the least-memory claim is what remains; otherwise (E loses, H does not help) tell the user the loss is exposure no reallocation returns

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 0101-2145 (blind reviewer: claude)

#### Recommendation

**Stop looking for a score or a state code inside the one-text setting. Size the setting the charter itself names, memory shared by a batch of texts, on the idle cards now, and put that number beside question 9.**

The one-text problem is closed by the project's own measurements, not by a missing idea.

- **At .60 nothing is left to win.** W4 alone minus the method is −1.3 [−4.3, 1.6] over the three tasks (`pool409.txt`). Removing all cuts returns −1.17 [−4.08, 1.75] (`read407.txt`).
- **At .50 the loss is bytes.** W4 alone minus the method is +6.0 [2.8, 9.1], but cuts inside the wall cost +0.83 [−1.96, 3.67]. The wall is the 2-bit floor, which no choice moves.
- **Order does not matter.** Three rules score 60.7 / 60.5 / 60.8 over four draws (step 406, r5263). Our head price lost to GGA's (step 383). Only delay earned anything (step 399, +2.68 lines), and delay is published (Downshift).

**Why which-unit never mattered.** A cut's damage grows with the tokens generated after it (step 294 test 0b rebuilt the real KL to .974 from cut ages). In one text every unit shares the same remaining length, so once cuts are delayed, prices differ only in second order. That is my reading of the record, not a measured result.

**Why a shared pool changes this.**

- **The first-order factor becomes a choice.** Texts differ in remaining length by orders of magnitude, and lowering is irreversible. Whose unit goes down is then the largest term in the price.
- **The state matters there.** By my arithmetic from the bytes in `ideas/i40/claude/answer.md`, an 8-bit state is about 15 MB, roughly 1,650 tokens of 4-bit KV. A young text is mostly state.
- **The room is large on file.** The same end widths held from the start cost 22.5 and 56.2 points of right lines on counters (step 295). The static row is 54.5 against about 75 at 4K .60 (r4463). In a full pool texts live under pressure from birth.
- **It is inside the goal.** Charter G-31 says memory "grows with batch x length". The user put it off on 12-28 10:46 ("나중에 확장할 일이지"), before steps 406 to 408 existed.
- **The published rival lives there.** I opened the Downshift abstract: shared engine, KV only, judged on SLO misses, no recurrent state, and no stated rule for whose cache is lowered.

**Cheapest decisive test (about 6 to 8 GPU-h, my estimate).** It assumes the engine accepts per-text cut tables, as the "291 tables" of step 406 suggest.

1. Simulate a full pool on the CPU from saved W4 text lengths, at .60 of the pooled uncompressed bytes.
2. Turn each text's share into a cap curve, then into tables for the existing engine.
3. Run two arms on 8K maths, 8K puzzles and KOR logic: E gives every text the same ratio from its first token; H gives bytes by true remaining length, as an oracle.

| Outcome | What it changes |
|---|---|
| W4 alone − E under 3 | Pressure from birth is free too. The pool is closed, and the least-memory claim of question 9 is all that is left. |
| H − E at least 3, interval above 0 | The pool has room for a score. Ask the user to bring it forward, then build the batch cap with Downshift's rule as rival and a remaining-length estimate in place of the oracle. |
| E loses and H does not help | The loss is exposure that no reallocation returns. Tell the user so. |

**Against continuing (wait for question 9).** The question advises changing the claim to "least memory at level answers". Three things weigh against it:

- It yields no score or quantizer, as its own text admits.
- It is not exclusive: the method leads PM-KVQ on @5 at .60 by +2.9 [−0.7, 6.4], and W4 alone leads @5 by +1.5 [−1.5, 4.6].
- It needs the .70 runs the user put off, and measured peak.

Seven questions are open in `status.txt`, and question 2 waited 2.5 days. Waiting may idle eight cards for a long time.

**Strongest unmeasured alternative.** Codex's 2×2 of the write rule before and after the first state cut (i40, 12 to 24 GPU-h). Every measured difference between the two write rules was in endings (r5207), so I would not buy it. Owed 91 (about 3 GPU-h) is worth running now: it decides whether question 9's first option is exclusive, and it is rival fidelity the user already ordered.

#### Progress

**Six hours.** Every open line inside the setting was closed or bounded:

- Stochastic rounding on Falcon: +1.60 [0.18, 2.93], under the bar (step 403).
- Joint queue against a plain rule: open, then level (steps 404, 406).
- Write rule: +2.53 and +0.98, not split (step 405).
- KOR logic: no lead over @5 or @6 at .50, no lead at .60 (step 409).
- Residual correction: all six arms fail, four shown worse (step 410, `read410.txt`).
- More scale fits: .798 [.613, 1.039], bar not met (step 412).
- The .50 lead over @5 inside its own memory limit: +1.8 [−2.2, 5.8] (`pool202.txt`).

Nothing has run since 20:48.

**Three days.** The order search was exhausted (step 294). Once-in-9 storing was adopted, then dropped from the method. The stored-path price reached its KL ceiling and was retired. The rivals were rebuilt against their original code. The method is now published parts: delay, GGA's head cost, and a falling state that buys reach only.

**Last direction.** `last.md` here is review 1231-2145, although the log records three later reviews, so I judged from the log. Its tests are read: X leads all four rivals on counters; O passes at .50 but not at .60; the rounding line was closed by round i29.

**Root cause.** The problem as set is too small. With a 4-bit start and a 2-bit floor, .50 is the floor by construction and .60 is already lossless on these tasks. There was never 3 points for a score to win.

#### Record missed

**The ceiling was measured last.** The W4-only row cost about 5 GPU-h. It was owed from 12-28 12:0x, asked as question 2 on 12-30 06:47, and run only on 01-01 18:04 after the user wrote "왜 믈어보는 거지?". Meanwhile the order, price and codec tests ran without a bound on their room.

- **Why it could happen:** the rule "decided settings only" (12-28) was applied to a reference row.
- **The one change:** a ceiling row under about 6 GPU-h is run and told, never asked, and no method test is chosen before its room is on file.
- **Same cause:** step 410 was chosen at 19:11, six minutes after step 407 showed no room at .60.

**GPU loss.** 27.1 of 150 gs14 card-hours in `gpu_use.txt` are mostly one-thread kernel launches. The cause is known and changes nothing here.

#### Uncertainties

- I did not open raw outputs before 15:34 today; earlier numbers are as the log and Now state them.
- The GPU-h left are not on file where I looked (budget 1,700 set 01-01 01:13).
- The proxy keeps total bytes equal only in expectation, since lengths vary by draw.
- I read only the Downshift abstract; the log says its rule goes by request and layer order.
- I did not open DiffKV, which a search suggests varies compression by request and head.

Sources: [Downshift, arXiv 2612.18060](https://arxiv.org/abs/2612.18060), [DiffKV / LeanKV, arXiv 2412.03131](https://arxiv.org/html/2412.03131v3)

