# Research review 0102-1500 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 01-02 15:00.
Reviewers: codex, claude (the user stopped Gemini in every project (01-01): Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 0102-1500 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>] --blocker B1="<done: how it was resolved | what will be done: it is owed until then>"` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: The step 433 KOR reader cannot establish accuracy at the method's stated memory stopping limit because it uses a different cutoff from the verified earlier reader.
- evidence: E-0194/code/kor433.py:12 adds 1 to wall409, while code/split409.py:5 adds 128. code/mk409.py:34 and code/verify179.py:4-16 establish the block grid. split409.txt reports Oz 54.3 right and 90.1 ended versus kor433.txt 54.1 and 89.9.
- fix: Verify actual memory stops and any explicitly shortened Ok rows, use one shared conversion from the ledger grid to generated-token limit, and recompute the saved paired comparison before deciding or launching the missing arm.

## D1 (direction)
- next: Complete the matched KV-by-state intervention on KOR logic at .50, then test a feasible exchange only if preserving KV under falling state recovers content.
- why: Restoring both memories together can conceal the marginal value of KV under compressed state. The current three KOR arms leave that question unanswered, while the matched counter experiment already shows a larger gain from preserving KV alone.
- evidence: E-0194 r5193 read399c_1.txt: KV alone +2.01 [0.57,3.41] lines versus both +1.02 [-0.23,2.25]. r5446-r5450 read432b.txt and kor432.txt: eight-bit state -2.50 and -0.48 accuracy points. r5278 kor433.txt: KV at high state precision +2.16 [-0.96,5.29], provisional stopping limit.
- test: After the required joint review, verify the common generation limit and run the missing Ot arm using mk399.py ideal('s') on the same 208 KOR items, two draws and 60 slots. Compare Ot-Og with Oz-Ok by paired item bootstrap, separating correctness and completion.; cost: Saved-file checks on CPU, then approximately 1-2 GPU-hours for Ot based on r5450. Further runs depend on the result.
- decide: A content gain of at least 3 points with positive lower confidence limit and positive interaction warrants a matched under-cap state-for-KV exchange. Similar gains at both state widths warrant KV-only investigation. Completion alone earns no score claim. An upper limit below 3 parks this mechanism; unresolved evidence gets at most one stronger deciding comparison.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review — January 2, 15:00

#### Recommendation

**Spend the next six hours testing whether the cost of lowering KV depends on how far the recurrent state has already been compressed.** Start with KOR-Bench logic at the .50 cap. The project already has three of the four comparisons needed to answer this question.

This is the strongest remaining route I see toward the user's first contribution, a principled score and search method for dynamic joint allocation. It also gives the state quantization work a concrete question to answer if the interaction is real.

The latest conclusion that precision is generally in surplus goes further than the evidence. Keeping state at eight bits earns almost nothing when KV follows the current schedule. Keeping KV at four bits could still help when state follows the current schedule. Those are different interventions. The latter has been measured on counters, where it helped, but I found no corresponding result on KOR logic.

First correct the common stopping limit in step 433. Then run the missing comparison using the existing step 399 implementation. If it shows no worthwhile content loss, I would stop this line of score development. If it does, the project has a reason to develop a score that measures the consequences of an exchange between the two memories in their **current compressed condition**.

This stays within the user's existing widths, caps, tasks and decision units. It needs neither a score based on finishing early nor a new benchmark.

#### What changed in the last six hours

The strongest progress was identifying a real failure of low-bit state arithmetic, then testing whether removing the circumstances that produce it actually improves answers.

#### The state code has a measurable failure

Step 429 established that the choice of state write rule matters greatly even before any width falls.

| State storage rule | Accuracy | Mean generated tokens |
|---|---:|---:|
| Exact state | 67.4% | 9,597 |
| Quantize every write | 66.0% | 9,733 |
| Quantize once in nine writes | 62.9% | 9,916 |
| Rolling storage | 50.0% | 10,530 |

These are Qwen 8K maths and puzzles, 200 items and four draws, with four-bit KV. Rolling storage increased length by 9.7% [7.4%, 12.1%] against exact state. The every-write rule was within the predefined length margin. Under falling widths, once-in-nine lost 7.0 accuracy points [−10.5, −3.5] against every-write, replicated on new draws.

The interaction with falling widths remains unresolved. All 1,600 comparisons between fixed and falling schedules diverged before the first cut, owing to differences between the execution configurations. The project correctly retained that qualification.

Sources are `experiments/E-0194/read429.txt`, `prefix429.txt`, r5407–r5424, 11:24.

Step 430 then separated the timing of the recurrent transition from repeated coding of waiting writes. Timing explained the excess retention of the rolling rule. The measured error suppressed the net state change, including both removal of old information and addition of new information. A model based solely on weaker forgetting would have predicted the wrong mechanism.

Step 431 established how strongly this problem grows at lower widths.

| State width | Share of the net update lost in slow heads |
|---|---:|
| 8 bits | 2.2% |
| 6 bits | 15.0% |
| 4 bits | 47.2% |
| 3 bits | 62.0% |
| 2 bits | 66.0% |

Stochastic rounding removed most of the signed loss while increasing stored-state read error roughly 1.7–2.9 times. An ideal error carry substantially reduced both. These are fixed-width replays on 24 texts. They establish a mechanism and a potential remedy, with no demonstrated improvement in generated answers.

Sources are `read430.txt`, r5426–r5433, 11:52, and `read431.txt`, r5436–r5445, 12:50.

#### The intervention substantially changed the priority of that discovery

Step 432 kept 767 of 768 state heads at eight bits while preserving the method's KV cuts. One head still entered the low-bit store for the driver's checks.

| Task | Eight-bit state minus falling state |
|---|---:|
| Maths and puzzles, 8K | −2.50 [−5.50, +0.50] accuracy points |
| KOR logic, three lengths | −0.48 [−3.37, +2.16] |
| Counters, earlier step 399 | −0.25 [−1.31, +0.79] correct lines per hundred |

The important result is that removing nearly all state width reductions failed to earn three points on either main aggregate. The result is weaker for maths alone, where the upper end is +3.30.

This was a good reason to defer the expensive carry kernel. It also explains why the extremely large state errors found in individual heads have been poor guides to research priority. The lowest widths persist for only about 1,400 tokens before memory fills for the slow heads examined by p215. A large error late in a trajectory can have little opportunity to alter the final answer.

Sources are `read432b.txt`, `kor432.txt`, `code/mk432.py`, r5446–r5450, `log.md` 12:50 and 14:09.

The remaining uncertainty is whether those same state cuts change the **marginal value of preserving KV**. Step 432 cannot resolve that question by itself.

#### What the preceding three days established

The research has narrowed the source of its existing advantage considerably.

**December 30–31.** The project moved from promising allocation results toward comparisons that could separate allocation, coding and execution. Fixing prompt processing materially changed the static comparison, including a 7.5-point improvement at N4 .60 in r4463–r4464. The subsequent rebuild was necessary.

The choice recorded in `last.md` was to establish allocation credit with correction-free arms, test the head order on Falcon under stochastic rounding, and assess rounding rules across architectures. The project followed through.

- On Qwen counters at .50, the plain state code with the proposed schedule achieved 45.4 against the strongest PM-KVQ result of 42.1. The advantage survived all three content readings, including recall slips before program failure. At .60 the corresponding advantage over the eight-bit rival was only +0.49 [−2.13, +3.19]. See r4928, steps 372, December 31 23:39 and January 1 00:32.
- On Falcon-H1R, the proposed head order improved replay KL under stochastic rounding, ratio .835 [.772, .963]. Its matched puzzle comparison was +0.5 [−5.0, +6.0]. The answer advantage remained unresolved. See r4925 and r4985, steps 374–375.
- The stored-path rounding predictor chose correctly in nine of eleven decided Qwen and Nemotron cells. Always choosing nearest got all eleven correct. Its severe underprediction on Qwen at three and two bits exposed a limitation of the first-order model. See r5073, step 380, January 1 02:58.

**January 1.** The decisive finding was that the joint queue's advantage over progressive KV compression largely comes from *when* it cuts.

On Qwen counters, lowering the same KV units one at a time when needed earned +2.68 [1.06, 4.25] correct lines over lowering them in two batches. Changing which units were lowered within those two batches earned −0.16 [−1.36, 1.01]. Falcon showed a similar timing advantage. The proposed head prices offered little additional benefit in generated answers.

The more direct comparison against a simple state rule was equally important. Across four draws at 4K and 8K, the joint queue averaged 60.7%, against 60.5% and 60.8% for two simple five-bit alternatives. The apparent benefit at one length reversed at the other.

Sources are `read399_when.txt`, r5175, `read398d.txt`, `read400.txt`, and `read404.txt`, `read406.txt`, r5244–r5267.

**January 2.** Step 420 established a useful system result. At matched measured peak memory, the method achieved 54.8% against 49.3% for PM-KVQ with five-bit state, a gain of 5.53 [1.72, 9.52] points with the simultaneous interval across the published rivals. The advantage came from reaching more answers. See r5372 and `read420.txt`, 03:24.

That result makes the distinction the user requested especially important. There is a working joint allocation system with a measured advantage. The evidence for an original, superior allocation score remains weak.

The user's latest instruction is explicit.

> "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임"

The system result is valuable evidence about where to investigate. The next research claim must come from the score and search method or the state quantization method.

#### Where the reasoning currently stalls

The main weakness is **using the average improvement from restoring precision as an upper bound on what a conditional allocation decision could earn**.

Consider the four relevant configurations at the same stopping limit.

| State | KV follows current cuts | KV stays at four bits |
|---|---|---|
| State follows current cuts | Og, measured | Ot, missing on KOR |
| State stays near eight bits | Ok, measured | Oz, measured |

The 14:56 correction gives approximately 52.6% for Og, 52.2% for Ok and 54.1% for Oz on KOR, subject to the stopping-limit discrepancy below.

The comparison Oz−Ok measures the cost of KV cuts with almost no state cuts. The comparison needed for the actual method is Ot−Og.

Their difference,

\[
I=(A_{\mathrm{Ot}}-A_{\mathrm{Og}})
 -(A_{\mathrm{Oz}}-A_{\mathrm{Ok}}),
\]

measures whether the answer cost attributable to KV reductions changes when state precision falls. The competing account is that the two costs are approximately independent.

There is already a reason to take this possibility seriously. In the matched counter comparison, preserving KV alone improved correct lines by +2.01 [0.57, 3.41], whereas preserving both memories improved them by only +1.02 [−0.23, 2.25]. Preserving KV also reduced recall slips before program failure. These results do not establish a significant interaction, but they demonstrate why restoring everything together can give a misleading estimate of the value of restoring one component.

See `read399c_1.txt`, r5193, January 1 11:45. The appropriate implementation already exists in `code/mk399.py:34–46`.

This evidence was available when the latest round considered closing the allocation direction. The 14:56 analysis partly recovered the distinction by measuring KV separately at high state precision. It still leaves the missing cell.

#### Why the score search has produced so few strong ideas

The project has done substantial work outside gradient scores. The user's January 2 04:24 request led to a genuine alternative, agreement between independently generated answers.

Step 425 gave a promising pooled agreement advantage of 7.1 points. Most of it disappeared when conditioning on all draws finishing. Step 426 removed the difference in available generation time and found a pooled accuracy difference of 0.0 [−4.0, 3.8] between the two head orders. Step 427 found that even a perfect item-specific choice among four saved orders could earn just 0.75 [0.12, 1.50] points among completed maths and puzzle answers. KOR's corresponding evidence was weaker and remained open in step 428.

Those tests were informative. They also show why inventing another measure of agreement is unlikely to help immediately.

Most of the search has asked which score ranks a set of complete schedules. The remaining opportunity is to identify a **specific exchange that the existing schedule gets wrong**, determine why it fails and only then design a score.

Published [PM-KVQ](https://arxiv.org/abs/2505.18610) already addresses cumulative compression error through progressive precision changes. [KVmix](https://arxiv.org/abs/2506.08018) already uses gradient-derived importance for mixed KV precision. The distinctive research question here is whether the recurrent memory changes which KV reductions damage reasoning, and whether an inexpensive observable can predict that change. The existing literature comparison and the project's results give little reason to claim novelty for another marginal KV sensitivity estimate alone.

#### The next decisive experiment

#### 1. Establish the common stopping limit from saved records

Use the small grade files and a CPU job for any trajectory checks. Retain the user's login-node memory restriction.

There is a concrete inconsistency in the newest result.

- `code/mk409.py:34` saves the last affordable 128-token grid position.
- `code/verify179.py:4–16` defines that grid and the memory check.
- `code/split409.py:5` adds 128 tokens when using the saved value as the generation limit. The earlier p199 investigation verified this distinction on 906 memory-limited texts.
- `code/kor433.py:12` adds only one token to the same saved value.

The older `split409.txt` consequently reports Oz at 54.3% right and 90.1% ended inside the wall. `kor433.txt` reports 54.1% and 89.9%. The discrepancy is small but directly affects the comparison being used to decide whether to close the research direction.

Verify the actual last generated token for Og and Ok, including any rows where `mk432.py:19` set `n_end` explicitly. Recompute the three existing cells with one shared definition. Freeze the reading before generating Ot.

#### 2. Buy the missing cell

After the required Codex and Claude discussion and prior comparison, port `ideal('s')` from step 399 to KOR at .50.

- Retain every state cut of Og, its timing and its write rule.
- Keep KV at four bits throughout.
- Match all 208 items, both draws, the three existing length classes, 60 slots, prompt processing, sampler and stopping limit.
- Verify matching generated prefixes until the first differing KV cut.
- Report this explicitly as an above-cap diagnostic.

The existing r5450 allocation of 1.3 GPU-hours for the corresponding state intervention suggests about **1–2 GPU-hours** for the missing KOR arm. There is no reason to buy the proposed 11-hour replay of the maths comparison first.

Report accuracy by the common limit, completion, correctness where both runs finish, and the paired interaction with item-level confidence intervals. Separate the three original length classes. The among-finished comparison is useful evidence about content, although the selected populations can differ.

#### 3. Make the outcome change the research plan

Use the existing three-point standard for a practically important accuracy gain, with a positive lower confidence limit for a positive finding.

- **If preserving KV under falling state produces a material content gain, and the interaction is positive**, test an actual exchange under the cap. At a decision where the current queue cuts a KV unit, retain it and pay for it with individually selected earlier state-head reductions. Keep the same final reach. Compare with the current queue and a simple state-first exchange. A conditional score has a purpose only if this intervention recovers something.
- **If KV preservation helps similarly at both state precisions**, pursue the KV decision itself. The proposed interaction is unsupported. Examine which existing KV cuts cause the loss before developing another joint price.
- **If the gain comes entirely from completion**, keep the user's restriction on using completion as a score. Do not turn the diagnostic into a length-based objective.
- **If the upper confidence limit excludes three points for the direct KV intervention**, park this mechanism on KOR. If uncertainty remains substantial, allow one stronger paired comparison only where its outcome could change the decision.

For any promising exchange, validate the resulting method on maths, puzzles and KOR, then test transfer to Falcon. Charge the actual memory peak and throughput. The diagnostic alone earns no performance claim.

#### Strongest alternative

The strongest alternative is **selective error carry for recurrent heads whose low-bit updates are repeatedly suppressed**.

Its attraction is that step 431 provides a concrete mathematical mechanism. An ideal residual carry preserves small changes that deterministic rounding discards, without the large read-noise penalty measured for stochastic rounding.

The cheapest useful observation would be a replay under the actual falling schedule, beginning the carry only when the relevant head loses precision. Measure the error in the read that the engine emits, separately from the stored matrix's error, and its persistence until the memory limit. Include the heads identified in p216 and a matched sample of ordinary heads. Compare against every-write nearest and stochastic rounding.

A useful result would show that a small, predictable set of heads accounts for persistent emitted-read damage after the cut, concentrated early enough to affect answers. Only then would a compressed or selectively allocated carry deserve an answer experiment. A full FP32 residual array would violate the intended memory economics.

I rank this second because step 432 gave the entire state a much more generous precision allowance and found little aggregate benefit. Selective repair could still outperform that intervention, but the evidence supporting that possibility is weaker than the measured KV loss on counters.

The present course of closing both directions and waiting for permission to expand the task set is premature. The missing KOR comparison is inexpensive and remains inside the user's instructions.

#### How to make the work faster

Two recurring record problems have affected decisions during this window.

**Equivalent runs are being treated as independent evidence.** At 11:26, `bias429.txt` established that Oz and Yw gave identical tokens and log probabilities on their shared texts, covering 796,744 tokens. At 14:15, step 433 nevertheless pooled them as separate draws. Partner p217 caught this, and the correction appeared at 14:56. The corrected four-draw estimate for uncut KV and eight-bit state is −1.25 [−5.00, 2.50] against the method.

The cause is that analysis scripts pool named arms directly. Give each generated trajectory a canonical identity containing the item, seed, execution configuration and output identity. Make the shared paired-analysis reader reject duplicated observations automatically.

**Stopping limits are independently reconstructed by different readers.** The p199 correction was applied to earlier scripts and `split409.py`, but the newer `kor433.py` reconstructed the limit differently. Put the conversion from the ledger grid to the last generated token in the shared verifier, with a check against memory-limited outputs. All answer readers should consume that same value.

These repairs would make existing evidence reach decisions more reliably. I found no basis for concluding that the researchers deliberately ignored either record.

#### GPU use

The latest `gpu_use.txt` sampled 79.2 card-hours on gs14 at 78% mean utilization and 3.1 on Slurm at 64%. It estimates 17.7 and 1.1 lost card-hours respectively across 24 hours. The sample misses 23 E-0194 runs and cannot establish the recoverable loss during this six-hour window.

The earlier state-conversion optimization was worthwhile. Step 381 reduced conversion time from 155 to 31.9 milliseconds per event and raised overall step speed by 18.5%, with output parity in all three pairs, r5069.

The current evidence gives little reason to spend substantial effort on the host wait in `Store.t`. Removing it previously yielded only a 1.016-times speedup in r5001. The step 432 driver was reported 81% busy at 14:04.

At 13:02 three cards were deliberately free while step 432 determined the next research decision. That was reasonable. The more consequential delay was that the next informative comparison had not been prepared as a conditional branch, despite the existing step 399 implementation and its positive counter result.

For subsequent rounds, have the two researchers agree in advance on the smallest next intervention for each plausible outcome, including the saved comparison arms and the launcher to reuse. This would respect the user's requirement for joint decisions while reducing the interval between a result and the experiment it warrants.

The best outcome by the next review is a measured answer to whether KV damage depends on falling state precision, followed, if justified, by one feasible exchange that recovers content. A clear negative result would also narrow the problem enough to stop spending on unsupported score families.

## D2 (direction)
- next: Tell the user the measured cause in one table (room inside the wall is under 3 on Qwen; the whole state at its floor is worth 1,248 tokens of KV), then run the same ceiling on Falcon-H1R-7B at .50: files first, then the method against the method with its state left at 8 bit and against exact state with uncut KV stopped at the method's wall, on puzzles, KOR logic and counters.
- why: On Qwen no score, order or state code has 3 points to recover, so more rounds there cannot succeed. Falcon is the only place on file where a state code loses content, and generality is the user's order of 12-31. Either outcome settles what contributions 1 and 2 can be.
- evidence: E-0194 log.md: step 432 r5446 (-2.50 [-5.50, 0.50]; KOR -0.48 [-3.37, 2.16]; counters -0.25), p217 14:56 (-1.25 [-5.00, 2.50]), step 422 r5275 (+1.78 [-1.17, 4.72]), step 427 (+0.75 [0.12, 1.50]), step 424 r5372 (308 tokens = 1.84 to 2.22 points, at 4K), facts52.md item 4 (7,488 B a head, 589,824 B a KV block), step 402 r5239 (Falcon exact state +3.13 [1.00, 5.66]), step 403 r5240 (+3.12 left to uncompressed), r4985 and r4377 (Falcon puzzles 78.9 / 78.4 against 74.5), ideas/i53
- test: Falcon-H1R-7B, .50, same prefix, slots and draws: exact state with uncut KV stopped at the method's wall minus the method, and state left at 8 bit minus the method; before it, the files-only version from r4377 and step 375's saved texts.; cost: CPU for the files step; about 12 to 20 GPU-h for the matched run (reviewer's estimate, smoke first) of about 84 left
- decide: if both differences have upper ends under 3 on puzzles and KOR then contributions 1 and 2 are closed on two architectures, the claim is the joint on-demand queue plus the finding that state precision is in surplus, and the remaining hours go to equal measured peak on Falcon; otherwise (3 or more from the state) contribution 2 is worked on the Mamba-2 state against stochastic rounding, with that number as its ceiling.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 0102-1500 (blind reviewer: claude)

#### Recommendation

**Stop looking for +3 points inside contributions 1 and 2 on Qwen at .50. Give the user the measured cause in one table, and spend the next GPU hours on the same ceiling test on Falcon-H1R-7B.** Falcon is the one place on file where a state code loses content, and generality is the user's own order (12-31 02:27).

Nothing is running, so there is no blocker. Round i53 (log 14:15) reached the right conclusion; what is missing is a terminal step, so the project keeps reopening the same question.

#### The cause, with its numbers

Lowering on demand puts units at low width only shortly before the wall, so the damage has no time to reach answers. What remains lost is length, and length is set by bytes at the floor.

| Room for any score, order or state code | Number | Source |
|---|---|---|
| State left at 8 bit, same KV cuts and wall | −2.50 [−5.50, 0.50] maths + puzzles; −0.48 [−3.37, 2.16] KOR; −0.25 counter lines | step 432, r5446 |
| KV never cut, by the wall | −1.25 [−5.00, 2.50] | p217 correction, log 14:56 |
| W4 alone inside the method's wall | +1.78 [−1.17, 4.72] over three tasks | step 422, r5275 |
| Perfect choice among four cut orders | +0.75 [0.12, 1.50] | step 427 |
| At .60, W4 alone minus method | −1.3 [−4.3, 1.6] | step 422 |

Two pieces of arithmetic bound the rest:

- **Every state-side idea is bounded by bytes.** The whole state at its floor is 768 × 7,488 B = 5.75 MB, which is 1,248 tokens of 2-bit KV (facts52 item 4). Step 424 priced 308 tokens at 1.84 to 2.22 points, nearly all at 4K and none on 16K puzzles. Even a state that cost nothing could not earn much beyond 4K.
- **The state's share shrinks as tokens grow.** At 16K the 2-bit KV is about 75 MB against 6 to 15 MB of state. This is why goal part (b) fails at N16 (RESEARCH.md Now).

So the user's question of 02:05 ("안되는 근본적인 원인이 뭔데?") has a measured answer. It is owed as one message, not as another permission question.

#### The test: the Qwen ceiling, repeated on Falcon-H1R-7B

The Falcon evidence points both ways, which is why the test is worth buying:

- **For room:** on counters with nothing lowered, an exact state gains +3.13 [1.00, 5.66] lines over the 8-bit code (step 402, r5239). Published stochastic rounding still leaves +3.12 [0.76, 5.58] to uncompressed (step 403, r5240).
- **Against room:** on puzzles the method scored 78.9 / 78.4 (step 375, r4985) against an uncompressed mean of 74.5 (r4377). These are different samples, not a matched pair.

Sequence:

1. **Files first (CPU job, not the login node).** Uncompressed texts of r4377 stopped at the method's wall, minus the method's saved texts of step 375. This is a screen only; 109 puzzles give an interval of about ±5.
2. **Matched run at .50, same prefix, slots and draws, on puzzles, KOR logic and counters.** Arms: the method; the method with its state left at 8 bit (step 432's arm); exact state and uncut KV stopped at the method's wall. The exact engine exists (step 402 engine test, r5234).
3. **Cost:** my estimate is 12 to 20 GPU-h of the roughly 84 left. I did not find Falcon's answer speed on file, so smoke it first.

What each outcome changes:

- **Room under 3 on puzzles and KOR:** the result holds on two recurrent families. Contributions 1 and 2 are closed with evidence, and the claim becomes: joint on-demand lowering matches the uncompressed model up to the wall, the state's bytes are worth reach, and closeness scores do not order answers. The remaining hours go to equal measured peak on Falcon, which D1 requires and only Qwen has.
- **Room of 3 or more from the state:** contribution 2 has a home inside the user's setting, on the Mamba-2 state, with stochastic rounding as the published rival and a measured ceiling to aim at.

#### Against the alternatives

- **Continuing idea rounds on Qwen.** Rounds i39 to i53 each ended in "none found" because the room is below the bar. Another round cannot change that.
- **Codex's crossed write-timing test with a transformed-problem agreement score (i53, 34 GPU-h).** This is the strongest idea nobody has measured. It selects among plans whose perfect content choice is worth 0.75, and its other arm (once in 9) is 7.0 points behind over four draws (r5424). No observation is worth buying until a cell with room exists; the Falcon ceiling is that observation.
- **A state code with less overhead (lead, i53).** Bounded by the 1,248-token arithmetic above; about 0.7 to 2 points, at 4K only.

#### Progress

**Six hours (09:00 to 15:00).** The direction chosen from review 0102-0900 (D1 + D2) was carried out fully:

- **Step 429 (r5407 to r5424):** with nothing lowered, every-write rounding keeps the exact state's length (×1.014) and accuracy (66.0 against 67.4). Once in 9 loses 4.5 points, and loses again on new seeds under .50 (−6.75).
- **Steps 430 and 431:** slow heads lose 15 to 66 % of each step's net change at 6 to 2 bit. This is a real mechanism.
- **Step 432:** that loss costs no answers. This is the decisive result of the window.
- **Still open:** why once in 9 lengthens texts although its error is smaller (step 430 rule 1), and KV cuts on KOR logic (+2.16 [−0.96, 5.29], by endings; kor433.txt).

**Three days.** The joint queue met D1 (b) at .50 at equal measured peak (+5.53 [1.72, 9.52] over PM-KVQ, step 420), by reach. Every finer lever was then shown to be worth nothing: head price and cut order (396, 404, 406, 427), scores outside closeness (423 to 428), state code repairs (410, 417, 418, 429 to 432).

**Root cause of the stall.** The weakest link is the choice of problem instance, not a shortage of ideas. On these tasks and widths, precision is not what binds, so contributions aimed at precision have nothing to recover. This was on file several times before today: c177 (12-29), step 298 (12-30, "at .50 the rest is reach"), i40 (01-01), step 422 (01-02 02:22).

#### Work bought before the answer

- **Steps 429 to 431 (about 33 GPU-h by their run lines) ran before step 432 (about 5 GPU-h).** The order should have been reversed: leaving the state at 8 bit in the real schedule bounds every state-code repair. Round i53's Claude answer says the same.
- **Why it could happen.** Each round asks "what next inside 1 or 2" and judges each lever alone against M = 3, so "none" is never a resting state. The limits of the setting also went to the user as separate permission questions (5, 8, 9, 10, 12), which they read as widening.
- **The one change.** Keep a room table in RESEARCH.md Now: per model, task and cap, the uncompressed model stopped at the method's wall minus the method, from the same prefix. Open no lever round on a cell whose upper end is under the bar.
- **GPU use.** gpu_use.txt shows 17.7 of 79.2 gs14 card-hours as slow. The log attributes this to one Python thread launching kernels (r5001: removing the wait gave ×1.016), so little of it is recoverable, and it does not change the recommendation.

#### Uncertainties

- The Qwen ceilings are strict on 8K maths + puzzles and KOR only. Maths alone still allows +3.30 (p217), and the 4K and 16K cells rest on files.
- The Falcon cost is my estimate.
- Falcon's frozen gate narrowly failed (puzzles end 78 %, KOR median 2,456 tokens; r4143), so its KOR cell may rarely reach the cap.
- I made no literature search. The recommendation stays inside what the project has tried, and the project's own prior checks (k6, k112) cover the nearest published work.
- I ran no code and wrote nothing.

