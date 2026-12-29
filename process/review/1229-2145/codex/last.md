# Research review 1229-1545 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-29 15:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1229-1545 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Finish step 266 and read it by slips per 100 written steps, split into far reads of the story against copies; freeze now, before reading, the follow-up X / N / G / XQ on the same 100 ToM items at the cap where an 8-bit state with 2-bit KV just fits to the last token, graded by grade266f.py
- why: Every gain of three days is reach or ending (user 12-29 15:1x; facts_general.md); step 266 has no allocation arm, and its frozen 'right of required' is dominated by carried errors; copies lie inside the 128-token exact KV window, so only story reads can show which store loses content
- evidence: mk266.py:1-9; grade266f.py:1-4; log 15:37 (lag median 1, 90 % at 65 tokens); RESEARCH.md r2795 (N just fits at .60, N8); c177 (lead is reach); steps 251, 253, 254, 256 (r3500-r3525); steps 260-262 (X - XQ +22.8 [17.0, 28.5], right = ended); p128.md
- test: X - N on slips per 100 written steps at the equal-reach cap, both arms ending >= 95 %, with XQ as the shuffle control; before it, the no-GPU slip split by source on step 266's outputs; cost: 0 GPU-h for the split; about 2 GPU-h for four arms (my estimate from step 266's 0.3 to 0.45 h an arm)
- decide: if X - N lower end > 0 on slips then test whether X's price orders content damage on gold traces and build a weight only where it does not; if X, N and XQ are level then tell the user head-level choice does not move content here and bring token-position KV with these numbers; if E - B shows no content loss then one probe on a task that needs its own old output before asking about the setting

### D1: the reviewer's whole analysis (read it all before choosing)

Reading is done; here is the review.

#### Research review 1229-1545

#### Recommendation

**Keep step 266, and make the run after it the first test of allocation on content at equal reach.** Step 266 is the right move, and the first in three days that can credit something other than a text ending. It has two gaps that would let the next six hours repeat the old pattern.

**1. Step 266 has no allocation arm.** Its arms are fixed widths with no cap (`mk266.py:1-9`). It can show that 2 bit costs content, but not that choosing which unit to lower matters. The follow-up should be frozen now, before 266 is read:

- **Arms:** X, PM-KVQ on a plain 8-bit state (N), GGA+PW fixed split (G), and X with shuffled state heads (XQ).
- **Task and grade:** the same 100 ToM items, graded by `grade266f.py`.
- **Cap:** the ratio at which N just fits to the last token of this length class. At N8 that was .60 (RESEARCH.md row for r2795: "an 8-bit state with 2-bit KV lasts 12,282 of 12,288 tokens").
- **Why that cap:** every arm finishes, so reach is equal by construction. X can only differ by spending state bytes to hold KV higher. A cap of .50 would bring reach back in: N would be cut by memory and lose "missing" steps.

**2. Read step 266 by slips, split by source, not only by "right of required".** Three facts on file bear on this:

- **Carried errors dominate "right".** Each trace line repeats all four values (log 15:37), so one early slip makes every later step wrong. LongProc reports open 7–8B models at 3.8–5.3 % whole-trace match at 8K (i4 Claude answer). Arm A could miss the frozen 50 % bar from one chance slip per text, and the task would be dropped with a usable signal in hand.
- **Slips have far more power.** `grade266f.py` already prints slips per 100 written steps. That is roughly 100 items × 150 or more steps per arm, against 100 item-level outcomes.
- **KV width cannot touch the copies.** The copy source is a median of one step back, 90 % within 65 tokens (log 15:37). That lies inside the 128-token exact KV window. So a content slip from KV rounding can only come from the read of the story, 3K to 10K tokens back.

So split each slip, with no GPU: is it in the field the story step changes (a far read), or in a field that should have been copied? Compare C against B for the KV and D against Z for the state. That tells which store carries the task's content, which is the quantity a joint criterion trades.

**Why this beats continuing as written.** The plan after 266 is a token weighting by "need for old content" (plan.md line 4). The lead has already found this task cannot show a lag effect. Without a frozen allocation test, 266 ends as a task screen plus a forgetting arm, and the user's question (what does allocation lose?) stays open another cycle.

**Why it beats the strongest alternative, another task first.** Codex proposed a rewritten countdown; Gemini proposed LongGenBench. I opened the LongGenBench abstract: it has 16K and 32K tiers only (32K is ruled out now), and it does not say how outputs are scored, so Gemini's "rule-checked" is unverified. A second task is worth buying only after 266 shows whether fixed-length content is lost at all.

**What each outcome changes.**

| Outcome | What it means | Next |
|---|---|---|
| X − N lower end > 0 on slips, both arms ending ≥ 95 % | First allocation gain that is neither reach nor ending | Test the score: lower X's price-ordered head groups to 2 bit on gold traces and check field-token loss is monotone in price. Build a new weight only where it is not. |
| X ≈ N ≈ XQ at equal reach | Head-level choice does not move content on this task | Tell the user with numbers. Token-position KV (prompt rows against trace rows) then has a measured reason, since the far read is of prompt rows. |
| E − B shows no content loss | Agrees with "96 to 100 % right once ended" in `facts_general.md` | One more probe, on a task where the output's own old content is needed, before asking the user about the setting. |

#### Progress

**Six hours (09:45 to 15:45).** About 55 runs were started, and the window closed more than it opened.

- **Early 2-bit family closed.** Step 251 (r3500, r3501): the label-free rule scores 80.2 at N16 .50, against 88.8 for choice by prompt. Step 254 (r3507, r3508): at most 358 of 400 texts attainable, with 363 needed.
- **Position price refuted.** Step 253 (r3506, r3509 to r3515): q = .68 [.61, .74], where 3 was needed. The 162 slow heads make 95 % of a 2-bit stretch's KL.
- **Damage carrier settled.** Step 256 (r3518 to r3525): a clean state removes 80 % of the late damage, a clean KV 1 %. The "fossil error in KV" idea is dead.
- **Ranking credited against a shuffle.** Steps 260 to 262 (r3534 to r3545, r3553): X − XP +12.0 [6.2, 17.8]; X − XQ +22.8 [17.0, 28.5]. This was the control Codex named as missing in c177.
- **Early 3-bit gain does not hold at 16K.** XF3 is +14.3 at N8, +8.8 at N4, and −1.0 [−5.2, 3.2] at N16 (r3538, r3539, r3546).
- **The user's correction at 15:1x.** Forgetting and ending sooner are not allocation. The lead agreed, stopped steps 263 and 265, and built step 266 in about 25 minutes.

**What the last chosen direction established.** All three tests chosen at 09:52 ran to their frozen rules, and all came out negative for a method. The X audit (`audx.txt`) showed X alone has nothing to repair. D2's confound was answered from rows on file: PM-KVQ with added forgetting and no allocation reaches 83.8 at N16 .50, against 80.2 for the rule. Never tested: any measure where a finished answer can be wrong.

**Three days.** The method moved from hand orders to X. The lead over PM-KVQ was shown to be reach (c177, all four models). Every later gain (XW, XR, XC, XE, XF3) was shown to be ending sooner, which forgetting alone also gives.

**Root cause.** The measuring instrument, not the ideas. Items were chosen as those the original solves and ends (`facts_general.md` line 5), so right = ended. No score, order or width could be credited for anything but length. This was known and not applied:

- RESEARCH.md rows from 12-28 morning already say "all misses are texts cut at the full memory, ended texts 100 % right in both" (r2952, r2956).
- The user asked on 12-28 07:0x whether not ending is a factor of this task only (goal_sources line 386). It was answered through c148 and not acted on.
- LongProc tiers were catalogued in `E-0091/results/probes/p3_tasks.md`.

The cost was about a day and a half of accuracy runs that could only measure ending.

**The one change that ends it.** Every result row carries "ended %" and "right among ended" beside "right", as `facts_general.md` does. A gain that leaves "right among ended" unmoved is logged as reach or ending before any follow-up is built on it.

#### Lost time, with cause

- **Disk full twice in one day.** `/data-store1` quota at 09:40; gs14 `/SSD` at 0 B at 13:29, which failed r3526 to r3531 while writing results. That is about 5 GPU-h by my estimate from start and failure times. The cause is the same both times: the launcher does not check free space. The fix is a free-space check on both result disks before each start.
- **Steps 263 and 265, c179, c180 (14:55 to 15:18).** About 1.1 GPU-h plus two consults went on a price of ending, against the user's words of 12-26 and 12-28. The lead named this itself; the root-cause change above covers it.

#### Uncertainties

- I did not check whether step 266 runs in thinking mode, or how many steps a trace has; the "150 or more" is my estimate from line length.
- Whether .60 is the equal-reach cap for this length class must be computed from the ledger, not taken from N8.
- Arm A runs on a different stack (vLLM), so it is a task gate only.
- Arm F is the whole forgetting recipe, not decay alone (p128). The smoke had 10 of 23 lines with wrong fields in one F text, against 1 of 24 in Z.
- One tracking task cannot show generality either way.
- I ran no code and wrote nothing.

## D2 (direction)
- next: Finish Step 266, complete the same-codec state by KV factorial if content is lost, then compare X with opposing state-favoring and KV-favoring schedules at equal binding memory and attainable length. Diagnose the first content transitions that the winning exchange saves before deriving a new score.
- why: The existing benchmark largely measures finishing. Persistent recurrent damage is established, but its effect on content and the benefit available to a different allocation are unknown. A matched byte exchange can establish both a consequential decision and a mechanism worth modeling.
- evidence: E-0194 read253.txt q=.68 [.61,.74], r3507-r3508 attainable 358/400, read256.txt clean state removes 80% versus clean KV 1%, r3553 X-XQ +22.8 points concentrated on puzzles, facts_general.md X 96.7% right among ended at N8 .50, partner/p128.md, code/mk266.py and code/grade266f.py, r3556-r3562 pending at cutoff.
- test: Apply the frozen reference and content gates. Add X-rule 8-bit state with 2-bit KV to complete Z/D/E. At a binding ledger cap compare three schedules on the same 100 items, with matched reach and codec. Require fewer new readable transition errors, then replay divergent transitions on common prefixes. Preserve the other 100 items for confirmation.; cost: No extra GPU time for grading or schedule feasibility, about 0.3-0.45 GPU-hours for the missing factorial arm and 1-1.5 GPU-hours for three matched schedules, conditional on the screen. A 16-24 item interleaved retention diagnostic would add about 0.2-0.4 GPU-hours. Estimates use Step 266 launch budgets.
- decide: If an equal-memory exchange gains at least five points in correct required steps over X with positive paired lower bound and fewer new readable errors, derive and test a label-free price on the decisions it changes. If only extreme widths lose content and X is near the reference, change the diagnostic task. If loss remains but neither exchange helps, separate feedback from intrinsic loss with common-prefix replay and interleaved tracking. Credit forgetting only after an isolated decay control and transfer with its costs measured.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Continue Step 266, then test whether changing the allocation at equal memory prevents new content errors on a long output.** Make that comparison the next six hours’ main experiment. Defer another score until the experiment identifies a decision that the existing score gets wrong.

The most promising contribution is a joint allocation rule that distinguishes **damage to information being carried forward through recurrent writes from damage to information being retrieved through KV**. Those two mechanisms may demand different precision even at the same token position, remaining length and memory budget. The project now has convincing evidence that recurrent damage persists. It has yet to establish which information is lost, whether the strongest practical allocation loses it, or whether another allocation can save it.

The user's latest instructions make that distinction decisive. Forgetting is eligible if it helps long-output tasks more generally and its costs are understood. Shortening a mathematical solution alone cannot justify an allocation rule (`process/goal_sources.md`, December 29, 15:1x–15:2x). The objective remains a principled joint score and search under fixed memory, with accuracy reserved for evaluation (`CHARTER.md` §1.1, `RESEARCH.md` Queue).

#### What changed in six hours

The previous review's chosen direction produced a useful negative result. **The evidence does not justify building the causal restoration controller.**

| Test | What it established |
|---|---|
| Step 251, r3500–3501 and r3516 | Cutting 573 heads when memory first fills and restoring before the answer achieved 80.2% at N16 .50. That beat X by 14.8 points but missed the 83.8% retention threshold. A fixed 8-bit state with added forgetting already achieved 83.8%. |
| Step 252, r3502–3505 | Delaying restoration of the 162 slow heads alone produced 9.8% unparsable answers, versus 1.6% for the fast heads alone and 19.7% for both. The effect is concentrated but does not reduce cleanly to one group. |
| Step 253, r3506 and r3509–3515 | With the previous review's horizon correction applied before reading output, the ratio of residual damage at answer onset to thinking was **0.68 [0.61, 0.74]**. The proposed increase in sensitivity was decisively refuted on given text. |
| Step 254, r3507–3508 | The missing slow-head-only arm could attain at most 358 of 400 successes, below the required 363. Skipping answer generation was the correct decision. |

Sources are `experiments/E-0194/log.md`, 09:52–11:21, `read251.txt`, `read252.txt`, `read253.txt`, `readM.txt` and `audx.txt`. All experiment paths below refer to E-0194 unless otherwise stated.

The audit of X itself matters most. Only 0.5–1.6% of its closed and ended puzzles were wrong, compared with 14–42% after proactive bulk cuts. Restoration largely repaired a failure introduced by the proposed intervention. The experiment left open whether an online method could reproduce its timing, but the attainable benefit no longer warrants solving that engineering problem.

Three subsequent findings move the research forward.

1. **Persistent damage has a physical location.** Step 255 found that 23–28% of the initial KL following a 128-token low-precision stretch remained 1,536–2,048 tokens later. Step 256 replaced the affected memories separately. Cleaning KV removed 1% [−1, 2] of late damage, cleaning recurrent state removed 80% [79, 81]. The joint replacement smoke restored the clean row exactly. This rejects the attractive explanation that the damage survives primarily through contaminated KV entries (`fossil255.txt`, `read256.txt`, r3517–3525). The recurrent replacement includes the convolution buffer, so attributing all of it to particular state heads remains premature.

2. **The ranking of state heads matters at unchanged memory.** X beat XQ, a shuffled allocation preserving two exceptional heads, by 22.8 points [17.0, 28.5] at N8 .50. The puzzle gain was 39.4 points and the mathematics gain was inconclusive (r3543–3544, r3553, 15:25). This restores an important research opportunity that the noon consensus had dismissed. Yet 39 shuffled puzzles per arm exhausted memory after spending over 2,048 tokens beyond `</think>`, versus none for X. Some start solving the puzzle again inside the answer. The ranking protects generation behavior, but the evidence cannot yet distinguish retained facts from concise answer production (`partner/p128.md`, 15:44 text inspection).

3. **The promising early 3-bit intervention does not transfer across lengths.** At N8 .50, XG beat XN by 14.8 points [9.8, 19.8], and XF3 differed little from XG. Early writing matters more than merely imposing a later precision floor. But XF3's +8.8 and +14.3 at N4 and N8 became −1.0 [−5.2, 3.2] at N16. A universal recommendation to lower slow heads early is unsupported (`read261.txt`, 14:55 and 15:06).

The most consequential change came from the user at 15:1x. The group stopped optimizing a value function for ending within budget and launched a content experiment. At the latest record I could inspect, Step 266's smokes had passed and r3556–3562 had been dispatched. I found no full-arm result yet.

#### Why the research has been slow

**The weakest link is the choice of what a mechanism must explain before it earns a method experiment.** There has been considerable invention and unusually fast causal testing. Much of that effort has explained an outcome that the evaluation set makes almost interchangeable with finishing.

The problem was visible over all three days.

- On December 26 the user explicitly rejected output length as the sole basis of a joint score, at 01:41 and 02:39. The natural versus enforced ending investigations around Step 123 already showed that the evaluation procedure could change the conclusion.
- On December 27 the Step 164 fresh comparison obtained 91% correct state-versus-KV decisions, but a fixed staged order made the same 128 decisions. The informative question was already where a principled score would choose differently from a simple rule.
- On December 28 the correction, propagation and alternative pricing investigations repeatedly narrowed the distinct contribution. Step 196's ramp did not improve held-out damage, and Step 243 later found that the fitted alternatives increased KL by 6.1% and 4.1% against X. Meanwhile the user repeatedly asked for a mechanism behind accuracy beyond memory utilization.
- Today `facts_general.md` makes the selection effect explicit. The development items were selected because the original solved and finished them. At N8 .50, X achieved 58.2% right, 60.2% ended and 96.7% right among ended. The fixed 8-bit forgetting control achieved 79.0%, 82.5% and 95.8% respectively. There is little independent variation in correctness for a new score to explain.

That does not invalidate the benchmark as a deployment test of reach. It makes it a poor sole discovery set for a general precision rule.

The strongest evidence was increasingly available and sometimes read without being carried into the next decision. The distinction matters. At 12:00 the group inferred saturation from pooled results. Partner p125 at 12:35 showed that the same records contained an 8.3-point puzzle deficit [3.7, 13.3] and a −2.7-point mathematics difference. They canceled in aggregate. Later, c179 and c180 developed a sophisticated score for ending even though the earlier user instructions and the fixed-state control already challenged that endpoint. Step 264 correctly killed a per-head estimator requiring approximately 235,000 texts, but Step 265 still targeted the wrong outcome.

**One change to the research process would prevent both failures.** Add a compulsory comparison to the evidence supplied to every blind ideas round and to the experiment plan. For each task separately, show the strongest simple control, its remaining errors divided into missing output, new content mistakes, carried mistakes and format failures, and the maximum improvement available to the proposed intervention at unchanged reach. Require the authors to name a specific allocation decision on which their mechanism and that control disagree. This would make the existing blind consultation process considerably more productive.

#### The decisive experiment

#### 1. Finish the current content screen

Step 266 is the right next measurement. Its implementation deliberately uses fixed widths, effectively unlimited memory and natural endings over 100 LongProc tracking items. This is appropriate for discovering a loss mechanism. It cannot establish a fixed-memory allocation advantage (`code/mk266.py:1–13`).

Keep the frozen eligibility and content tests in `code/grade266f.py`. Read the following differences together.

| Comparison | Question |
|---|---|
| A against the eligibility thresholds | Can the uncompressed-memory W4 model perform the task and finish naturally? |
| D − Z | What does lowering state from 8 to 2 bits cost with KV at 4 bits and X's write rule? |
| E − D | What does lowering KV from 4 to 2 bits cost with state at 2 bits? |
| C − B | What does that KV reduction cost with the ordinary 8-bit state? |
| F − Z | What is the net effect of the existing forgetting recipe? |

Use the four tracked fields as the primary content measure. Preserve the released score separately. Partner p128's smoke inspection found six instances where the fields were correct despite a wording mismatch. Also separate unreadable lines from readable incorrect transitions. The current slip counter includes unreadable lines, so the total alone cannot identify a semantic failure.

There is one cheap missing measurement. **Add an 8-bit X-write-rule state with 2-bit KV**, the fourth cell of Z/D/E under one codec. C uses a different write rule. The extra arm permits the interaction

\[
(\mathrm{E}-\mathrm{D})-(\mathrm{new}-\mathrm{Z})
\]

on paired per-item content and transition errors. It determines whether lowering KV becomes substantially more costly after state precision has fallen. Based on the neighboring launch estimates, this costs about 0.3–0.45 GPU-hours.

Do this if the task passes the reference gate and either axis shows meaningful content degradation. If E falls below B mainly through unreadable or missing output, first establish whether any readable transition deficit remains. Do not build a memory-retention score from a formatting result.

#### 2. Establish whether the loss is recoverable by allocation

This is the most important addition to the present course.

On the same items, use the actual memory ledger to create three schedules at one binding cap. Choose a cap where the competing schedules can accommodate the reference-length outputs and have meaningful differences in their allocations. Verify this with the CPU ledger before generation.

- X, the existing gradient-price queue.
- A state-favoring schedule which protects the exposed recurrent heads and pays for them by lowering KV earlier.
- A KV-favoring schedule which makes the opposite exchange.

Keep the codec, PW, sampler, prompt, allowed widths and maximum generation length fixed. Equalize the attainable horizon and audit peak bytes for every arm. Select the exchanged units using the existing price and actual schedule exposure, without correctness labels. Use a simple staged order as the practical comparator when constructing the alternatives.

**My proposed continuation threshold is a gain of at least five percentage points in correct required steps over X, with a positive paired lower confidence bound and fewer new readable transition errors.** Report missing lines and completions separately. An arm that gains solely by writing more lines does not pass this mechanism test.

Three 100-item arms should take roughly 1–1.5 GPU-hours at Step 266's estimated rates. Start with the existing 100 development items, preserve the other 100 for confirmation, and calculate uncertainty over items. The 161 lines within an item are dependent.

If one exchange wins, the project has located a consequential error in its current price. If neither wins and X has little deficit relative to Z, the extreme 2-bit screen has found damage outside the operating regime. Move to a more informative task before investing in another estimator. If X has a large deficit and neither exchange helps, investigate whether the loss is attributable to the codec or to cascading errors that a width exchange cannot fix.

#### 3. Derive the score from the winning exchange

For a winning exchange, replay the first divergent transitions under a common correct prefix. Compare logits at three kinds of prediction, identified from the task's existing transition rule.

- A value that should remain unchanged.
- A value that must be updated from the current story event.
- An unrelated formatting token.

Measure the changed-versus-unchanged value margin and the KL under the competing precision choices. Compare the actual free-generation error with the common-prefix result. If the advantage disappears under a common prefix, propagation of earlier mistakes deserves attention. If it persists predominantly on updates or retained values, that supplies a candidate mechanism for a label-free price.

The useful research question is whether **the marginal value of a state byte relative to a KV byte changes with the information demanded by the next prediction**. A candidate score could estimate that demand from the model's own distribution under selective memory perturbations on unlabeled calibration text. The task's gold transitions are for diagnosis and evaluation only.

Test the score on held-out *allocation decisions where it disagrees with X and a staged order*. A global correlation threshold of .97 is insufficient alone. Two rankings can be extremely similar overall while exchanging the few units that actually cross the budget boundary. Conversely, an impressive global rank change may alter no deployed cut.

#### Strongest alternative and the forgetting trade-off

The strongest competing direction is to build a task that genuinely varies how long information must survive between writes, then test the old-content-weighted score proposed in i4.

The current LongProc task cannot establish that mechanism. At 15:37 the implementation audit found that the trace repeats all four fields on every line. The median relevant trace lag is one token by the recorded definition, and 90% are within 65 tokens. The longer story distance moves with output position. Dropping the lag gate was correct.

The [LongProc paper](https://arxiv.org/pdf/2501.05414) distinguishes sequential tracking from targeted retrieval in path traversal. The local audit in `ideas/i4/claude/answer.md` and `ideas/i4/codex/answer.md` also explains why the latter is unsuitable here. Its 8K tier has roughly 12K input tokens, outside the current short-input emphasis. Countdown already showed severe censoring in `experiments/E-0091/hybrid_fp.md`. The project should retain these exclusions.

**The cheapest unmeasured alternative is a diagnostic with interleaved independent tracking streams.** Use the same update rules and comparable total output lengths, but revisit each stream after different numbers of intervening writes. Match position and update type, and ensure the previous value is absent from intervening lines. Start with 16–24 paired items under Z, D and F, approximately 0.2–0.4 GPU-hours if Step 266 throughput carries over. First verify Z can perform it. A selective increase in D's or F's new errors at longer revisit intervals would justify pursuing retention as a mechanism. Treat this as a controlled intervention requiring subsequent confirmation on a released task.

I would prioritize the equal-memory comparison first. It can establish that the proposed mechanism has a decision worth changing in the current deployment setting. The interleaved test becomes the immediate alternative if tracking reveals content loss but leaves its cause unresolved.

For forgetting, retain F−Z as a screen for the whole recipe. The saved constants differ for 766 of 768 heads in each of three coefficients, as well as clipping (`partner/p128.md`). A positive result warrants a decay-only arm with matched correction and prompt scaling, followed by a second kind of long-output task such as executable code generation. Report lost retained values, gains on updates, correctness among finished outputs and completion together. A null or loss on tracking limits the claim there. It does not settle forgetting across all long outputs.

#### What would make the next six hours faster

The clearest avoidable compute loss was **4.71 GPU-hours** on r3526–3531. The gs14 SSD reached zero free bytes while results were being written. All six jobs were repeated as r3534–3539 after 28 GB was freed (`jobs.jsonl`, `log.md` 13:29). At 09:40 the separate shared-storage quota had already delayed launches by five minutes. The existing quota check did not guarantee space on the execution host. Add per-host output-space reservation for all concurrently admitted jobs, including a margin for intermediates, and reclaim verified archived copies before launch. That is more useful than increasing dispatch concurrency.

The six canceled Step 263 jobs consumed another **1.08 GPU-hours** according to `jobs.jsonl`. Cancellation was appropriate after the user's intervention. The preventable part was reaching launch with an ending-only objective despite the December 26 instructions and the fixed-state control. The proposed evidence table addresses that cause.

I found no consequential evidence of a ready decisive experiment being withheld for lack of a person or an available GPU. The critical delay has been selecting the measurement that can reveal a distinct contribution.

Step 266 is a valid screen under its narrowed interpretation. Its results were still pending at the inspected cutoff. None of these development comparisons establishes the charter's eventual equal **measured peak** memory win over the strongest published alternatives, and the current test should not be presented as doing so.

## D3 (direction)
- next: Finish and grade Step 266 (tom_tracking_8k) with grade266f.py; if it passes (E - B <= -10 pp), immediately run the dynamic allocation contest on tom_tracking_8k (X, PM-KVQ N, GGA+PW @5 + PM-KVQ, and X_shuffled at .50 and .60) in parallel with a 0-GPU-h Spearman rank-correlation gate on i4's non-ending score candidates (long-context weight m_tau, bias-explicit/horizon-slope). If D - Z > -5 pp due to tom_tracking_8k's 50-token line repetition, run a 32-item A/Z/D screen on a non-repeating long-lag procedural task before closing state content loss.
- why: Three days of MATH/ZebraLogic work stalled because right ~= ended (96-100% right once ended), collapsing all fidelity scores to rho=0.97-0.99 with X and confounding every big gain with forgetting. Step 266 breaks that confound, but tests only static endpoints with no dynamic allocator and repeats all 4 state fields every ~50 tokens; the dynamic contest + 0-GPU-h score gate immediately settles whether X has real content headroom worth a new score or should be locked for Charter deliverables.
- evidence: log.md 10:25-15:44 (r3500-r3562): XE N16 .50 80.2 vs prompt-choice 88.8 & M 83.8; step 253 position price refuted q=0.68 [0.61, 0.74]; step 256 KV removes 1% [-1, 2] vs state 80% [79, 81]; step 261b XF3 N16 .50 64.5 vs X 65.5; step 262 X - XQ +22.8 [17.0, 28.5] (puzzles +39.4, 39/218 vs 0 post-</think> loops); grade266.py:12 (trace lag median 1, 90% at 65); p128.md (F-Z bundles 766/768 heads); goal_sources.md 15:1x-15:2x
- test: 1) Read Step 266 (r3556-r3562) via grade266f.py; 2) Dynamic allocation contest on tom_tracking_8k (100 items, 1 seed): X, PM-KVQ (N), GGA+PW @5 + PM-KVQ, and X_shuffled at .50 and .60 caps + 0-GPU-h Spearman gate on m_tau and bias/slope scores vs X; 3) Conditional on D - Z > -5 pp: 32-item A/Z/D screen on a non-repeating procedural trace.; cost: 0 GPU-h (Step 266 already running + CPU score gate) + ~1.8 GPU-h (dynamic contest on tom_tracking_8k) + 0-0.8 GPU-h (conditional non-repeating screen)
- decide: if X loses >= 3 pp to B or PM-KVQ (N) on content AND a candidate score passes Spearman < 0.97 against X then build and test that score in X at .50/.60; otherwise if D - Z > -5 pp on tom_tracking_8k run the 32-item non-repeating screen first; else stop single-text static-unit score search, report the content + forgetting-trade-off table to the user, and move to Charter deliverables (packed peak VRAM, fresh eval, 9B) or ask to lift the pause on multi-text pooling / token-block KV.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let Step 266 ([mk266.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk266.py), `r3556–r3562`) finish (~25 min) and read it with [grade266f.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/grade266f.py), then immediately run the *dynamic allocation* contest on LongProc `tom_tracking_8k` (`X`, `PM-KVQ (N)`, `GGA+PW @5 + PM-KVQ`, and `X_shuffled` at `.50` and `.60`) alongside a 0-GPU-h rank-correlation gate on the two non-ending score candidates from `i4` — and only build a new score or a non-repeating long-lag task if those measurements show real headroom over `X`.**

#### Why this is the best way forward

In the last six hours, the project cleanly closed the early-2-bit + answer-rise family (`Steps 251–254`), refuted KV-carried "fossil error" (`Step 256`), and confronted the root confound behind three days of stalled method work: on `MATH` and `ZebraLogic`, **96–100% of finished answers are correct in nearly every arm**, so accuracy has been measuring *whether thinking ends before the memory wall* rather than *content fidelity* ([RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md#L56-L65), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5662)). At 15:1x–15:2x, the user explicitly ruled out crediting ending-by-forgetting to allocation, while allowing forgetting *only* if it helps long-output tasks in general with its trade-off weighed ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L441-L445)).

Step 266 (`r3556–r3562`) is the right first probe, but **continuing Step 266 alone leaves the allocation question unanswered** for three reasons:
1. **No dynamic allocator is in Step 266.** Step 266 tests only static endpoints (`8/4`, `8/2`, `2/4`, `2/2`, `8+F/4` with no memory cap). Even if `E - B ≤ -10 pp` proves content loss exists, it will not show whether `X` loses content relative to `B` or `PM-KVQ (N)` under a real `.50`/`.60` cap, or whether `X`'s gradient ranking has any headroom to beat.
2. **State vs. KV attribution on `tom_tracking_8k` has a built-in asymmetry.** Because every trace line repeats all four state fields, the trace lag is median 1 token (90th percentile 65 tokens; [grade266.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/grade266.py#L12), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5673)). The only long-range read is back into the 4K-token *story* (3K–10K tokens back).
   - If `D - Z` (2-bit state, 4-bit KV) is large (`≤ -10 pp`), `tom_tracking_8k` already exposes state content loss without inventing a custom benchmark, and we immediately test whether `X` loses to `PM-KVQ (N)`) and whether long-context weighting (`m_τ`) or bias-explicit / horizon-slope scoring ([gemini/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i4/gemini/answer.md#L25-L27)) changes `X`'s unit order.
   - If `C - B` (2-bit KV) dominates while `D - Z` is small, `X` may *beat* `PM-KVQ (N)` on content by lowering state to preserve KV precision — a clean, non-termination win for joint allocation — while a *non-repeating* long-lag procedural task (e.g., short-prompt Countdown DFS or code-execution trace) becomes necessary before concluding that state precision does not hurt content.
3. **Forgetting trade-off (`F - Z`) is bundled in Step 266.** As [p128.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p128.md#L5) noted, `F` (`U8a_cmp.npz`, `A2F`, $\kappa=127$, prompt scale) and `Z` (`U8z_cmp.npz`, $\kappa=0.5$) differ on 766/768 heads in $(a, b, c)$. If `F - Z < 0` on `tom_tracking_8k`, it directly supplies the trade-off evidence the user asked for; if `F - Z > 0`, it must be unbundled (added decay alone) before crediting forgetting.

#### Comparison with alternatives

- **Continuing the current course unchanged** (reading Step 266, then jumping straight to building Claude's `m_τ` score or another task): risks spending GPU-h building a new score before checking (a) whether `m_τ` or bias/slope scoring even disagrees with `X` (`Spearman < 0.97`), and (b) whether `X` has ≥3 pp content headroom under `.50`/`.60` caps on `tom_tracking_8k`.
- **Strongest unmeasured alternative #1 — Non-repeating long-lag procedural task):** Avoids `tom_tracking_8k`'s 50-token line-repetition shortcut so recurrent state must hold unrepeated commitments across thousands of generated tokens.
  - *Cheapest observation to change the choice (~0.8 GPU-h):* Only buy this if Step 266 shows `D - Z > -5 pp` (2-bit state barely hurts `tom_tracking_8k`). A 32-item `A`/`Z`/`D` screen on a short-prompt non-repeating execution/DFS trace immediately settles whether unrepeated generated state suffers content loss that `tom_tracking_8k` hides.
- **Strongest unmeasured alternative #2 — General-utility test of forgetting on a third long-output domain (code generation, e.g. LiveCodeBench; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5664)):** Directly answers the user's 15:2x question ("망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨") beyond MATH/ZebraLogic.
  - *Cheapest observation (~0.8 GPU-h):* Wait for Step 266's `F - Z` first. If `F - Z` is strongly negative (`< -5 pp` on `tom_tracking_8k`) *and* `X` shows no content headroom, we can either drop forgetting cleanly or run a single 100-item code screen (`Z` vs `Z + decay`) to close the generality question.
- **Strongest unmeasured alternative #3 — Lock `X` and complete Charter deliverables (packed shared-slab peak VRAM, fresh evaluation items, Qwen3.5-9B transfer):** Worth taking *only* if `tom_tracking_8k` (and, if needed, the non-repeating screen) shows `X` already captures the content frontier within 2–3 pp of `B` and beats `PM-KVQ (N)` without needing a new score.

#### Cheapest decisive test and decision rule

1. **Read Step 266 (`r3556–r3562`, already running)** with [grade266f.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/grade266f.py).
2. **If Step 266 passes (`A` ends ≥95%, `A` right ≥50%, `E - B ≤ -10 pp`):**
   - **Dynamic allocation contest (~1.8 GPU-h, 100 items, 1 seed):** Run `X`, `PM-KVQ (N)`, `GGA+PW @5 + PM-KVQ`, and `X_shuffled` on `tom_tracking_8k` at `.50` and `.60` caps.
   - **0-GPU-h score gate (CPU, in parallel):** Compute rank correlation (Spearman) against `X`'s unit prices for (i) Claude's long-context-weighted price `m_τ` (using existing calibration traces; [claude/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i4/claude/answer.md#L40-L53)) and (ii) Gemini's bias-explicit + horizon-slope scheduler ([gemini/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i4/gemini/answer.md#L25-L27)). Kill any candidate with `Spearman ≥ 0.97` against `X`.
3. **If Step 266 fails ONLY because `D - Z > -5 pp` (state 2-bit barely hurts while KV 2-bit does or doesn't):** Run a 32-item `A`/`Z`/`D` screen (~0.8 GPU-h) on a non-repeating long-lag procedural task (short-prompt Countdown DFS or deterministic code-execution trace) before declaring state content loss absent.
4. **Decide:**
   - **If `X` loses ≥3 pp to `B` or `PM-KVQ (N)` on `tom_tracking_8k` (or the non-repeating task) AND a candidate score passes `Spearman < 0.97`:** Build and test that score in `X` against `X`, `PM-KVQ (N)`, and `GGA+PW @5 + PM-KVQ` at `.50`/`.60`.
   - **If `X` beats `PM-KVQ (N)` and stays within 2–3 pp of `B` (or every candidate score has `Spearman ≥ 0.97`):** Stop searching for a new single-text static-unit score; report the clean content + forgetting-trade-off table to the user and either (a) lock `X` and move to Charter deliverables (packed peak VRAM, fresh items, 9B) or (b) ask the user whether to lift the pause on shared multi-text pooling / token-block KV allocation.

---

#### Progress

#### Last six hours (09:45 → 15:45) and what the last chosen direction established

The 1229-0945 chosen direction ([decisions.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/decisions.jsonl#L277)) was executed cleanly and closed every open thread from the morning:

| Step / Runs | What it established toward the goal | What remains open / never tested |
|---|---|---|
| **B1 fix + `X` audit** (`audx.txt`, 09:52) | Patched `read253.py` to a common post-stretch horizon before reading `r3506`. Audited `X` on benchmark grades: `X` loses only **0.5–1.6%** of closed, ended puzzles in the answer (vs `14–42%` after bulk 2-bit cuts), proving the answer rise only repairs damage created by early bulk cuts. | None; cleanly settled. |
| **Steps 251–254** (`r3500–r3516`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5571-L5586)) | **Closed the entire early-2-bit + rise family (`XW, XR, XC, XE, XS`).** Step 251 (`XE` N16 `.50`): **80.2%** (0/48 end-rule right), missed 83.8 bar, lost to prompt-choice (`88.8%`, `-8.5 [-12.0, -5.2]`) and `M` (`83.8%`, `-3.5 [-7.8, 0.8]`, `readM.txt`). Step 252 (`r3502–r3505`): 162 slow heads carry answer damage (`96.4%` early / fast-late vs `89.6%` slow-late). Step 253 (`r3506, r3509–r3515`): **position price refuted**, `q = 0.68 [0.61, 0.74]` (less KL at answer onset than during thinking; 162 slow heads carry 95% of stretch KL). Step 254 (`XS` N16 `.50`, `r3507–r3508`): 358/400 attainable (`< 363` bar). | None; exact-token rise rightly not built. |
| **Steps 255–256** (`r3517–r3525`, `prior k78`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5589-L5610)) | **Refuted KV-carried "fossil error."** Although KL at lag 1,536–2,048 stays 23–28% of initial KL (`fossil255.txt`), restoring clean KV removes **1% `[-1, 2]`** while restoring clean state removes **80% `[79, 81]`** (120/120 exact-0 gate). State itself carries persistent error. | None; cleanly closed. |
| **Steps 257–262** (`r3532–r3546`, `r3553`, [p125.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p125.md), [p128.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p128.md)) | **Refuted 2-bit floor and early-3-bit generality; credited `X`'s head ranking on puzzles.** `XN` (`56.5`) = `X` (`58.2`); `XG` (`71.2`, `+14.8 [9.8, 19.8]`) proved early 3-bit writes drive N8's gain (`N4 XF3` `+8.8`), but `N16 .50 XF3` failed (`64.5` vs `X` `65.5`, `-1.0 [-5.2, 3.2]`). Shuffles `XP` (`46.2`) and `XQ` (`35.5`, L0h16/17 kept) lose to `X` by **+12.0** and **+22.8 `[17.0, 28.5]`** (puzzles `+33.0` / `+39.4`) because `39/218` shuffled puzzles re-solve inside the JSON `"reasoning"` field for >2,048 tokens after `</think>` (`0` in `X`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5680-L5681)). | Whether `X`'s ranking also preserves content on a task where length is fixed. |
| **Steps 263–266** (`snr264.py`, `r3547–r3562`, `i4`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5654-L5680)) | Step 264 killed `c179`'s final-outcome score (`SNR = 0.08`, 235K texts needed). User 15:1x–15:2x stopped ending-based scores (`r3547–r3552` killed, Step 265 stopped). Blind `i4` launched **Step 266** (`tom_tracking_8k`, `r3556–r3562`, running). | Step 266 results; dynamic allocation on fixed-length content; forgetting trade-off; Charter deliverables (peak VRAM, fresh eval, 9B). |

#### Three-day arc and root cause of slowness

Over 12-26 → 12-29, the project built `X` (`Step 179`), closed every fixed-text KL/fidelity price (`Steps 227–243`), discovered and closed reversible early-2-bit cutting (`Steps 245–254`), and refuted KV fossil error (`Step 256`).

The **root cause** holding the work back for three days has been **an evaluation endpoint (`MATH` + `ZebraLogic` at tight caps) where `right ≈ ended`**:
- Every fixed-text fidelity score agreed with `X` at `\rho = 0.97–0.99` and could not predict accuracy jumps driven by thinking length.
- Every large accuracy gain (`R`, `M`, `XW–XE`, `XF3`, `XG`) came from shorter thinking via forgetting (explicit or 2/3-bit codec loss), which also boosts an unallocated 8-bit state (`M = 83.8` at N16 `.50`) and therefore never produced a defensible allocation contribution.
- Meanwhile, the one non-forgetting mechanism `X` already captures — preventing post-`</think>` answer breakdown (`X` vs `XP`/`XQ`) and extending reach over fixed-state `PM-KVQ` — was never separated from termination on a content-graded benchmark.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **4.71 GPU-h lost to `gs14:/SSD` hitting 0 B free (`r3526–r3531`, 13:29; [jobs.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/jobs.jsonl#L15060-L15080)):** Six runs (`XP0/1`, `XN0/1`, `c50XF30/1`) ran 45–50 minutes each (`0.826 + 0.824 + 0.779 + 0.776 + 0.756 + 0.753` GPU-h) and exited `rc=1` while writing results, requiring full reruns (`r3534–r3539`), just 3.5 hours after `/data-store1` hit its 49 GB quota at 09:40.
   - *Why & one fix:* `gs14b.sh` checks neither `/SSD` free space before launch nor prunes verified copies already synced to `/data-store1`. Add a pre-launch `< 20 GB` free-space guard in `gs14b.sh` and auto-remove `gs14:/SSD` result copies after md5-verified sync to `/data-store1`.
2. **1.08 GPU-h spent on stopped Step 263 (`r3547–r3552`, 15:06–15:18; [jobs.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/jobs.jsonl#L15145-L15158)):** Six runs probing a signed ending-value score (`X6, XL, XJ`) were killed after ~11 min when the user reiterated that ending-based gains are not allocation (already stated 12-26 and 12-28 in [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L352)).
   - *Why & one fix:* `c179`/`c180` prompts did not include a mandatory non-negotiables checklist from `goal_sources.md` (which `i4` finally added). Make that checklist standard in every consult and step-freeze template.
3. **Unstratified saturation read & unbundled controls (0 GPU-h wasted directly, ~3.2 GPU-h follow-up in Step 262):** Step 257 (`room257.txt`, 11:56) pooled maths (`-2.7`) and puzzles (`+8.3`) and reported "allocation is saturated" before [p125.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p125.md#L3) caught the cancellation; `XN`/`XP` in Steps 260–261 needed Step 262 (`XG`/`XQ`) after `p126` caught displaced 2-bit cuts and unpinned L0h16/17.
   - *Why & one fix:* Require every `room*`/`read*` script to print per-task breakdowns (never a pooled scalar alone) and verify exact per-arm head-width diffs before launch.

---

#### Material Uncertainties

- **Step 266 (`r3556–r3562`) is still running:** Whether `Qwen3.5-4B` (W4, non-thinking) clears the `A` gate (`≥95%` ended, `≥50%` right), whether `E - B ≤ -10 pp`, and the relative sizes of `D - Z` (state) vs `C - B` (KV) vs `F - Z` (forgetting recipe) are unmeasured until ~16:10.
- **`tom_tracking_8k` line repetition:** Because each output line repeats all four state variables (median trace lag 1 token; [grade266.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/grade266.py#L12)), a null on `D - Z` would not rule out recurrent-state content loss on tasks with unrepeated long-lag state.
- **Bundled forgetting arm `F`:** `F` vs `Z` changes $(a, b, c)$, $\kappa$, and prompt scaling together ([p128.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p128.md#L5)); a positive `F - Z` would require an isolated decay-only arm before crediting forgetting.
- **Charter deliverables remain open:** Measured packed peak VRAM (shared slab), locked fresh evaluation items, and Qwen3.5-9B transfer have not started.


## The researcher's choice
{"review": "process/review/1229-1545", "time": "2026-12-29 15:50", "chosen": "D1 D2", "why": "All three reviewers agree: step 266 is right but holds no allocation arm, so it alone cannot say what an allocation loses. Taken: contest X, N, G, XQ on the same 100 items at the cap where every arm can finish (reach equal), read by slips split into far reads of the story and copies (D1); the missing cell 8 bit by X's rule with KV 2 (D2); no new score before an exchange that wins is seen (D2). From D3: a task whose own old output is needed, if D - Z is small. Free-space check before each gs14 start (all three); every row carries ended and right among ended.", "test": "X - N on slips per 100 written steps at equal reach, both ending >= 95 %, XQ as shuffle control; about 2 GPU-h; run only if E - B shows content loss (<= -10 points or slips' lower end above 0)"}
