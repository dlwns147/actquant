## Recommendation

**Continue Step 266, then test whether changing the allocation at equal memory prevents new content errors on a long output.** Make that comparison the next six hours’ main experiment. Defer another score until the experiment identifies a decision that the existing score gets wrong.

The most promising contribution is a joint allocation rule that distinguishes **damage to information being carried forward through recurrent writes from damage to information being retrieved through KV**. Those two mechanisms may demand different precision even at the same token position, remaining length and memory budget. The project now has convincing evidence that recurrent damage persists. It has yet to establish which information is lost, whether the strongest practical allocation loses it, or whether another allocation can save it.

The user's latest instructions make that distinction decisive. Forgetting is eligible if it helps long-output tasks more generally and its costs are understood. Shortening a mathematical solution alone cannot justify an allocation rule (`process/goal_sources.md`, December 29, 15:1x–15:2x). The objective remains a principled joint score and search under fixed memory, with accuracy reserved for evaluation (`CHARTER.md` §1.1, `RESEARCH.md` Queue).

## What changed in six hours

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

## Why the research has been slow

**The weakest link is the choice of what a mechanism must explain before it earns a method experiment.** There has been considerable invention and unusually fast causal testing. Much of that effort has explained an outcome that the evaluation set makes almost interchangeable with finishing.

The problem was visible over all three days.

- On December 26 the user explicitly rejected output length as the sole basis of a joint score, at 01:41 and 02:39. The natural versus enforced ending investigations around Step 123 already showed that the evaluation procedure could change the conclusion.
- On December 27 the Step 164 fresh comparison obtained 91% correct state-versus-KV decisions, but a fixed staged order made the same 128 decisions. The informative question was already where a principled score would choose differently from a simple rule.
- On December 28 the correction, propagation and alternative pricing investigations repeatedly narrowed the distinct contribution. Step 196's ramp did not improve held-out damage, and Step 243 later found that the fitted alternatives increased KL by 6.1% and 4.1% against X. Meanwhile the user repeatedly asked for a mechanism behind accuracy beyond memory utilization.
- Today `facts_general.md` makes the selection effect explicit. The development items were selected because the original solved and finished them. At N8 .50, X achieved 58.2% right, 60.2% ended and 96.7% right among ended. The fixed 8-bit forgetting control achieved 79.0%, 82.5% and 95.8% respectively. There is little independent variation in correctness for a new score to explain.

That does not invalidate the benchmark as a deployment test of reach. It makes it a poor sole discovery set for a general precision rule.

The strongest evidence was increasingly available and sometimes read without being carried into the next decision. The distinction matters. At 12:00 the group inferred saturation from pooled results. Partner p125 at 12:35 showed that the same records contained an 8.3-point puzzle deficit [3.7, 13.3] and a −2.7-point mathematics difference. They canceled in aggregate. Later, c179 and c180 developed a sophisticated score for ending even though the earlier user instructions and the fixed-state control already challenged that endpoint. Step 264 correctly killed a per-head estimator requiring approximately 235,000 texts, but Step 265 still targeted the wrong outcome.

**One change to the research process would prevent both failures.** Add a compulsory comparison to the evidence supplied to every blind ideas round and to the experiment plan. For each task separately, show the strongest simple control, its remaining errors divided into missing output, new content mistakes, carried mistakes and format failures, and the maximum improvement available to the proposed intervention at unchanged reach. Require the authors to name a specific allocation decision on which their mechanism and that control disagree. This would make the existing blind consultation process considerably more productive.

## The decisive experiment

### 1. Finish the current content screen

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

### 2. Establish whether the loss is recoverable by allocation

This is the most important addition to the present course.

On the same items, use the actual memory ledger to create three schedules at one binding cap. Choose a cap where the competing schedules can accommodate the reference-length outputs and have meaningful differences in their allocations. Verify this with the CPU ledger before generation.

- X, the existing gradient-price queue.
- A state-favoring schedule which protects the exposed recurrent heads and pays for them by lowering KV earlier.
- A KV-favoring schedule which makes the opposite exchange.

Keep the codec, PW, sampler, prompt, allowed widths and maximum generation length fixed. Equalize the attainable horizon and audit peak bytes for every arm. Select the exchanged units using the existing price and actual schedule exposure, without correctness labels. Use a simple staged order as the practical comparator when constructing the alternatives.

**My proposed continuation threshold is a gain of at least five percentage points in correct required steps over X, with a positive paired lower confidence bound and fewer new readable transition errors.** Report missing lines and completions separately. An arm that gains solely by writing more lines does not pass this mechanism test.

Three 100-item arms should take roughly 1–1.5 GPU-hours at Step 266's estimated rates. Start with the existing 100 development items, preserve the other 100 for confirmation, and calculate uncertainty over items. The 161 lines within an item are dependent.

If one exchange wins, the project has located a consequential error in its current price. If neither wins and X has little deficit relative to Z, the extreme 2-bit screen has found damage outside the operating regime. Move to a more informative task before investing in another estimator. If X has a large deficit and neither exchange helps, investigate whether the loss is attributable to the codec or to cascading errors that a width exchange cannot fix.

### 3. Derive the score from the winning exchange

For a winning exchange, replay the first divergent transitions under a common correct prefix. Compare logits at three kinds of prediction, identified from the task's existing transition rule.

- A value that should remain unchanged.
- A value that must be updated from the current story event.
- An unrelated formatting token.

Measure the changed-versus-unchanged value margin and the KL under the competing precision choices. Compare the actual free-generation error with the common-prefix result. If the advantage disappears under a common prefix, propagation of earlier mistakes deserves attention. If it persists predominantly on updates or retained values, that supplies a candidate mechanism for a label-free price.

The useful research question is whether **the marginal value of a state byte relative to a KV byte changes with the information demanded by the next prediction**. A candidate score could estimate that demand from the model's own distribution under selective memory perturbations on unlabeled calibration text. The task's gold transitions are for diagnosis and evaluation only.

Test the score on held-out *allocation decisions where it disagrees with X and a staged order*. A global correlation threshold of .97 is insufficient alone. Two rankings can be extremely similar overall while exchanging the few units that actually cross the budget boundary. Conversely, an impressive global rank change may alter no deployed cut.

## Strongest alternative and the forgetting trade-off

The strongest competing direction is to build a task that genuinely varies how long information must survive between writes, then test the old-content-weighted score proposed in i4.

The current LongProc task cannot establish that mechanism. At 15:37 the implementation audit found that the trace repeats all four fields on every line. The median relevant trace lag is one token by the recorded definition, and 90% are within 65 tokens. The longer story distance moves with output position. Dropping the lag gate was correct.

The [LongProc paper](https://arxiv.org/pdf/2501.05414) distinguishes sequential tracking from targeted retrieval in path traversal. The local audit in `ideas/i4/claude/answer.md` and `ideas/i4/codex/answer.md` also explains why the latter is unsuitable here. Its 8K tier has roughly 12K input tokens, outside the current short-input emphasis. Countdown already showed severe censoring in `experiments/E-0091/hybrid_fp.md`. The project should retain these exclusions.

**The cheapest unmeasured alternative is a diagnostic with interleaved independent tracking streams.** Use the same update rules and comparable total output lengths, but revisit each stream after different numbers of intervening writes. Match position and update type, and ensure the previous value is absent from intervening lines. Start with 16–24 paired items under Z, D and F, approximately 0.2–0.4 GPU-hours if Step 266 throughput carries over. First verify Z can perform it. A selective increase in D's or F's new errors at longer revisit intervals would justify pursuing retention as a mechanism. Treat this as a controlled intervention requiring subsequent confirmation on a released task.

I would prioritize the equal-memory comparison first. It can establish that the proposed mechanism has a decision worth changing in the current deployment setting. The interleaved test becomes the immediate alternative if tracking reveals content loss but leaves its cause unresolved.

For forgetting, retain F−Z as a screen for the whole recipe. The saved constants differ for 766 of 768 heads in each of three coefficients, as well as clipping (`partner/p128.md`). A positive result warrants a decay-only arm with matched correction and prompt scaling, followed by a second kind of long-output task such as executable code generation. Report lost retained values, gains on updates, correctness among finished outputs and completion together. A null or loss on tracking limits the claim there. It does not settle forgetting across all long outputs.

## What would make the next six hours faster

The clearest avoidable compute loss was **4.71 GPU-hours** on r3526–3531. The gs14 SSD reached zero free bytes while results were being written. All six jobs were repeated as r3534–3539 after 28 GB was freed (`jobs.jsonl`, `log.md` 13:29). At 09:40 the separate shared-storage quota had already delayed launches by five minutes. The existing quota check did not guarantee space on the execution host. Add per-host output-space reservation for all concurrently admitted jobs, including a margin for intermediates, and reclaim verified archived copies before launch. That is more useful than increasing dispatch concurrency.

The six canceled Step 263 jobs consumed another **1.08 GPU-hours** according to `jobs.jsonl`. Cancellation was appropriate after the user's intervention. The preventable part was reaching launch with an ending-only objective despite the December 26 instructions and the fixed-state control. The proposed evidence table addresses that cause.

I found no consequential evidence of a ready decisive experiment being withheld for lack of a person or an available GPU. The critical delay has been selecting the measurement that can reveal a distinct contribution.

Step 266 is a valid screen under its narrowed interpretation. Its results were still pending at the inspected cutoff. None of these development comparisons establishes the charter's eventual equal **measured peak** memory win over the strongest published alternatives, and the current test should not be presented as doing so.

```review
direction: {next: "Finish Step 266, complete the same-codec state by KV factorial if content is lost, then compare X with opposing state-favoring and KV-favoring schedules at equal binding memory and attainable length. Diagnose the first content transitions that the winning exchange saves before deriving a new score.", why: "The existing benchmark largely measures finishing. Persistent recurrent damage is established, but its effect on content and the benefit available to a different allocation are unknown. A matched byte exchange can establish both a consequential decision and a mechanism worth modeling.", evidence: "E-0194 read253.txt q=.68 [.61,.74], r3507-r3508 attainable 358/400, read256.txt clean state removes 80% versus clean KV 1%, r3553 X-XQ +22.8 points concentrated on puzzles, facts_general.md X 96.7% right among ended at N8 .50, partner/p128.md, code/mk266.py and code/grade266f.py, r3556-r3562 pending at cutoff.", test: "Apply the frozen reference and content gates. Add X-rule 8-bit state with 2-bit KV to complete Z/D/E. At a binding ledger cap compare three schedules on the same 100 items, with matched reach and codec. Require fewer new readable transition errors, then replay divergent transitions on common prefixes. Preserve the other 100 items for confirmation.", cost: "No extra GPU time for grading or schedule feasibility, about 0.3-0.45 GPU-hours for the missing factorial arm and 1-1.5 GPU-hours for three matched schedules, conditional on the screen. A 16-24 item interleaved retention diagnostic would add about 0.2-0.4 GPU-hours. Estimates use Step 266 launch budgets.", decide: "If an equal-memory exchange gains at least five points in correct required steps over X with positive paired lower bound and fewer new readable errors, derive and test a label-free price on the decisions it changes. If only extreme widths lose content and X is near the reference, change the diagnostic task. If loss remains but neither exchange helps, separate feedback from intrinsic loss with common-prefix replay and interleaved tracking. Credit forgetting only after an isolated decay control and transfer with its costs measured."}
blockers: []
```