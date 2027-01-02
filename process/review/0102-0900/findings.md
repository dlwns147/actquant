# Research review 0102-0900 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 01-02 09:00.
Reviewers: codex, claude (the user stopped Gemini in every project (01-01): Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 0102-0900 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>]` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Have Codex and Claude jointly assess a rolling eight-update state representation under the existing falling-width schedule, then test it against every-write and once-in-nine rounding.
- why: Preserving waiting updates delayed counter-program failure substantially, while repeated matrix rounding dominates KL. Their separate effects on generated answers under falling widths remain unknown.
- evidence: E-0194 r5253 step 405, lost405.txt +66.2 [34.1,98.5] lines and +2.53 [-0.27,5.24] points; r5344 step 418 KL 0.950 versus 0.423; r5206–r5207 step 399d counter gains but 8K accuracy -7.25; r5384 step 423 confirms the distance reversal.
- test: Check saved first-failure and common-position results, then add the rolling arm at .50 with identical cuts, charged storage and verified conversion. Compare counters and natural answers on MATH, ZebraLogic and KOR, separating content and completion.; cost: 0 GPU-hours for saved outputs, estimated 3–6 GPU-hours for initial generated screening plus implementation and parity checks.
- decide: If counter gain reaches 1.9 points with a positive lower limit and independent content evidence while avoiding the periodic rule's natural-answer loss, derive and test selective update protection across architectures. Otherwise retire this repair and measure recoverable KOR content with matched prefixes and batches.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Test whether preserving recent state updates while continuing to round the older matrix at every write can recover content without the longer answers caused by periodic rounding.** Keep the existing allocation, widths, eight waiting slots and memory caps. Have Codex and Claude independently assess the design and each other's objections before building it.

This is the strongest remaining opportunity I found for contribution 2. The reason is a disagreement between two measurements the project already has. They point to different parts of the state quantizer as the cause of failure.

| What changed on Qwen | Effect on generated counter answers | Effect on fixed-text KL |
|---|---:|---:|
| Preserve waiting writes, continue rounding the matrix every write | +2.53 points [−0.27, 5.24] | 0.950 times the original |
| Also round the matrix only once in nine writes | Another +0.98 [−0.90, 3.06] | Total falls to 0.423 times the original |

The answer measurements are from step 405, r5253, with no widths lowered. The KL measurements are from step 418, r5344, under falling widths. The conditions differ, and neither component passes step 405's individual confidence requirement. Nevertheless, the apparent ranking reverses. **The finding that repeated matrix rounding dominates KL does not establish that it dominates lost answers.**

There is stronger evidence for a specific mechanism. Preserving the waiting writes delayed the first loss of the required counter program by **66.2 lines [34.1, 98.5]**, with 68 texts failing later and 18 earlier. The additional change to periodic matrix rounding delayed it by 26.3 lines [−3.2, 57.1]. This is already recorded in `experiments/E-0194/lost405.txt` and the January 1 17:30 entry in `log.md`.

The question worth six hours is whether those two changes have separable effects under the actual falling-width schedule. If they do, the project has a route to a state quantizer that retains useful recent information without inheriting the full periodic rule's effect on generation.

#### The cheapest decisive test

1. **First use the saved outputs.** Across steps 399d and 405, measure the first irreversible failure of the counter program, recall errors before that failure, and correct values at common readable positions. Separate the effects of preserving the waiting writes and reducing matrix rounding frequency. Repeat the analysis after removing each influential text. Step 405 already supplies much of this. The remaining question is whether the pattern survives when widths fall in step 399d. This costs no GPU time.
2. **Then add one missing arm to step 399d.** Use the rolling representation from `code/kern405.py`. Keep the last eight updates in their original stored form, fold the oldest update every write, and continue rounding the matrix every write. Use the working method's actual width changes. Compare against the existing every-write and once-in-nine arms at .50, initially on the 100 counters and the 8K MATH and ZebraLogic cell where periodic rounding lost 7.25 points. Include KOR logic in the main comparison.
3. **Require a meaningful result in both directions.** I would use the project's existing 1.9-point counter threshold, require a positive lower confidence limit, and require evidence in common-position recall or errors before program failure. On the main tasks, test whether the rolling rule avoids the periodic rule's loss and remains competitive with the every-write rule. Report natural accuracy, completion and common-finish correctness separately. A gain solely from producing more lines or ending sooner does not qualify.
4. **Only if that works**, derive the score for deciding which heads need this protection as widths fall. The distinguishing prediction is that the benefit depends on the survival of recent updates through subsequent erasures and rounding. Test whether that prediction orders held-out heads better than decay alone and the existing gradient price. Then check Falcon and Nemotron before claiming generality.

The rolling implementation currently refuses width changes and carries 6,912 bytes of uncharged diagnostic scratch per row (`code/kern405.py`, header). `code/fill300.py` already implements a width conversion that folds pending updates and encodes once. Use that as the reference, verify the conversion against explicit recurrence, charge all persistent storage, and measure peak memory and throughput. Preserve the same batch composition and verify identical prefixes wherever the two rules should still agree.

I estimate **3–6 GPU-hours for the first generated comparison**, plus engineering and parity checks, using the timings of r5253 and r5206–r5207. This is a screening estimate. A powered three-task noninferiority result could take considerably more. I cannot support a forecast of three extra main-task accuracy points from the existing evidence.

#### What changed in the last six hours

The user's latest direction was explicit.

> "KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐"

The January 2 02:10–02:13 instructions also keep the setting fixed, require joint deliberation, and count only advances in score/search or dynamic state quantization as progress (`process/goal_sources.md`, `RESEARCH.md` Queue).

The project did make a useful advance toward the score question. It established why several plausible alternatives fail and narrowed the set of decisions worth pricing.

- **Changing the text on which distance is measured did not solve the problem.** Step 423, r5384, measured divergence on each plan's own generated text. Periodic rounding improved this measure by 2.05 millinats per token while losing 7.25 accuracy points at 8K. The measure also reversed the two state-head orders. The failure survives removal of the fixed-text assumption.
- **Answer agreement initially looked promising.** Step 425, r5372, found a pooled advantage of 7.1 [4.8, 9.4] points across four comparisons. Among items where all four draws ended, it fell to 1.9 [0.6, 3.5], based on very few disagreements.
- **The common-deadline experiment weakened that case.** Step 426, r5392 and r5400, found pooled agreement +3.7 [−1.7, 9.3] and correctness 0.0 [−4.0, 3.8] between head orders. At 16K, 54% of the forced answers exceeded the 1,024-token allowance. Only 26 items finished all four draws. This leaves agreement unresolved as a content measure and offers no efficient price for a single cut.
- **The saved-output oracle was more decisive.** Step 427, r5166, found that perfect item-by-item selection among four existing orders gained only 0.75 [0.12, 1.50] points over the working method on jointly finished MATH and puzzle texts. Selection on one draw and evaluation on another gained 0.12 [0.00, 0.38]. Step 428, r5278, added KOR after p211 caught its omission. KOR remains open, with upper limits of 4.8–6.7 points and no positive held-out signal.

These observations justify shelving another attempt to price the same four orders by answer agreement. They do not establish that every score outside KL is exhausted. The oracle is restricted to saved orders and finished texts. A different allocation path, state representation or interaction between them remains outside that bound.

The main positive benchmark result was step 420, r5372. At .50, Qwen reached **54.8% against 49.3%** for PM-KVQ on the fixed five-bit state, with a paired gain of 5.53 [2.52, 8.62] points over the three equally weighted tasks and measured peak memory no higher in each cell. It also beat the other three measured PM-KVQ configurations. This establishes the value of the current system on one model. The completion breakdown prevents assigning that gain to the proposed score or to a new state codec.

#### What the preceding three days established

#### Contribution 1 — the schedule has value, the distinctive score remains unproven

December 30's direct search already exposed diminishing returns from improving the gradient approximation. In step 294, r3803, none of 42 candidate queues improved KL by 3%. The favorable directions found by a second search returned to 0.998 [0.977, 1.022] on unused calibration texts, r3823. The slow-head alternative also returned to 0.989 [0.975, 1.003] on real gradual queues, r3844.

The December 31 review correctly requested a correction-free comparison. The definitive plain arm in step 372, r4928, beat the strongest counter rival by 3.32 [0.90, 5.81] points at .50 with the same state code. The .60 result was unresolved. The first-error result at .50 depended on one text.

The more revealing subsequent comparison was step 399, r5175. Delaying individual KV reductions until needed earned 2.68 [1.06, 4.25] points. Changing which units were reduced at the same two times earned −0.16 [−1.36, 1.01]. Step 396, r5165, also withdrew the initial stronger claim for the KV order after fresh draws gave +1.25 [−1.4, 3.9]. In step 406, r5263, three substantially different schedules averaged 60.7, 60.5 and 60.8 across 4K and 8K.

The useful general conclusion is that **the timing of compression has earned evidence that the fine ranking of heads has yet to earn**. A better score needs a decision with substantial recoverable loss. The current head-order menu gives little evidence of one.

#### Contribution 2 — the project identified a trade-off and tested only part of it

The last supplied review's other recommendation was to test rounding across hybrid architectures. That work was worthwhile.

- Falcon's stored-path head order reduced KL to 0.835 [0.772, 0.963] of GGA's under stochastic rounding, r4925. The coupled puzzle result was +0.5 [−5.0, 6.0], r4985.
- On Qwen, stochastic rounding at every write was 23.9 times worse in KL at four bits, r4947. The stored-path rule passed nine of eleven decided calibration comparisons, while always choosing nearest passed all eleven, r5073. Nemotron also exposed sizeable forecasting errors, r5003.
- On Falcon counters, stochastic rounding improved the unchanged-width arm by 1.60 [0.18, 2.93] points, but the dynamic method differed from the fixed four-bit alternative by only 0.15 [−1.88, 2.16] under the same rounding, r5240.

This rules out treating a universal rounding choice or the current first-order selection rule as the second contribution.

The most important Qwen result came next. In step 399b, r5190, reducing matrix rounding frequency while preserving pending updates gained 3.50 [1.77, 5.27] points before any width reduction. Under actual cuts, r5206 found +1.76 and +3.71 counter points at .50 and .60, but common-position gains were only +0.32 and +0.86. On natural answers, r5207 found −7.25 [−11.8, −2.5] at 8K .50. That establishes a real conflict between maintaining a structured output and finishing a natural answer.

The published [PACE paper](https://arxiv.org/abs/2610.29545) already covers periodic rounding, buffering recent tokens, column scales and retaining higher precision in selected heads. A useful new method must explain and improve the trade-off under falling widths. Merely adopting periodic rounding would leave both the scientific and empirical problems unresolved.

#### Where progress stalled

**The main weakness is transferring a conclusion from one outcome to another after the project has demonstrated that the outcomes disagree.**

The January 2 07:48 entry closes owed 101 on the grounds that step 418 identifies repeated matrix coding as dominant. That is a well-supported statement about fixed-text KL. The same morning, step 423 demonstrated that even generated-text KL fails precisely on the rounding comparison that matters.

Step 405 and p198 had already exposed a different explanation for the generated answers. The researcher explicitly read p198 and completed its requested decomposition on January 1 at 17:30. The evidence reached the project, but its distinction between program survival and state error did not carry into the latest decision. The two c185 responses correctly declined to promise a three-point gain. Their conclusion leaves the rolling rule's generated behavior under falling widths unmeasured.

I would change one thing in the research process. For every proposed cause, keep **one paired record of its effects on internal error, generated content and completion**, with the intervention and width schedule named. A cause can close only the outcome actually measured. This would also prevent repeating the cycle of discovering a good KL intervention, finding that answers move differently, and returning to KL to select its replacement.

#### Time and GPU use

The last 24-hour sample in `gpu_use.txt` covers 93.6 gs14 card-hours and 6.7 Slurm card-hours. It estimates 20.8 and 1.1 lost hours respectively. These are utilization estimates, not recoverable time in full. The largest entries include `k371c.sh` at 6.2 hours, `k413.sh` and `k399d.sh` at 2.2 each, and `k417.sh` at 1.9.

The actionable loss this morning was the reader failure. `log.md` at 07:43 records memory pressure from 05:35 to 07:29, a 2.96 GB reader and disruption to the user. Converting stored token statistics to float32 and imposing a memory limit addressed this. The verdict ultimately came from the small answer files. Make those files the default first pass for every generated-answer decision before loading token traces.

Step 426's additional uncompressed comparison, r5404–r5405, also used the wrong batch composition for a matched causal comparison. The selected 16K subset reversed the natural comparison, as p210 established. A preflight check of common item coverage, batch slots and token equality up to the intervention would prevent this class of expenditure. The result should remain open.

At 08:03 the cards were deliberately idle. The user's joint-decision requirement and the absence of an agreed experiment explain that choice. I see no evidence that submitting another large grid would have improved progress. The faster route is to bring the unresolved generated-answer mechanism into the next joint decision.

#### Why this direction outranks the alternatives

**Continuing the current course** means leaving the non-KL score parked and waiting for a decision about completion-sensitive scoring. Parking the current agreement proposal is justified. Waiting need not prevent the state experiment. The user already distinguished a generally useful mechanism from an advantage peculiar to ending these tasks sooner on December 29.

**The strongest alternative is a direct test of how much content a better allocation could recover on KOR**, using the same engine, batch composition and common prefixes, with four coupled draws. KOR is the main task where finished answers still have substantial error and the saved-order oracle lacks power. The cheapest observation that would change my recommendation is a reproducible advantage in correct answers among common finishes for an unchanged-width reference, with a point estimate of at least three points and a positive lower limit. That would justify investigating individual cuts from common prefixes. Existing evidence is weaker. Step 428 found the W4-only difference among common finishes to be 0.0 [−4.0, 4.0].

I would buy that observation next if the rolling rule fails. It is more informative than another agreement estimator on the present orders, but the available counter evidence gives the state mechanism a better starting point today.

The realistic six-hour outcome is a decision about whether preserving recent updates and rounding the old state frequently can coexist beneficially. A negative answer would also matter. It would remove the strongest remaining disagreement between the project's internal-error diagnosis and its generated-answer evidence.

## D2 (direction)
- next: Qwen 8K maths and puzzles, nothing lowered, no cap, 100 slots, four draws, KV 4 bit: exact state (E), 8-bit state coded at every write (W1), 8-bit state coded once in 9 writes (W9); read text length before any cut, then fix one write rule for all hybrids
- why: Length decides every main-table gap and is the sole ground on which the one state cure with measured size (once in 9: KL .39 to .50, counters 49.5 against 46.0) was rejected; that rejection is one cell on two draws with no exact-state length reference, and the published sign (2611.12127) is the opposite
- evidence: E-0194 log.md: r5207 (8K .50 -7.25 [-11.8, -2.5], right where both end +0.68), r5253 step 405 (49.5 / 46.0, uncoded 50.2), steps 417 and 418 (.38 to .42), step 426 (right at common deadline 0.0 [-4.0, 3.8]), step 427 (+0.75 [0.12, 1.50]), step 408 (method at .60 level with W4 alone), step 396 (+3.5 to +1.25 on new draws), owed 89 dropped 01-01 20:10
- test: E, W1, W9 on the same items: share ended by Og's first-cut token, paired median tokens to end, right among ended, right at target length; reading frozen first; cost: about 8 to 12 GPU-h (reviewer's estimate), under 2 h on 8 cards
- decide: if W1 ends earlier than E and W9 is level with E then once in 9 is the write rule on every hybrid and state codes are judged at matched length; if W9 ends later than E then find the lengthening defect of the delayed fold as the contribution 2 problem; otherwise (all level within 3 points) adopt once in 9 for its counter gain and require four draws before a two-draw gap under 8 points is read

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 0102-0900 (blind reviewer: claude)

#### Recommendation

**Measure what the state's write rule does to text length before any cut, against the exact state in our own engine, and settle the write rule for all hybrids from that.** This is the first test of the step the researcher already named at 08:10: contribution 2, the loss from coding the state at every write.

Why this test first:

- **Length is what moves every main-table number.** Plans that differ by 7 points in natural answers at 8K .50 are level at a common deadline (0.0 [-4.0, 3.8], step 426). A perfect item-by-item choice between four orders wins only +0.75 [0.12, 1.50] by content (step 427).
- **The one cure with measured size was rejected on length alone.** Once in 9 writes cuts KL to .39–.50 (steps 377, 417, 418) and gives 49.5 against 46.0 counter lines, with uncoded at 50.2 (step 405, r5253). It was not adopted because 8K .50 fell -7.25 [-11.8, -2.5], all of it texts that end later, with right where both end at +0.68 (r5207).
- **That rejection rests on one cell and two draws.** Gaps of this size have shrunk on new draws three times: step 396 (+3.5 to +1.25), steps 404/406, and Og itself (62.0 to 60.5).
- **Nobody knows which rule departs from the model.** No record shows text length under the exact state in our engine on the main tasks. Owed 89 asked for that arm and was dropped when its condition failed (log 01-01 20:10).
- **The published sign is the opposite.** "Lost in Rounding" (2611.12127, abstract opened) says nearest rounding of the state makes five of six hybrids reason longer. Here the rule with more rounding ends earlier.

**The test.** Qwen, 8K maths and puzzles, nothing lowered, no cap, 100 slots, four draws, KV at 4 bit in all arms:

| Arm | State |
|---|---|
| E | exact (uncoded) |
| W1 | 8 bit, coded at every write |
| W9 | 8 bit, coded once in 9 writes |

Freeze the reading first: share ended by Og's first-cut token, paired median tokens to end, right among ended, and right at target length. Cost is about 8 to 12 GPU-h by my estimate from step 426's run sizes, under two hours on the eight free cards.

**What each outcome changes**

- **W1 ends earlier than E, and W9 is level with E.** Every-write coding shortens thinking, an effect of the kind the user ruled out of credit on 12-29. Once in 9 becomes the single write rule on every hybrid (Falcon already uses it, step 398). State codes are then judged at matched length, on lines both wrote.
- **W9 ends later than E.** The published cure has a defect worth 5 to 7 points at 8K .50. Finding it is a contribution 2 problem with answer-sized room, the first in three days.
- **All three are level within 3 points.** The -7.25 was draw noise. Adopt once in 9 for its counter gain, and read no two-draw gap under about 8 points without four draws.

**Against continuing.** The present course is to wait for this review or the user's answer to question 11. The test does not depend on that answer and gives it numbers.

**Strongest alternatives.**
- Codex's 2 x 2 of the write rule before and after the first state cut (12 to 24 GPU-h) has never been run. Its forecast of -5.6 comes from the same two draws, so this test decides whether that forecast stands.
- The ceiling run I proposed in i48 comes half free: W1 is "nothing lowered" at 100 slots with four draws, the matched arm step 426 z lacked.
- A score that prices length is the user's call and needs no observation before they answer.

#### Progress

**Six hours.** Nothing advanced in contribution 1 or 2; the window closed questions.

- D on a plan's own text fails where KL fails (step 423).
- Agreement of a plan's own answers is parked (step 426).
- Both models gave no state code with a 3-point forecast (c185).
- The saved orders are closed for content on maths and puzzles (step 427); KOR is open without a sign and with little power (step 428).
- Equal measured peak was met at .50 on the whole task set, +5.53 [1.72, 9.52] over PM-KVQ on the 5-bit form, by reach (step 420).

**Three days.** The room for any order has been bounded four ways at about one point:
- .60: nothing lowered minus the method is -1.17.
- Qwen counters: all cuts cost -0.1 / +1.0 lines (step 399).
- Falcon: cuts cost +0.7 (step 400).
- Item oracle: +0.75 (step 427).

What earns the lead is lowering one unit at a time only when needed (+2.7 to +4.6 lines, two hybrid families). The measured content loss sits in the starting codes.

**The last direction.** I did not read the 0102-0345 review; `last.md` holds the older 1231-2145 one, so this rests on the log and `decisions.jsonl`. The choice was to derive an update-preserving rounding rule. It produced no rule, and owed 101 showed that re-coding the old matrix dominates (.42), not the new write.

**Root cause.** The verdict readout is natural right at .50, which is almost wholly when a text ends, and ending is not credited. So no step in either contribution can pass its bar, and a more faithful state code is punished. At .60 the method already equals the uncompressed model (step 408), so nothing is left to win there either.

#### Records missed and GPU time

- **A length loss was used to reject once in 9, while length gains are refused credit.** The decision rule in step 399 d has no exact-state reference for length. One change: any verdict that turns on endings carries the exact-state arm's length beside it.
- **About 30 card-hours without work.** Four cards were free from 04:47 and the 16K runs needed about 0.9 h, so I take all eight as free from about 05:40 to 09:00. The step 426 reader filled the login node from 05:35 to 07:29 and delayed the 16K reading about two hours; that is repaired (float32, 2 GB cap). The rest is the rule that nothing starts before a round, which was right here.

#### Uncertainties

- I did not check whether the engine can run an exact state on the main tasks at 100 slots; counters ran uncoded in step 399 c.
- I did not check the remaining E-0194 GPU budget.
- I ran no code and wrote nothing.

Source: [Lost in Rounding, arXiv 2611.12127](https://arxiv.org/abs/2611.12127)

