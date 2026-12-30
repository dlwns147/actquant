# Research review 1230-1545 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-30 15:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1230-1545 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" --blocker B1="<how it is resolved>" --blocker B2="<how it is resolved>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: The running N8 replay cannot measure divergence from an unchanged reference over its declared full window.
- evidence: E-0194/code/mk301.py:53-65 inserts a final K-head cut in R. code/mk300g.py:24-34 inherits it. code/read300g.py:7-17 ignores R's first cut. info300g.json shows overlap in 31 of 40 N8 texts, totaling 2,272 positions.
- fix: End every paired sum at the earliest of the reference's first cut and the arms' common end. Use the frozen whole span from X's first cut, report full-window sensitivity, and repeat with an uncut reference only if the verdict changes. Apply the same correction to step 301 and centralize the reader.

## B2 (blocker: the running step may be invalid)
- claim: read300g.py evaluates N8 real-queue KL past the reference row R's dummy K0->3-bit cut on >30 of 40 texts, and mislabels the frozen span (lo=.5 vs whole span lo=0. in mk300g.py).
- evidence: E-0194/code/mk301.py:63 inserts ['K',0,0,3] at last for R; E-0194/info300g.json has e.g. y1960339_300gR#1 cut at 9267 vs XN8_50 end 9392 (125 tokens past cut) and y1960127_300gR#1 at 5508 vs 5634 (126 tokens); E-0194/code/read300g.py:8,17 ignores R's cut time; read300g.py:14 labels lo=.5 'last half (frozen)' contradicting mk300g.py:2 and read300g.py:1.
- fix: Before deciding on r3893-r3900, truncate every paired sum in read300g.py at min(e, e2, I[f'{g}_300gR#1'][1]) and align the frozen label with mk300g.py's whole span (reporting last-half beside it); move clean-window truncation into a shared reader helper for future steps.

## D1 (direction)
- next: Finish step 300 on its frozen rule; beside it (1) run the held fill rivals (PM-KVQ on a plain 8-bit, GGA+PW mean 5, fixed 4-bit and 3-bit fill state) on the counters at .50 and .60 as soon as F / X passes, and (2) run a period sweep on held plans (PER 2, 3, 5, 9 at all-2/3/4/6-bit and X's last plans) to price slots against bits per head in the one queue
- why: Fill is published (PACE, LeapQuant) and makes a fixed 4-bit state nearly free, so X's lead must be shown again with fill on both sides; the period is the only untested head-level unit, it answers the user's 13:58 question (bits against storing loss), and the gradient price is now accurate enough to derive and test a cost model (G-32)
- evidence: r3857-r3864 fill/each total KL .598 / .531 / .380 at 4K / 8K / 16K last plans; r3873-r3874 control .976-1.031; read300a.txt fill price .90/.95/.97 of measured at 6/4/3 bit, 1.49 at 2 bit, measured 4.66 vs 75.13 m nats at 4 bit; 81 orders none 3 % below X (steps 294, 298b); r3865 split queue 1.02-1.32; meas299b.py:9 PER; ring 1,622,016 B a row; log 15:07 rivals built and held
- test: PER sweep on the 8 texts of step 299, plus X-fill against the best fill rival in right lines on the counters at .50 and .60, 100 texts, paired; cost: about 1-2 GPU-h for the sweep (15 min wall on 4 cards), about 0.5 GPU-h an arm for 4 rivals x 2 caps = 4 GPU-h; my estimates
- decide: if the best fill rival comes within the paired interval of X-fill at .50 then the gradual criterion has no lead under fill and the work moves to the (width, period) price alone; otherwise X-fill is the method and, if damage at PER 3-5 for wide or fast heads is within 10 % of PER 9, slots enter the queue as units and are tested on real queues against G (bar 3 % KL, then +2 points on the counters); if the sweep shows no head class tolerating a shorter period, the period stays 9 and fill is a published part, not a claim

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1230-1545 (blind reviewer: claude)

#### Recommendation

**Keep step 300 running to its frozen reading, and add two things beside it now: fill in the rivals, and the rounding period as a priced unit.** Step 300 swaps the state's write rule from rounding at every write ("each") to rounding once in 9 writes ("fill"). The slot count, and so the period, is still a constant nobody chose.

1. **Run the rivals with fill as soon as F / X passes.** They are built and held (log 15:07): PM-KVQ on a plain 8-bit state and on GGA+PW mean 5 bit; add a fixed 4-bit and 3-bit fill state. Run them on the counters at .50 and .60.
   - Fill is published, so any rival may use it. CHARTER §1.1 names PACE among the state methods to beat, so this is an owed baseline, not an optional check.
   - Under fill a whole state at 4 bit costs 4.66 m nats a token against 75 under each, and 3 bit costs 12.9 against 49 (`read300a.txt`). A fixed 4-bit fill state frees half the state from token 0 almost free.
   - Fill may therefore help the fixed-state rivals more than X. Whether X's criterion still leads once everyone has fill is the question the goal is judged by.

2. **Measure damage against period on held plans.** `code/meas299b.py:9` already reads `PER` from the environment, so no build is needed.
   - Arms: all heads at 2, 3, 4 and 6 bit, plus X's last plans at 4K, 8K and 16K, with PER 2, 3, 5 and 9, on the same 8 texts as step 299.
   - The slots are bytes: 264 B × 768 heads × 8 = 1,622,016 B a row, about 23 % of a 7 MB state and about 30 % of the all-2-bit floor.
   - If wide or fast heads lose little at PER 3 to 5, their slots become the cheapest cut in the queue, taken before any KV cut. It is also a head-level lever that lowers the floor's bytes without pruning or token positions; at .50 the remaining answer room is reach.
   - My estimate: half the slots is about .8 MB a row, roughly 170 more tokens of 2-bit KV. That is modest (key rows gave about 590).

**Why this is the direction.** The user asked at 13:58: "왜 손실이 저장할때만 생기는 거지? 그걸 비트로 보상이 안되나? 저장 손실에 대한 근본적인 해결책이 뭔데?" I found no written answer to the bits part in the log, though I did not read every chat reply. A price of bits against rounding frequency, per head, in the same queue as KV, is that answer.

It is also the first place where a derived cost model can hold (G-32). Under fill the gradient price forecasts measured KL at .90 / .95 / .97 at 6 / 4 / 3 bit; under each it was 5 times low at 4 bit and ordered 4 and 3 bit wrongly (r3877, log 14:54). So the model can be tested directly:

- **Slow heads** keep content in the stored matrix; damage should fall about as 1 / period.
- **Fast heads** keep content in the exact slots; they should need only as many slots as their memory length, almost whatever the matrix width.

The PER sweep confirms or kills that shape in minutes.

**Against continuing as is.** Step 300 alone (F / X, G / F, counters FH / FK) will show that a published write rule helps X. It cannot show that anything of ours is better, and the lead already forecasts G / F at .97, "fails by a hair" (`mk300g.py:5`). Without item 1 the result does not bear on the goal; without item 2 no candidate of ours follows it.

**Strongest alternative nobody has measured.** Claude's shock-at-the-cut test from round i12 (76 slow heads at 2 bit from the start, against cut at token 1,024) is kept in `plan.md`. I rank it below the PER sweep: under fill the slow 2-bit heads did gain (mix .711 against fill .598, r3857), so the puzzle it was meant to explain has shrunk. It is worth about 0.5 GPU-h only if 2 bit stays 1.5 times over its price after the sweep.

#### Progress

**Six hours (09:45 to 15:45).** The last chosen direction (D1 + D2) was run and answered within 45 minutes.

| Test | Result | What it settles |
|---|---|---|
| Round 2 of step 294 and its held-back check (r3811–r3828) | Two directions pass Holm; on held-back texts none is 3 % below X (.991 to 1.021) | The loop ended by its rule |
| D1, a queue chosen per text | Best queue a text, read on its other blocks, 1.011 [.964, 1.050] (log 10:09) | Averaging over texts hid no gain |
| D2, X against its own end widths from token 0, counters (r3829, r3830) | +22.5 [18.9, 26.2] at .60, +56.2 [53.1, 58.9] at .50 | Gradual lowering pays in content; the fixed plan is X's own, not the best static one |
| Steps 296, 298, 298b | 76 slow heads at 2 bit cost 3.4 times their price; corrected in a real queue .989 [.975, 1.003] | Retired; 81 orders, none 3 % below X |
| Step 301 (r3865–r3872) | Learned whole-plan price for the late half: 1.02 to 1.32 of X | That form of the whole-model score ends |
| Step 299 (r3857–r3864, r3873, r3874) | Fill against each at X's last plans: total KL .598 at 4K, .531 at 8K, .380 at 16K; control without the write correction level (.976 to 1.031) | Rounding at every write is the cause; the correction is not |
| Step 300a (r3877–r3884) | Gradient price valid under fill | The score failed because of the write rule |

Step 300b (r3893–r3900) and the counters runs (r3890 at .50, r3891 at .60) are in flight. r3891 and six replay parts have returned with all checks passing; no grade is on file yet.

**Three days.** 12-27 and 12-28 built X and the baseline table. 12-29 showed that right meant ended, and built the counters. 12-30 morning closed order and price. 12-30 afternoon found the first lever in three days that moves KL by tens of percent, against 1 to 2 % from 81 orders.

**Left open by the last direction.**
- Goal (a) against the best static plan under fill is untested.
- Fill is untested in answers.
- Equal measured peak is untested for fill: the engine still allocates the old queue beside the ring (log 15:07).
- All of it is one model.

**Root cause of the stall.** What was known did not reach the choice. E-0187's arm Q9 halved forced KL at equal bytes on 12-22. It was dropped because maths and puzzles fell 1.7 [−4.1, .6], every lost item a text that had not ended. The user ruled on 12-29 15:1x that ending is not what allocation is judged by. Nothing reopened the decisions that had been closed on that yardstick, so two more days went to prices built on a write rule that breaks the first-order price. The three reviews before this one, mine included, did not find it either; the user's questions at 13:44 did.

#### Records missed, GPU time lost, and the one change for each

- **Q9 closed on a retired yardstick.** About a day and a half and roughly 15 GPU-h of price search (steps 293, 294, 298, 298b, 301) came after the ruling that should have reopened it. It could happen because closed items in `score_history.md` and the graveyard do not name the measure that closed them. One change: each closed item carries its closing measure, and when the user retires a measure, every item closed by it is listed and re-judged the same hour.
- **gs14 idle about 2 hours on all 8 cards (11:46 to 13:53), about 16 card-hours.** The lead misread the site rule about 9B weights and logged "nothing else ready would change a decision" (log 11:46, admitted 13:44). The same pattern was named in the last two reviews. One change: `plan.md` always names one independent run that is ready; today that would have been Q9 on held plans.
- **The turn to the 9B.** It was the lead's alone, although p144 (all three models) had put it second; my last review also recommended it in parallel, which was wrong against the user's words of 05:45–05:47. About 1.7 GPU-h ran (r3841, r3843) and the rest was cancelled. The user's rule of 13:47 already ends this.
- **Three launches failed in tests rather than in the engine** (r3853–r3856, r3876, r3888). They cost minutes each. The CPU self-test did not call `main()`; make it do so.

#### Notes on the running step

- **The frozen span is stated two ways.** `mk300g.py:2` says KL from X's first cut to the end; `read300g.py:14` labels the last half as frozen. Say which one decides before the numbers are read, and tell the other beside it.
- **Reference cut.** `read300g.py:17` sums to the end of the text. In step 294 the reference row's own K cut in the last block moved a ratio by about 1 % (.984 to .974). That is harmless for the .90 bar and the same size as the margin on the .97 bar. I did not open the fG specs to see whether their reference row is clean; check before reading criterion (2).
- **Fill may lengthen maths texts.** Q9's only losses were texts that did not end. At .50 that means more texts stopped by full memory, so N4 / N8 answers can fall while the counters rise. Before any maths run, freeze how that is told: ended by itself %, length against the uncut model on the same item, and right among ended.

#### Uncertainties

- Step 299 is held plans, 8 maths texts, KL. Real queues hold the last plan only briefly; the earlier plans' 13 to 21 % is nearer to what a whole text will show (the lead says so, log 14:09).
- The reach figure for halved slots is my arithmetic from the ledger, not a measurement.
- I opened the [PACE abstract](https://arxiv.org/abs/2610.29545). It describes rounding every few tokens from a buffer and keeping the longest-retaining heads at 8 bit. It does not say whether the period is per head, and it does not mention KV. That the period is global, and LeapQuant's details, are the project's reading; I did not open LeapQuant.
- A per-head period may turn out level with a uniform one. Then fill is a published part of the method and the claim stays the joint criterion.
- I ran no code and wrote nothing.

## D2 (direction)
- next: Finish step 300 on 4B, correct the reference window, and measure the buffered write rule's content gain at matched reach before testing a trajectory-trained allocation predictor.
- why: Repeated state rounding produces large avoidable damage and distorts the existing price model. Earlier whole-plan predictors improved held plans but lost on gradual schedules. The buffered rule changes both the damage and its predictability.
- evidence: E-0194 r3857-r3864 and r3873-r3874, read299*.txt: final held-plan KL ratios .598/.531/.380. r3877-r3884, read300a.txt: 4-bit prediction improves from 14.12 versus 75.13 to 4.43 versus 4.66. r3865-r3872, read301.txt: learned late prices 1.022-1.322 times X. grade269b.txt: X 63.3/70.6 correct lines.
- test: Use saved step 300 outputs for clean whole-window F/X and G/F at N4 and N8 .50, then compare X, F and uncut Z through the same token limit and on new matched recall errors at .50/.60. If worthwhile, test eight equal-byte exchanges on actual buffered continuations before fitting a predictor.; cost: No additional GPU time for corrected grading. Approximately 1-3 GPU-hours for the proposed exchange screen, plus measured-peak and natural-answer validation if supported.
- decide: Adopt buffered writing for validation if F/X is at most .90 with upper confidence limit below one at both lengths. Adopt new prices only if G/F meets the frozen .97 rule. Require the frozen two-point counter gain with positive paired interval for a content win. If reliable exchanges recover at least 3% whole-window KL, fit and refit the trajectory predictor. Otherwise retain the best validated queue and stop local repricing.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish step 300 on the 4B model, then test whether the new state-writing rule preserves more correct content within the memory limit.** This is the strongest lead in three days. It changes the source of the damage that the allocation score has struggled to predict. It also provides a substantially better setting in which to develop the whole-plan predictor the user requested.

There is one immediate correction. The current N8 replay again changes the reference model near the end of the text. Correct the reading before deciding whether the new method passes.

I would spend the next six hours on three comparisons, in this order.

1. **Does rounding less frequently improve a real gradual allocation?** Finish the existing X, F and G comparison, with the corrected reference window. X is the current method, F uses its prices with the new write rule, and G recalculates the prices under that rule.
2. **Does the improvement preserve useful information?** Grade the existing counter generations both over all required lines and within the common token limit. Measure newly introduced recall errors separately from errors inherited from earlier lines.
3. **Can a better allocation exploit the new write rule?** If G does little beyond F, measure whether a whole-plan predictor fitted to actual gradual schedules can identify better exchanges between state and KV heads. First establish that those exchanges have enough recoverable loss to justify fitting it.

Keep the 9B transfer stopped. The user's latest direction is explicit in `process/goal_sources.md:457–460`. Put the next consequential choice to the three models blind before committing the GPUs.

#### What changed in six hours

The last review's two selected directions produced useful answers.

| Question | Evidence | What it establishes |
|---|---|---|
| Can direct search improve X's order? | E-0194 r3811–r3818, r3823, `slope294.txt` | Two directions survived correction for multiple comparisons. Together they gave 0.998 [0.977, 1.022] times X's KL on the held-back panel. No useful improvement demonstrated. |
| Could a different queue for each request help? | `pertext294.txt`, 16 texts, 38 queues | Choosing retrospectively on the same tokens gives 0.920 times X's KL. Choosing on one half of the blocks and judging on the other gives 1.011 [0.964, 1.050]. The apparent opportunity largely disappears. |
| Does gradual allocation improve content? | r3830, `grade295.txt` | Against X's own final widths applied from the beginning, gradual allocation gains 56.2 points at .50 and 22.5 at .60. At .60 the gain survives matching reach. |
| Can the learned whole-plan score improve the expensive late part? | r3865–r3872, `read301.txt` | Switching from X to the learned price halfway through gives 1.106–1.216 times X's late KL at N4 and 1.022–1.322 at N8. Neither fitted version earns adoption. |
| Can changing how state is stored remove substantial damage? | r3857–r3864, r3873–r3874, `read299*.txt` | Rounding once per nine writes reduces total KL at the final held plans by approximately 40%, 47% and 62% for N4, N8 and N16 respectively. |

The per-request result is sufficient to defer a selector based on earlier observed losses. It leaves open prediction from information available before compression. There is little reason to prioritize that experiment over the much larger effect in step 299.

The gradual-versus-static result is important. It establishes a real benefit from changing widths during generation. The remaining question is how much better the **choice of widths and their order** can become once the storage mechanism improves.

#### What happened to the whole-model score?

The evidence supports a narrower conclusion than the repeated statement that there is no gain left in allocation order.

The predictor trained on whole-plan KL improved held end states by 23% and 15.9% in steps 236b and 240b. On actual gradual schedules, step 243 found its two variants **6.1% and 4.1% worse** than X across six conditions. Step 301 now rules out one plausible explanation for that failure. Even after preserving X's early choices, switching to the learned scores late fails.

The user asked whether a whole-allocation score works and whether an ActQuant-style predictor can be used. The answer is that **the training target matters substantially**. A predictor can rank plans held at fixed widths and still make poor decisions about an evolving schedule. The project has tested learned prices, direct search and one correction round. It has yet to demonstrate a successful iterative predictor trained on the actual gradual trajectories selected by its own search.

The history was available and eventually applied. `score_history.md` records meaningful static wins from alternatives to the gradient, including HG7 at 7 MB. `partner/p149` and the 14:03 log entry correctly brought the distinction between static and gradual performance back into the decision. Keep the negative result specific to the score and search actually tested.

#### The root cause now worth pursuing

The past three days expose two different problems that have repeatedly been judged together.

**First, the benchmark rewards reaching the answer.** On December 27, the fixed-state P8 rival lost primarily through running out of memory (`E-0194/log.md`, 23:05 and 23:48). On December 28, changing forgetting produced large gains on natural answers. On December 29, that same kind of intervention lost 21.2 points of correct counter lines and introduced additional long-distance recall errors (r3572). At N4 .50, all 143 of X's 400 misses are associated with reaching the memory limit (`room257.txt`, r3757–r3758).

This explains why a better prediction score can fail to improve natural-answer accuracy and why a worse storage rule can appear attractive on mathematics. The user's concern about generality is supported by the project's own interventions.

**Second, the recurrent state is repeatedly quantized while it is also being updated.** The stored error changes the next quantization operation. A price measured around the accurate state can consequently misrepresent the cost of an entire sequence of writes.

The strongest new evidence is the change in the quality of the existing score when the writing rule changes.

| State width | Old predicted / measured KL | New predicted / measured KL |
|---|---:|---:|
| 6 bit | 2.55 / 2.75 | 0.61 / 0.67 |
| 4 bit | 14.12 / 75.13 | 4.43 / 4.66 |
| 3 bit | 25.54 / 49.15 | 12.57 / 12.92 |
| 2 bit | 460.41 / 236.89 | 237.31 / 158.88 |

Figures are millinats per token for uniform-width plans (`read300a.txt`, r3877–r3884). The new rule restores the correct ordering of widths and substantially improves calibration at 3–6 bits. The 2-bit prediction remains approximately 49% high.

This is an unusually productive result. It gives the researcher a way to improve both the storage method and the model of its cost.

There are three qualifications.

- The 8K and 16K results in step 299 use those lengths' **plans** on the same 3,072–5,120 token observation window. They provide no direct evidence yet about the accumulated error after generating 16K tokens.
- Removing the old write correction changes little in r3873–r3874. The new rule also changes the handling of pending key vectors. The earlier E-0187 control D4 gives strong supporting evidence for matrix rounding as the major cause, with KL 0.00922 against Q9's 0.00894 and the original 0.02132 (`E-0187/results/stage1.json`). The precise contribution of each change remains uncertain.
- The improvement in aggregate prediction does not ensure better head selection. Old and new head rankings correlate at 0.963–0.975. G versus F is therefore particularly informative.

#### Why this lead took so long to return

The decisive earlier record was E-0187. Its buffered Q9 implementation already cut KL by more than half, yet natural answers changed by −1.7 points [−4.1, 0.6], with additional failures to finish. That was a reasonable reason for caution at the time.

The evidence relevant to that decision changed on December 29. The counter task made it possible to measure content independently of voluntary termination. Step 242 had also identified feedback between stored errors and quantization scales. Together those findings supplied a new reason to test Q9 on X's actual schedules.

The record was known. `score_history.md` explicitly includes Q9. The missing step was **reconsidering the earlier rejection when its evaluation condition changed**. Round i12 finally did this at 13:53.

I would change the research record so that every retired method includes the condition that would reopen it. For Q9 that condition was an evaluation where preserved information could be measured separately from finishing. When step 268 established such an evaluation, the project should have surfaced Q9 automatically.

This change would yield stronger ideas faster than simply commissioning more independent proposals around the current price formula.

#### The cheapest decisive next test

#### 1. Correct and finish the existing comparison

`code/mk301.py:53–65` inserts a 3-bit K-head cut in the final reference block. `code/mk300g.py:24–34` inherits that reference table. `code/read300g.py:7–17` discards the reference metadata when choosing the end of each paired measurement.

From `info300g.json`, **31 of 40 N8 texts extend beyond the reference's first cut**, covering 2,272 of 169,431 scheduled X-window tokens. None of the N4 windows overlaps it. The affected fraction looks small, but late losses are concentrated enough that the decision should be checked.

The previous review identified the same defect and `read285.py` already documents the correction. Use the saved per-token outputs, cut every comparison at the reference's first change, and report the original window alongside it. Apply the same correction to step 301. No new GPU work is needed unless the decision changes.

There is also a reading ambiguity. `mk300g.py:2–4` freezes the **whole span**, while `read300g.py:14` labels the last half as frozen. Use the whole span for the decision, beginning at X's first cut for all three arms. Keep the last half as supporting evidence.

Preserve the existing thresholds.

- F/X at most 0.90 with the upper confidence limit below one at both N4 and N8 supports the new write rule.
- G/F at most 0.97 with the specified confidence requirement at one length and no deterioration at the other supports recalculating prices.

If F succeeds and G fails, retain X's ordering under the new rule. That is a useful method improvement even if the original score survives.

#### 2. Establish how much useful content can actually be recovered

The current counter test has a subtle limitation. At .50, X gets 63.3% of required lines right and ends at 6,285 tokens. The uncut Z gets 70.6% over its full output. At .60, X already matches Z at 70.6% (`grade269b.txt`).

The apparent 7.3-point opportunity at .50 includes lines that X cannot physically write. In `partner/p139.md`, Z writes 1,381 additional correct lines between tokens 6,285 and 6,797 alone. That accounts for **3.29 points of the 7.3-point difference** across 42,000 required lines, before counting anything later.

Use the saved Z, X and F generations to calculate:

- Correct required lines through the same token limit for all three.
- New recall errors on matched accesses where both generations had previously maintained the correct counter value.
- Missing lines, operation errors and arithmetic errors separately.
- Results by the distance to the earlier value, with uncertainty resampled by text.

`code/ext290.py` and `code/grade269.py` already contain most of this machinery. `code/grade300.py` currently reports correct lines, quarters, endings and token counts but omits the new recall errors promised in the 15:09 log.

Keep the frozen two-point improvement with a positive paired interval as the counter success criterion. If the matched Z–X difference is itself smaller than two points, record that the task has little demonstrated recoverable content at this reach. A failed two-point test in that situation would leave the storage hypothesis unresolved.

If F improves content, compare it against the strongest progressive rival with the same writing rule as a diagnostic, while retaining the user's settled baseline versions. PM-KVQ on GGA+PW mean 5 bits is the informative rival at both caps, with 52.2% and 62.9% correct lines. This separates the contribution of joint allocation from the benefit of a write rule available to either method.

Before claiming success, verify actual peak memory including the old queue if still allocated, temporary buffers and the 3,840-byte per-row counters. Report end-to-end tokens per second. The packed smoke in r3892 and the state-write time reduction from 29.66 to 10.71 ms are encouraging. They do not establish serving throughput or equal measured peak.

#### 3. The strongest unmeasured alternative

The best remaining score idea is a **whole-schedule predictor of the incremental cost of exchanging two cuts**, trained under the improved write rule.

The reason is specific. Step 298 showed that moving 76 slow heads from 2 to 3 bits can recover 6.65 millinats at the final plan, against a predicted 1.29. Paying for those bits elsewhere reduced the benefit to 8.5%, and the real gradual queue reduced it further to 1.1% (`read298.txt`, `grade298.txt`). A score for allocating memory must predict both the benefit and the cost of the exchange over the period for which it remains in force.

Before fitting anything, take a small number of competing equal-byte head exchanges at actual release points under F. Keep the entire prefix identical. Replay each continuation through its subsequent cuts, including the next change of the affected heads. Compare the sign and magnitude of realized KL differences against F's prices and G's prices on separate text panels.

My proposed first screen is eight exchanges on 8–16 texts at N4 and N8 .50, with an estimated 1–3 GPU-hours using the existing paired replay machinery. This is an estimate, since the packed engine's full replay cost is still being established.

If an exchange selected on one panel saves at least 3% of whole-window KL on the other with a positive paired improvement, there is evidence for the user's predictor loop. Fit it on actual trajectories, add the schedules it selects, refit once, and judge on fresh texts against both F and G. Use no correctness labels in the score.

If even the best reproducible alternatives fall short, continue with the better validated write rule and measure its long-output accuracy. Do not spend another round varying global price multipliers.

#### What would make the next six hours faster

The main delay was a decision about which question to pursue.

At 10:31, `partner/p144` put 9B second. At 11:05 the researcher promoted it after the held-plan correction missed its threshold. The gradual correction finished at 11:46. The log then explicitly records gs14 waiting for the 9B gate. The 4B storage experiment began at 13:54, after the user's intervention and round i12.

That is a **128-minute interval between the last gradual-price result and the first storage experiment**, equivalent to at most about 17 available gs14 card-hours if all eight were free throughout. The record does not establish that all those hours were recoverable. Step 299 was ready by 13:48, and the blind decision itself took about five minutes. The 9B jobs r3841 and r3843 consumed approximately 1.13 recorded GPU-hours together. The reference gate produced useful information, but it could not answer the user's current causal question.

The standing rule against copying model weights to gs14's `/SSD` is real (`process/sites.md`). It did not prevent the 4B work. The scheduling correction is to keep one independently agreed 4B causal test ready whenever a transfer job depends on Slurm. A failed score threshold should trigger reconsideration of the underlying problem before promoting the next model.

The current GPU evidence is less concerning. `gpu_use.txt` reports 31 observed gs14 card-hours at 63% mean utilization, 2% idle and 25% slow. The two identified slow spells belong to the fill-price computation. r3879 records approximately 294 seconds per text and completes successfully. Profiling that implementation is worthwhile before another large price fit, but the record does not justify counting all low-utilization time as wasted. The latest replay jobs began using the cards at 15:21.

The other recurring delay comes from copying experiment-specific readers. The reference-cut correction was already understood at 09:51 and reappeared in steps 301 and 300. Put the common-window calculation and validation in one shared reader, with a test that fails whenever a nominally uncut reference has a scheduled change inside the measured interval.

**Overall judgment:** The project has moved from searching for small improvements to X's prices toward a plausible cause of their failure. That is the largest advance of this review window. The next decision should depend on whether correcting that cause improves real gradual schedules and preserves useful information within the memory cap. The running experiments can answer most of that question once their readout is corrected. Their final results were still unavailable at the review snapshot.

## D3 (direction)
- next: Fix read300g.py's N8 reference-cut truncation and read r3890-r3900; validate the winning fill queue (G or F) against matched-codec fill rivals (PM-KVQ+GGA+PW 4/5-bit) on counters and on N4 .50 natural MATH/ZebraLogic answers; in parallel run a held-plan screen of joint (width, fold-period K_h) buffer reallocation across heads at equal bytes.
- why: Step 299-300a proved every-write state rounding caused both 52-67% of late state KL and the 5x gradient-price failure, unlocking a 2-4x cheaper state-vs-KV trade-off. Uniform fill (K=8) is published (PACE/LeapQuant), risks E-0187 Q9's -1.7 pp non-termination loss, and still leaves 158.9 m-nats at 2-bit while spending 1.03 bits/element of buffer uniformly on fast/high-bit heads; reallocating K_h per key-head pair tests the novel k94 GO/GO axis directly.
- evidence: read299c.txt (fill state KL .477/.418/.329x at 4K/8K/16K; no-correction control .976-1.031x), read300a.txt (fill gradient prices .90/.95/.97x of measured at 6/4/3-bit vs 5x error & inversion under each), facts299.md (E-0187 Q9 -1.7 pp [-4.1,+0.6]), log.md 13:48 (k94 GO/GO), log.md 15:07 (fillr300.py built, held), r3890-r3900.
- test: (1) Rescore r3893-r3900 cleanly + read r3890-r3891; (2) counters .50/.60 for fill-mode PM-KVQ+GGA+PW 4/5-bit (and PH/PK if G/F<=.97) + N4 .50 natural answers for the winning fill arm vs X; (3) 8-text held-plan screen (4K/8K/16K) of per-pair K_h in {0,2,4,8,16,32} + keeping 76 slow heads at 3-bit at equal total bytes vs uniform K=8 fill.; cost: ~3.0-3.5 GPU-h total (~2.0-2.5 GPU-h for matched-codec fill rivals + N4 .50 answer guard; ~0.5 GPU-h for held-plan (width, K_h) screen).
- decide: If fill beats X on counters (>=+2.0), keeps lead over fill-mode PM-KVQ+GGA+PW, and holds N4 .50 natural answers (not below X by >2 pp), adopt fill + G; if heterogeneous (width, K_h) cuts 4K/8K/16K last-plan state KL >=20% (or buys >=100 reach tokens at <=KL) over uniform fill, price (width, K_h) into the queue and test on counters/N4; otherwise freeze uniform fill + G and close measured-peak parity before 9B.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish Step 300 (`r3890–r3891`, `r3893–r3900`) after fixing the N8 reference-cut boundary in `read300g.py`, immediately validate `fill` + re-priced queue (`G`) against matched-codec `fill` baselines and natural-answer completion, and then test joint `(width, fold-period K)` allocation across heads at equal bytes.**

This window finally cracked the three-day stall. Eighty-one alternative cut orders failed to beat `X` because the dominant bottleneck was not the cut order under every-write rounding—it was **every-write rounding itself** (`Step 299`, `Step 300a`). Reusing the existing 8-slot PW buffer to fold once every 9 writes (`fill`, same ledger bytes, 2.8× faster state kernel: 29.66 → 10.71 ms/step) cuts held-plan state KL by **52% at 4K, 58% at 8K, and 67% at 16K** ([read299c.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read299c.txt)), removes the 4-bit vs. 3-bit inversion (75.1 → 4.66 m-nats at 4-bit; 49.2 → 12.92 at 3-bit), and restores the exact-state gradient price from 5× wrong to **0.90–0.97× of measured KL** at 6/4/3-bit ([read300a.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read300a.txt)).

However, **uniform `fill` (`K = 8` for every head) is not yet a validated method of our own**:
1. **Published codec vs. our allocator:** Periodic folding with a global period is published (PACE `2610.29545`, LeapQuant `2609.38166`; `k94` GO/GO). Because `fill` makes 4-bit state 16× cleaner, fixed-state rivals (`PM-KVQ + GGA+PW 4/5-bit`) will also jump sharply under `fill`. Until the already-built `fill` rivals ([fillr300.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/fillr300.py)) are run, we do not know how much of `fill`'s gain belongs to joint allocation (especially `G`, where state is now 2–4× cheaper relative to KV) versus the shared write rule.
2. **Natural-answer completion risk:** In `E-0187`, `Q9` halved forced KL yet lost **−1.7 pp [−4.1, +0.6]** on MATH/ZebraLogic because more texts hit the cap without ending ([facts299.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/facts299.md)). Even though the user rejected ending-rate as the *allocation objective* (12-29 15:1x), natural long-output accuracy remains the Charter D1 bar.
3. **The remaining 2-bit storage loss and unused buffer budget:** Even under `fill`, all-2-bit state still costs **158.88 m-nats** (13.0 m-nats at N4's end, 26.1 at N16's end), dominated by the 76 slow heads. Meanwhile, uniform `K = 8` spends **2,112 B/head (1.03 bits/element, 1.62 MB total)** on every head—including 8/6-bit heads and 357 fast 2-bit heads whose content decays in a few tokens. Freeing slots (`K: 8 → 0` or `2`, shared per key-head pair) on fast/high-bit heads frees ~0.5–0.75 MB—enough to keep all 76 slow heads at 3-bit (**0.15 MB**) or give them `K = 16/32` *and* still buy reach at `.50`. This directly tests the `k94` GO/GO gap (joint per-head choice of width and fold period with KV) and answers the user's 13:58 question (*"왜 손실이 저장할때만 생기는 거지? 그걸 비트로 보상이 안되나? 저장 손실에 대한 근본적인 해결책이 뭔데?"*).

#### Cheapest decisive test (~3–3.5 GPU-h total)
1. **Read `r3893–r3900` (with N8 truncated at `R`'s cut) and `r3890–r3891`** (0 GPU-h). Pick the better `fill` queue (`G` if `G/F ≤ 0.97` cleanly, else `F`).
2. **Reality check on `fill` (~2.0–2.5 GPU-h):**
   - Run `PM-KVQ + GGA+PW 4/5-bit` under `fill` (`fillr300.py`, already coded) on counters `.50` and `.60` (and `PH/PK` if `G` beats `F`).
   - Run one natural-answer check of the winning `fill` arm on N4 `.50` MATH/ZebraLogic against `X` (64.2).
3. **Held-plan screen of heterogeneous `(width, K_h)` at equal bytes (~0.5 GPU-h, 8 texts, 4K/8K/16K plans via `meas299b.py`):**
   - Compare uniform `fill` (`K = 8`) against reallocating the same 1.62 MB buffer by head sensitivity/speed (`K_h ∈ {0, 2, 4, 8, 16, 32}` per key-head pair) and trading fast-head buffer slots for 3-bit precision on the 76 slow heads (same total bytes).
   - **Decide:** If `(width, K_h)` cuts 4K/8K/16K last-plan state KL by ≥ 20% over uniform `fill` (or buys ≥ 100 tokens of reach at equal/lower KL), price `(width, K_h)` into the greedy queue and test on counters `.50` and N4 `.50` answers; otherwise adopt uniform `fill` + `G` (if it beats `fill` rivals and holds N4 answers) and close the 4B codec/score search before returning to measured-peak parity (removing the dual-allocated old queue in `joint300`) and 9B.

#### Comparison with continuing as-is and the strongest alternative
- **Versus continuing Step 300 as planned:** The current plan ([plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L2)) runs `PH/PK` and Claude's slow-head shock diagnostic (`2-bit from start vs. cut at 1,024`) while holding `fill` rivals unrun. That leaves the two hardest objections unanswered (whether `G` beats matched-codec `fill` rivals and preserves MATH/ZebraLogic completion) and spends time on a pure diagnostic instead of testing the deployable `(width, K_h)` remedy that uses the exact same `fill` mechanism.
- **Versus returning to 9B or measured-peak engineering now:** Explicitly paused by the user at 13:44 (*"그리고왜 9b로 갑자기 넘어가는 거지 근본적인 해결책이나 원인을 안찾거?"*). Those should resume once the 4B `fill` + `(width, K_h)` decision settles.
- **Strongest unmeasured alternative outside `(width, K_h)` — distribution-matched (non-uniform) 2-bit levels for slow heads under `fill`:** Step 296/i11 showed the 76 slow heads collapse to 0.27× scale at 2-bit, and Step 242 already showed oracle unrounded scales make them *worse* (1.19–1.24×). A zero-byte non-uniform 4-level codebook (or asymmetric clipping tuned to the fold residual distribution) could directly reduce 2-bit erasure without changing buffer layouts.
  - *Cheapest observation (~0.2 GPU-h):* Test non-uniform 2-bit levels on the 8 held-plan texts (`meas299b.py`) on 4K/8K/16K last plans under `fill`. Ranked second because `(width, K_h)` can eliminate 2-bit on those 76 slow heads altogether (costing only 0.15 MB of the 1.62 MB buffer) while also creating a genuine allocation contribution rather than a fixed codebook tweak.

---

#### Progress

#### Last six hours (09:45 → 15:45 Dec 30)
1. **Last review's chosen direction (`1230-0945`, D1 + D2) — executed and resolved:**
   - **Step 294 Round 2 + held-back check (`r3811–r3818`, `r3823–r3828`):** Closed fixed-menu price search near `X`. Only 2 of 19 directions passed Holm (K→2b dearer, all state dearer); on held-back texts 16–32 the combined step gave **0.998 [0.977, 1.022]** of `X`'s KL (best lead 0.991 [0.974, 1.009]).
   - **D1 per-text selector bound (`pertext294.py`, CPU):** Closed. Best queue per text on even blocks scored **1.011 [0.964, 1.050]** on odd blocks (within-text rank correlation 0.16).
   - **D2 Step 295 (`r3829–r3830`, `r3836`, counters 100 texts):** **Major advance on Charter Goal (a).** `X` beat its own end widths held from token 1 (`F`) by **+22.5 [18.9, 26.2]** at `.60` (70.6 vs. 48.1) and **+56.2 [53.1, 58.9]** at `.50` (63.3 vs. 7.1), and beat the settled static GGA+PW split at `.60` (41.6) by **+29.0 [24.7, 33.4]**. *Left open:* `F` is `X`'s end plan, not the optimal static plan; counters is one synthetic task on one model.
2. **Last-plan dissection and closing remaining order hypotheses (`r3832–r3840`, `r3844–r3851`, `r3865–r3872`):**
   - **Steps 296 & 298/298b:** Found 71% of `X`'s N4 `.50` end-plan KL is state (26.9 of 37.7 m-nats), with 76 slow 2-bit heads 3.4× underpriced (8.9 vs. 2.64 m-nats) and 1.32× super-additive. Yet repricing their 3→2 step ×5 gave only **0.989 [0.975, 1.003]** on real gradual queues (retired).
   - **Step 301 (split queue with whole-plan learned price):** Failed all four looks on 40 unseen texts (last-half KL **1.216 / 1.106** at N4, **1.322 / 1.022** at N8).
3. **Aborted 9B pivot (`r3841–r3843`, `r3852`):** Uncut 9B passed the counters gate (**90.15% right, 100% end**), 6b/4b laws passed, 3b missed by 0.0035; stopped at 13:44 on the user's direction to find the root cause first.
4. **Root-cause breakthrough — `fill` write rule (Steps 299 & 300, `r3857–r3900`):**
   - Held plans at 4K/8K/16K (`r3857–r3864`) cut state KL to **0.477 / 0.418 / 0.329×**; control without write correction (`r3873–r3874`, 0.976–1.031×) proved **rounding frequency**, not write correction, is the cause.
   - Re-pricing under `fill` (`r3875`, `r3877–r3884`, 32 texts) showed exact-state gradient prices match measured whole-state KL to **0.90–0.97×** at 6/4/3-bit and eliminate the 4-bit/3-bit inversion.
   - Packed 8-slot ring (`r3885`, `r3889`, `r3892`) passed all smokes at 2.8× faster state writes (10.71 vs. 29.66 ms/step) and 1,622,016 + 3,840 B/row. Real gradual queues (`r3893–r3900`, 6/8 done) and counters (`r3890` running, `r3891` done) are finishing now.

#### Three-day arc and root cause of the stall
- **Dec 27–28:** Built `X`, beating published baselines by +11.5 to +16.5 pp at `.50` (mostly reach), tying fixed 5-bit GGA+PW + PM-KVQ at `.60`.
- **Dec 29:** Exposed `right ≈ ended` and the forgetting confound; built the content-graded counters benchmark (`X +11.1 / +7.7 pp`); closed exchange-rate scaling, KV subsets, and KV-base repricing.
- **Dec 30:** Proved gradual lowering beats static end plans in content (+22.5/+56.2 pp), closed 81 alternative orders under `each`, and **found the root cause of the stall**: every-write state rounding (`each`) injected severe iterative scale/rounding error that broke the gradient price's 4-bit/3-bit calibration and dominated late state damage, trapping weeks of score/order search inside a noisy codec regime. `fill` removes that trap—and now opens the real allocation question (joint `(width, K_h)` + re-priced state-vs-KV exchange rate).

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **~16 card-hours idle on `gs14` (11:46–13:44) + ~1.7 Slurm GPU-h on the aborted 9B pivot (`r3841`, `r3843`):**
   - *Why it happened:* (a) Misreading the site rule ("no model copies to `gs14`'s `/SSD`") as forbidding 9B on `gs14` even though 9B weights were already on the host and `/dev/shm` was allowed ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6215)); (b) pivoting to 9B unilaterally at 11:05 despite `p144` (all three models) ranking 9B second.
   - *One change that ends it:* Record host-local model paths and `/SSD` vs. `/dev/shm` rules in `process/site_notes.md` (checked by `gs14*.sh`), and enforce the new multi-model blind decision gate (`log.md` 13:48) before any model pivot or line closure.
2. **Recurrent reference-cut bug in `mk301.py` / `mk300g.py` / `read300g.py` (same root cause as `1230-0945` B1):**
   - *Why it happened:* Despite fixing `slope294.py` at 09:51 and promising `"New specs will leave the reference uncut inside the window"`, `mk301.py` copied the old `['K', 0, 0, 3]` dummy cut at `last` for `R`, `mk300g.py` inherited `R` from `v{b}.json`, and `read300g.py` ignored `R`'s cut time.
   - *One change that ends it:* Move spec-reference generation and clean-window KL summation (`E = min(e, e2, r_cut)`) into one shared helper module imported by all `mk*.py` and `read*.py` scripts, with an assertion that `R` has no cut before `max_e`.
3. **Minor retries (~0.25 GPU-h total):** `r3853–r3856` (teacher `None` widths), `r3876` (`stub` attribute), and `r3888` (`test300.py` double-incremented phase) all came from unit tests not exercising the exact `main()`/teacher path before GPU launch.
4. **GPU utilization ([gpu_use.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/review/1230-1545/gemini/gpu_use.txt)):** 31.0 card-hours seen on `gs14` at 63% mean utilization (2% idle, 25% slow, including 15-min slow spells on `r3879` and `r3882` during `step 300a` pricing); 1.0 card-hour on Slurm at 71% utilization (8% idle).

---

#### Material Uncertainties

- **Step 300 results are landing right now:** `r3890` (counters `.50` FH) and `r3899–r3900` (2 of 8 gradual KL parts) had not finished at the 15:45 cutoff. If `F/X > 0.90` on real gradual queues or `FH - X < +2.0` on counters, `fill`'s held-plan gain did not survive gradual switching and the branch closes.
- **Matched-codec `fill` rivals are unmeasured:** Because `fill` cuts 4-bit state KL 16×, fixed 4-bit/5-bit `GGA+PW + PM-KVQ` under `fill` could narrow `X`'s `.60` counters lead (+7.7 pp) substantially.
- **Equal measured peak is not yet closed under `fill`:** `joint300` still allocates the old queue beside the packed ring ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6285)), so measured peak parity must be verified before any Charter D1 claim.
- **No published content benchmark yet:** Interleaved counters is a single synthetic task on one model; a published long-output content task passing the reference gate is still owed.


## The researcher's choice
{"review": "process/review/1230-1545", "time": "2026-12-30 15:56", "chosen": "own: room first on longer counters (step 304), with fill in it; exact-state replay for F and G; the write period a head as the next candidate", "why": "The review's condition for D1 / D3 (fill gains answers on the counters) was not met: -1.0 and -1.1 points (r3890, r3891), with only +2.6 / +0.4 points of room within reach. Round i13 (three models and I apart) puts room first. D2 taken: common token limit, fresh errors, clean reference window (pairsx.py). D1 / D3's period or slots a head: kept as the next candidate, worth about 170 tokens at half the slots by the reviewer's own estimate; rivals under fill wait for a gain of fill in answers.", "test": "Step 304: nothing lowered - X >= 8 points within reach, then fill - X >= +3.0 with the interval above 0 (720 lines, .50, 100 texts)", "blockers": {"B1": "reader pairsx.py ends every pair at the reference's first cut; step 301 again: still fails; step 300 b is void for F / X for another reason too (reference = the old write rule) and is rerun against an exact state", "B2": "same fix; the whole span is the deciding one"}}
