# Research review 1230-0345 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-30 03:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1230-0345 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" --blocker B1="<how it is resolved>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: Step 288's stop rule cannot answer whether kept rows are a better method: it ends the line on summed KL to the common end and ignores the reach the rows buy
- evidence: mk288.py:4-5 'DEAD ... or anything between: kept rows end here'; log 12-29 11:56 step 257: damage before the wall is worth +1.5/+3.2/-3.2 points, no interval above 0; read285.txt: K reaches 589 tokens further at N4 .50
- fix: Before closing rows, run one answers comparison P vs X at N4 .50 and counters .50 (about 2 GPU-h); let the KL gate choose which row queue runs, not whether one does

## D1 (direction)
- next: Keep X unchanged until its original width menu can no longer admit the next KV block, then shrink state heads by directly priced key-row reductions. Compare correct rescues against X and, if step 288 passes, against its full joint queue at N4 .50.
- why: Every N4 .50 miss in step 257 was a memory stop. The wider menu bought 589 extra tokens in step 285 but its early cuts damaged every replay. Delaying the new action can preserve existing correct answers while directly testing whether extra capacity pays.
- evidence: E-0194 room257.txt X 64.2%, X .80 by the same reach 65.8% and overall 76.2%; r3721–r3728 read285r.txt 589 extra tokens and K/X 1.40; r3729–r3732 read286.txt row damage roughly flat while low-bit damage grows; r3733–r3740 direct prices; r3741–r3748 pending; partner/p137.md and code/state285.py:7 measured packing unresolved.
- test: First regrade saved .70/.80 completions at X's endpoint plus each additional 128-token block and verify physically releasable pages. Then replay the approximately 143 full-memory N4 .50 cases with identical X prefixes, generate the added continuation and count newly correct answers over all 400. Compare P if it passes, then verify at matched measured peak with fixed GGA+PW 4/5/6 plus PM-KVQ and fresh items.; cost: CPU count and page audit first. Approximately 0.5–1.5 GPU-hours for the continuation screen after driver work, up to 92,000 continuation tokens plus about 650,000 prefix tokens if checkpoints are unavailable. Packed implementation and confirmation cost uncertain.
- decide: If the late-only policy recovers at least 12 of 400 answers with preserved prefixes and realizable equal peak, advance it. Prefer P if it adds a meaningful paired advantage at the same peak. If usable reach or correct rescues fall short, end this extension and prioritize the fixed-state forgetting generality test. A failed common-prefix KL test alone closes P's schedule, not the late-only policy.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Test whether X can buy correct answers by shrinking state heads only when it would otherwise stop.** Finish step 288, but make this simpler policy the decisive comparison for its wider menu. The strongest evidence of remaining room is in the last 500–600 tokens of N4 at .50. There is considerably less evidence that improving the allocation earlier will change which answers are right.

Keep X's existing schedule intact until the next KV block cannot fit even after exhausting the original width menu. Then release enough state key rows to admit another block, choosing heads by directly measured damage per released byte. Repeat until the target length or the new memory limit. This changes the representation of a state head, with no choice of token positions. It remains a candidate extension of the user's width menu, subject to their decision before adoption.

The attractive property is that **every answer X already finishes can be preserved** if the packed implementation fits the same peak and reproduces the prefix. The new policy spends accuracy only on continuations that X currently scores as wrong. The full joint queue P running in step 288 must earn the additional risk it takes earlier.

#### What changed in six hours

The review window ends at 03:45 KST on December 30. The latest launch I found was step 288 at 03:42. Its result was still outstanding.

**The previous review's chosen test was useful.** Step 273, r3609–r3613, tested the common exchange rate between state and KV damage and shuffled KV head choices. Keeping KV longer by multiplying its price by four or eight lost 2.9 and 5.0 points on counters, with 1,703 and 3,279 missing late lines against X's 643. The opposite direction lost 1.1 points, with an interval including zero. Shuffling KV heads at .60 cost 2.6 points and increased matched recall errors by 0.51 per hundred. At .50 the late shuffle was neutral, while the earlier 4-to-3-bit interval showed a loss.

This establishes that X's ranking carries useful information and that a common price multiplier is a poor bet. It leaves the comparative value of individual downgrade decisions open. The original proposal to compare opposite orders with the same final widths was implemented through different prices, which also changed intermediate allocations. It consequently gives weaker evidence about persistent damage from the order itself. See `last.md`, `experiments/E-0194/log.md` at 21:55 and 22:23, `grade273.txt`, `grade273b.txt`.

Two follow-ups narrowed that uncertainty.

- Partner p133 found 58 of the 135 excess recall errors while one to seven KV units still exceeded two bits. Step 274, r3616–r3623, found that the best seven selected on four texts failed to transfer. The individual benefits summed to 6.1 times the total damage, and three tokens accounted for 37–92% of each text's recall KL. The evidence supports abandoning that estimator. It cannot establish that every better seven-head set is out of reach.
- Step 275, r3626–r3641, found that repricing KV with an already compressed KV base changed the queue less than splitting the calibration sample did. The largest forecast gain was 1.5%, below the 3% threshold. The state base remained exact. Partner p134's warning about judging a queue with its own prices was applied. See `partner/p133.md`, `partner/p134.md`, `read274A.txt`, `read275.txt`, `cross275.txt`.

**There is now a credible new method to test.** The blind i6 round led to a wider state menu. Removing whole heads failed spectacularly because the normalized head output made a local derivative misleading. Rotating into a compressed basis also proved expensive under actual rounding. Keeping original key coordinates survived. In step 284, r3709–r3716, a single cut at 6.28 MB gave 12.5 millinats per token against X's final widths at 37.7. At 4.90 MB it gave 25.5. These were encouraging measurements on eight texts inside the price sample.

The decisive advance came from discovering why that result failed to transfer.

| Test | Result | Implication |
|---|---|---|
| 285, r3721–r3728 | Gradual K/X summed KL ratios of 1.40, 1.79, 2.05 and 2.34 across N4/N8 and .50/.60, with reference correction | The original score loses throughout the actual schedule. |
| 286, r3729–r3732 | Single-cut ratio 0.31 [0.27, 0.34] on fresh texts. Supposedly cheap row cuts cost 4.5 against 0.02 forecast | The single-cut benefit is real. Multiplying a near-zero width price by an output-error ratio hid expensive row cuts. |
| 287, r3733–r3740 | Direct prices ordered the measured plans. Forecast/measured ratios were .41–.58, including .45 for X's widths | Relative prices may be usable. Absolute calibration missed the frozen tolerance on two cases. |
| 288, r3741–r3748 | Forecast P/X of .68 and .82 at .50, .85 and .95 at .60 | A justified independent test of the repaired queue is underway. These are forecasts. |

Sources are `read284.txt`, `read285r.txt`, `read286.txt`, `code/read287.py`, `code/back287.py`, `code/mk288.py` and `log.md` at 03:24–03:42.

Continuing to step 288 despite step 287's two misses was reasonable given the common scale error and the retrospective prediction of K's failure. It makes the next independent result especially important. The 40 replay texts are outside the original price sample, although their earlier results informed the repair. They are development evidence.

**Measured memory also advanced substantially.** The pooled engine eliminated unused state stores and an exact-state slab. Step 276d brought X from 24.38 GiB in the old engine to 14.62 GiB for 100 slots at N4 .50, preserving its generated tokens. The fixed GGA+PW plus PM-KVQ arms reached 14.54–14.57 GiB. The remaining difference against static GGA+PW is 184 MiB, or 1.84 MiB per slot, approximately three minimum-width KV blocks. This is large relative to the proposed extension. See `code/state276.py:1–14`, r3699–r3701, `partner/p137.md`, `plan.md:2`.

#### Why this is the next problem

The user's latest instructions prioritize a better measured solution at the layer/head level, exclude work on token positions, require the settled caps, and ask for the fixed-state GGA+PW 4/5/6-bit plus PM-KVQ comparisons. Forgetting remains relevant if its benefit generalizes and its costs are measured. These instructions supersede earlier plans to move to token blocks or pursue a contribution for its own sake (`process/goal_sources.md`, December 29, 15:20–23:41, `RESEARCH.md` Queue, `CHARTER.md` §1).

Three days of results point to a particularly tractable opportunity.

- **December 27.** The strongest fixed-state progressive rival already lost mainly through exhausting memory. The N4 P8 result had 82 of 400 texts cut short, with no quality loss accounting for the deficit. The N8 result likewise rested on roughly the last 1,500 tokens. The researcher correctly investigated the exact-window charge at the time (`log.md`, 23:05 and 23:48).
- **December 28.** X reached 64.2%, 58.2% and 65.5% at .50 on N4, N8 and N16. Its advantages over the strongest fixed-state progressive rival were 16.5, 12.8 and 11.5 points. At .60 the corresponding comparisons were much less convincing, including a tie at N4. The choice of state heads mattered enormously, but a substantial fraction of the benefit had already been obtained (`RESEARCH.md`, steps 199 and 214, r3185–r3219, r3273, r3284).
- **December 29.** Step 257 found that every N4 .50 miss was a full-memory termination. X at .80 evaluated at .50's reach improved by only 1.5 points [−4.2, 7.2]. Evaluated to its own limit, it reached 76.2% against 64.2%. At .70, the corresponding numbers were 64.0% at the shorter limit and 73.2% overall. This is the strongest available evidence that extra useful generation could pay (`room257.txt`). Step 258 checked the concern that compression substantially changed length on jointly finished items (`pool258.txt`).

The .70 and .80 trajectories give roughly **9–10 points of additional correct finishes beyond the .50 limit at N4**. They estimate the opportunity, with sampling and trajectory differences. They do not establish what a heavily compressed continuation will recover.

The new evidence makes a simple test possible. Step 285 actually obtained an average 589 extra tokens across all 40 N4 .50 replay texts. Its failure was accumulated damage *before* reaching those tokens. In step 286, the damage of a direct low-bit cut rose from 25.8 to 66.0 millinats per token across four consecutive 512-token windows, while row damage stayed near 12–13. That is a strong reason to compare where the representation change enters the schedule. Neither experiment measured a row cut made only when the original menu runs out.

#### The cheapest decisive comparison

1. **Count recoverable answers before launching anything.** Regrade the saved .70 and .80 N4 outputs at each item's .50 X endpoint plus 128, 256, 384, 512 and 640 tokens. Show the incremental correct finishes separately for maths and puzzles. Step 257 has the endpoints for 199 of 200 items. This costs CPU time and gives a practical estimate of how many released blocks matter. I would set the minimum worthwhile improvement at **three absolute points**, or 12 additional correct answers in 400 item-seed pairs. This is my proposed decision threshold.

2. **Check the actual storage trade before building a large experiment.** From `code/mk179.py:13` and `code/plan285.py:15–17`, a two-bit head occupies 7,488 ledger bytes. At 48 retained rows the proposed page formula charges 3,900 bytes. Across 768 heads the ideal difference is about 2.76 MB, or 4.7 minimum-width KV blocks. This is an estimate from the layout formula. The existing pooled engine uses 1,024-byte side pages and 4,096-byte frames, and the current replay engine stores full heads (`code/state276.py:3–12`, `code/state285.py:7`). Verify how many complete blocks a packed row cut actually releases after metadata, fragmentation and workspace. Charge the measured incremental peak against X, with the same slots and prompt regime. A full-head masking replay is sufficient for the first quality screen.

3. **Generate only the continuations that can change the answer.** Reproduce X's stored prefixes for the N4 .50 full-memory cases, approximately 143 of 400. Verify the tokens and codes up to the intervention. Apply the row reduction only at the first otherwise infeasible block, use step 287's direct prices to choose the least damaging feasible cuts, and follow the ordinary stopping and grading rules. Count correct rescues over all 400, including missing and malformed outputs as failures. With reusable state checkpoints this needs at most about 92,000 new continuation tokens at a 640-token allowance. Without them, budget roughly another 650,000 prefix tokens. The measured X run r3699 processed 686,771 tokens in about 32 minutes. Allow approximately 0.5–1.5 GPU-hours for this development screen after the driver exists, with uncertainty about conversion speed.

4. **Compare the full P queue if it survives step 288.** Keep its frozen common-prefix KL verdict. Evaluate P against both X and the late-only policy on identical natural generations, also reporting accuracy at X's endpoint. If P gains only through extra reach and the simpler policy matches it, use the simpler policy. If P gains materially before the endpoint or produces better continuations at equal peak, pursue the joint queue. Before claiming a result, repeat on fresh items with the requested fixed-state progressive baselines, measured peak, added operations and throughput. Step 276d's X already runs at only 5–6.4 steps/s against about 14 for the fixed arms (`plan.md:2`).

This separates two decisions that the current plan bundles together. An unfavorable result for P closes the repaired **early** allocation rule. It does not establish that the extra capacity is worthless. Conversely, a favorable common-prefix KL result cannot establish that extra output is useful. The latter is the question that matters most for N4 .50.

At .60, where X reaches the target length, the late-only policy should do nothing. That is a useful exact control. It also explains why it cannot by itself settle the broader .60 accuracy problem.

#### Strongest alternative and what would change my choice

The strongest competing direction is the **phase-dependent state policy XR**, which already produced a larger measured accuracy gain than this extension plausibly can. Step 246, r3463–r3466, gave XR 87.5% against X's 58.2% at N8 .50 and 90.0% against 66.5% at .60. Step 245 localized the puzzle harm to writes during answer production. Step 247 showed that merely choosing a fixed three- or four-bit state for those heads did not reproduce the maths gain.

The user's objection remains compelling. A policy that changes how readily the model ends its reasoning can improve these scores even without solving allocation, and can destroy old content. The large XR result deserves a generality test. The strongest unmeasured observation I would buy is the already-owed paired forgetting-on/off comparison with an otherwise fixed eight-bit state on the existing counters task, reporting matched distant recall, missing lines and whole-task correctness. Reuse the plain reference if the law and sampler match. One additional 100-text arm should be of order half a GPU-hour by the step 273 timings. If it improves task completion with no meaningful distant-recall cost, move that mechanism back ahead of further price work and test a second externally specified output task. If it harms recall, keep the policy separate from general allocation. See `RESEARCH.md` Queue, `process/goal_sources.md` December 29 15:10–15:20, `read245.txt`, `read246.txt`, `read247_b60.txt`.

The rotated-rank alternative is technically stronger in some single-cut measurements, including J49x at 16.2 against K49x at 25.5. The real-store failures in steps 280–281 and the extra basis and conversion costs make it a poorer six-hour bet. The contemporary prior searches already identify fixed state projection, per-head row selection and rank/width allocation as relevant competitors (`process/prior/k81`, `k83`–`k85`, summarized in `log.md` at 00:23, 01:11, 01:48 and 02:49). The unresolved decision here is specific to the project's progressive engine and measured output trajectories.

#### What slowed the work

The weakest link is **turning a measured source of lost answers into the objective of the next experiment**. The researchers generated worthwhile ideas and tested them quickly once the new menu was selected. The earlier finding that termination dominates the loss reached the i6 discussion, but the subsequent experimental decision still depended entirely on summed KL over the common prefix. `code/mk288.py:3–5` closes the whole menu even for an intermediate result. This discards the one region in which X earns zero by construction. Put a separate row in `plan.md` for correct rescues after X exhausts memory, with its own minimum gain and measured-byte requirement. The old result from step 257 and the new observation from step 285 together justify that change.

There were two smaller delays with the same cause. From 22:23 until p133's intervention at 23:04, the plan treated a common-rate null as exhausting head-level work and waited on token-position guidance. That was about 41 minutes with eight local cards free, at most 5.5 available GPU-hours. The subsequent seven-unit comparison was a legitimate remaining question. From 02:17 to 02:58 the main dependency was the new driver and smoke tests, with all cards explicitly free at 02:47. The separate fixed-state forgetting control and the saved-output reach calculation were already available as independent work. Record an executable independent test beside each substantial implementation dependency. There is no evidence that all of this capacity could have been converted into useful experiments, or that more Slurm submissions would have accelerated the serial driver repair.

The pooled-engine work and single-cut diagnosis were valuable uses of time. Partner p136's warning about conversion history and p137's reference correction were applied. I found no consequential duplicate GPU study in this window. The remaining uncertainty is whether physically releasing row storage can preserve enough of the estimated reach advantage. That is why I would establish the benefit per additional block before committing to another packed representation.

The current step 288 can answer its stated replay question. I found no evidence invalidating that measurement. Its scope is narrower than the decision the plan assigns to it.

## D2 (direction)
- next: Run answers for the kept-rows queue against X at equal cap (counters .50, MATH N4 .50) whatever step 288's KL ratio is, and ask the user in the same message whether a state form below 2 bit (and its KV-head analogue) may enter the menu
- why: Order is at its ceiling and accuracy follows reach (step 257, i6); rows are the first lever that moves the wall (+589 tokens at N4 .50), but steps 285 and 288 stop on KL before the wall, which step 257 shows is worth at most about 3 points
- evidence: log 12-29 11:56 step 257 (+1.5/+3.2/-3.2); read285.txt (K/X 1.40, +589 tokens); read286.txt (K/W .31 [.27,.34]); mk288.py:4-5; ideas/i6/claude/answer.md (2.0 points/MB at 4K); p130 (2,056 of 3,081 missing lines beyond reach); p137 (1.84 MiB a text)
- test: X on file vs row queue P (or K of step 285) on 100 counter texts at .50 with grade269b.py and on MATH N4 .50; P charged page bytes, X's cap lowered by 1.84 MiB a text; cost: about 2 GPU-h, under 1 h wall
- decide: if P beats X in lines right or accuracy with lower end above 0 then run the owed rivals (PM-KVQ on a fixed state with offline rows) and build the real row store; otherwise close rows on the accuracy number and move to 9B, keeping the KV-head channel floor as the one question for the user

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1230-0345

#### Recommendation

**Judge kept key rows by answers at equal cap, not by summed KL to the common end.** Run the row queue against X on the counters at .50 and on MATH N4 .50, whatever step 288's KL ratio says, unless the texts visibly break. In the same message, ask the user whether a state form below 2 bit may enter the menu.

**Why this is the best next step**

- **The project's own records say order is at its ceiling and reach is the remaining lever.**
  - Step 257 (log 12-29 11:56) found that every order ends at the same token under a cap. It named what is left as "reach below all-2-bit".
  - Steps 273 and 275 found no room in which unit goes down or when (log 22:23, 00:15).
  - All three i6 answers agreed (log 00:20). The Claude answer puts the slope at about 2.0 points per MB at 4K and 0.9 at 8K (`ideas/i6/claude/answer.md`).
- **Kept rows are the first idea in three days that moves that wall.**
  - In one cut on 20 fresh texts, bits plus rows gave .31 [.27, .34] of the KL of X's end widths at equal ledger bytes (step 286, `read286.txt`).
  - In the real gradual queue the row arm reached 589 tokens further at N4 .50 (`read285.txt`).
- **The stop rule measures the quantity the records say hardly moves accuracy.**
  - Step 285 was closed on a KL ratio of 1.40 with "NO answers are run" (log 03:24).
  - Step 288 repeats the rule: "DEAD or between = kept rows end here" (`mk288.py:4-5`).
  - Yet step 257 shows that nearly all of X's damage before the wall is worth +1.5 / +3.2 / −3.2 points, with no interval above 0.
  - My arithmetic: 589 tokens is about 2.7 MB of 2-bit KV, or roughly +5 points at N4 by the i6 slope. A 1.4 times KL before the wall plausibly costs less than that.
  - So even the "dead" queue of step 285 may be a net gain in right answers. Nobody has measured it.
- **The counters are the sharpest place to look.** At .50, 2,056 of X's 3,081 missing right lines lie beyond reach (p130). X holds 6,285 of about 7,031 tokens.

**The test**

- **Arms:** X on file against the row queue P of step 288, or K of step 285 if P is not better in KL.
- **Tasks:** 100 counter texts at .50 graded by `grade269b.py` as frozen, and MATH N4 .50.
- **Charges:** P pays page bytes. X's cap is lowered by the 1.84 MiB a text that p137 found.
- **Cost:** about 0.45 GPU-h per counters arm (r3584) and about 0.6 GPU-h per N4 arm (r3668), so roughly 2 GPU-h in all.

| Outcome | Meaning | Next |
|---|---|---|
| P beats X in lines right or accuracy, lower end above 0 | The floor lever is real | Run the owed rivals (PM-KVQ on a fixed state with rows chosen offline, 2612.12939 or SPARE, per k84 and k85). Then build the real packed row store. |
| P level or worse while reaching further | Row damage past the wall cancels the reach | Close rows with an accuracy number, not a proxy. Move to 9B. |

**Against continuing as is.** The current course lets a KL gate decide. Three days of records (right = ended, step 257, step 243) show fixed-text KL does not carry the verdict in this setting. A third price would be the next purchase on the same proxy.

**Strongest unmeasured alternative: the same idea on the KV side.**
- Dropping key channels or rank per KV head's K or V stays inside the user's unit and involves no token position.
- KV is over 80 % of freed bytes and grows with length. The state's reach bonus is constant: +38 / 16 / 8 % at N4 / N8 / N16 (log 21:56).
- So a KV floor below 2 bit is the only head-level lever that scales to N16, where goal part (b) fails (RESEARCH.md Now).
- I found no test of it as a queue action in the log. Priors k84 and k85 list ThinK and KV-COBRA only as published neighbours.
- Cheapest observation: a no-GPU ledger of tokens gained at N4 / N8 / N16 if the cheapest K heads keep 75 % of channels, then one direct-cut KL as in step 286, about 1 GPU-h.
- It breaks "KV 2, 3, 4 only" and the one-KV-code rule, so it needs the user's word. Ask it together with the rows question.

#### Progress

**Six hours (21:45 to 03:45).** All three directions of the last review were run within 40 minutes, then the work moved to a new lever.

- **Step 273 (r3609 to r3613): no room in the exchange rate.**
  - KV price x 4 and x 8 lost 2.9 and 5.0 points of lines right.
  - x .25 was level.
  - The KV shuffle cost 2.6 points at .60.
- **Step 274 A (r3616 to r3623): no better handful of late KV units carries over to other texts.** K at 3 bit protects more than V, which X already does.
- **Step 275 (r3626 to r3641): prices at a lowered KV base give the same queue.** Spearman .98; held-out gain at most 1.5 %.
- **Step 276 a to d: the measured-peak deliverable is nearly met.**
  - The old engine put X 5 GiB above the rivals at equal ledger.
  - After the pool and repairs: X 14.62 GiB against 14.45 to 14.57 for the rivals (r3699 to r3704).
  - Left: 1.2 to 1.84 MiB a text, and X runs 2.2 times slower (6.4 against 14.1 steps a second).
- **Steps 277 to 287: the state below 2 bit.**
  - Head removal is dead (step 278).
  - Turned coordinates round badly (steps 280, 281).
  - Dropping key rows is alive in one cut (steps 284, 286) but dead in the gradual queue at the ratio price (step 285).
  - Direct prices now reproduce that loss (step 287, `back287.py`).
  - Step 288 was sent at 03:42 and is unread.

**What the last chosen direction established.** Order and exchange at head level are closed on the counters, with frozen rules. Left open: a lowered state base, effects beyond first order, and one own task with one sample a text.

**Three days.**
- 12-27: X was built.
- 12-28: the baseline table; goal (b) fails at N16.
- 12-29: right = ended was exposed, the counters gave a content instrument, and order reached its ceiling.
- 12-30: the lever was renamed from order to floor bytes, and memory became measured.

**Root cause where it stalls now.** The test is uninformative for the goal. The project has learned twice that accuracy follows reach, yet new menu items are still gated on KL before the wall.

#### Lost time, with cause

- **Three prices failed before a measured one-cut check.**
  - Step 277's removal price, step 283's own score and step 285's ratio price each failed; 285 used 8 cards from 02:58 to 03:24.
  - Cause: a first-order or derived price went into a build before it had to reproduce a measured cut.
  - The fix was adopted at 03:32 ("TEST before any queue"). Keep it as a standing rule in `plan.md`.
- **Step 287 failed its own frozen test by the letter and went on.** Er1 came out at .47 and Er2 at .41 against "within a factor 2". The log says so, and `back287.py` supports going on. Step 288 should be read with that in mind.
- **The token stage was put to the user again and refused a second time.** The cards waited from 22:23 to 23:04 for it, and the user answered at 23:41 that it is not to be asked again. Now recorded in the Queue; nothing more is needed.
- **Voids:** r3614, r3615 (spec path) and r3662 to r3666 (triton source lookup) cost minutes only.

#### Uncertainties

- The +5 point figure uses an average slope, not a marginal one. Past X's end the row arm runs at 46.9 m nats a token against 26 before; texts may break there.
- The row arm still stores full heads (`state285.py:7`, per p137). Its bytes are page-ledger bytes, not measured.
- A fixed-state rival with the same rows may capture the whole reach gain. Then the queue adds nothing.
- I did not search the literature. I cite only papers the priors name, and did not open them.
- I ran no code and wrote nothing.

## D3 (direction)
- next: Finish Step 288 (r3741-r3748); if it passes, run a natural-generation accuracy gate of direct-priced bits+kept-rows (P) vs X and a matched-menu simple rival on N4 .50 and counters .50 before building a packed variable-row kernel; if it fails, close kept rows and pivot to X's remaining +1.84 MiB/slot measured-peak gap and Qwen3.5-9B transfer
- why: Steps 273-275 and round i6 closed head-level re-ordering under the fixed {8..2}-bit state x {4..2}-bit KV menu; native kept key rows are the only active head-level lever that both cuts single-cut KL (0.31x X) and breaks the 2-bit state memory wall (+557-640 tokens at .50), so natural-generation accuracy is the cheapest gate before packing and user menu sign-off
- evidence: grade273.txt (exchange x4 -2.9, x8 -5.0; KV shuffle .60 -2.6); log.md 00:15 (step 275 dead, <=1.5% gain); read286.txt (K63x/W 0.31 [0.27, 0.34] on 20 fresh texts); read287.py & back287.py (direct prices fix ordering and retrodict step 285's 1.39 loss); r3699-r3704 & p137.md (X 14.62 GiB, +1.84 MiB/slot over G); goal_sources.md 12-29 17:00 & 23:41
- test: After Step 288's frozen read288.py ref verdict: if PASS, run P vs X (on file) and one matched-menu simple rival (GGA+PW widths + energy-ordered kept rows + PM-KVQ) on N4 .50 (200 items x 2 seeds) and counters .50 (100 items, grade269b.py); if FAIL, run X at cap minus 1.84 MiB/slot on N4 .50 plus Qwen3.5-9B 32-text pricing via price271f.py; cost: ~2.2 GPU-h if Step 288 passes (N4 .50 + counters .50 for P and simple rival, reusing X); ~2.1 GPU-h if Step 288 fails (0.5 GPU-h peak-docked X + 1.6 GPU-h 9B pricing)
- decide: if Step 288 passes and P beats both X and the matched-menu rival (95% CI > 0 on N4 .50 right or counters .50 late recall/right without regressing the other) then present results to the user for menu sign-off and build the packed variable-row state pool; otherwise retire kept key rows, lock X at head level, verify X's peak-matched lead, and run Qwen3.5-9B Q16 transfer (plus optionally screen KV channel pruning as the only length-scaling head-level alternative)

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let Step 288 (`r3741–r3748`) finish, and use its frozen verdict to make an immediate binary branch:**

1. **If Step 288 passes (`GOES ON TO ANSWERS`, `P / X` upper 95% bound `< 1.10` across all four cells in [read288.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read288.py#L14-L31)):** Run a **cheap natural-generation accuracy gate (~2.2 GPU-h)** of arm `P` (one queue over state bits `8..2`, native kept key rows `128..48`, and KV bits `4..2`, charged 256-B page bytes) against `X` on **`N4 .50`** (200 items × 2 seeds, testing reach + reasoning) and **`counters .50`** (100 items, testing content recall + reach), plus one matched-menu simple rival (GGA+PW widths + energy-ordered kept rows + PM-KVQ, per [prior/k85](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5965)) **before** writing any packed variable-row state kernel. Take the resulting numbers to the user to approve widening the state menu beyond `{8..2}` bits and building the packed pool.
2. **If Step 288 fails (`DEAD` or `BETWEEN`, per [mk288.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk288.py#L6)):** Stop head-level state-row pruning immediately (no third price) and pivot the next 6 hours to **closing `X`'s open Charter D1 deliverables**: (a) close the remaining `+1.2–1.84 MiB/slot` measured-peak gap ([p137.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p137.md#L10-L14), `r3699–r3704`) by either removing the remaining overhead or verifying `X`'s `N4 .50` lead with its cap docked by `1.84 MiB/slot` (~0.5 GPU-h), and (b) run **Qwen3.5-9B transfer** (exact gate already passed in `r2087`; `Q16` panel frozen in [plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L1522); 32-text pricing now takes only ~1.6 GPU-h with `price271f.py`).

#### Why this direction now (in the context of the last three days)

Over Dec 27–30, the project systematically exhausted every lever inside the original `(state-head bits × KV-head bits)` decision space:
- **Dec 27–28:** Built `X` (one first-order price per byte, one greedy queue across 768 state heads and 64 KV units), showed greedy is within 1% of exact, and established that `X` beats all published baselines at `.50` across N4/N8/N16 while tying the strongest static-state progressive rival (`GGA+PW 5-bit + PM-KVQ`) at `.60` ([RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md#L27-L34)).
- **Dec 29 (morning–evening):** Closed early 2-bit cuts (confounded by forgetting, Steps 251–254), broke the `right ≈ ended` confound with interleaved counters (Steps 268–269c: `X` `+11.1` / `+7.7 pp` over best rival at `.50` / `.60`, forgetting `-21.2 pp`), and set aside need-weighted pricing (Step 271b: `+0.35 pp` state share).
- **Dec 29 21:55 → Dec 30 00:20:** The user firmly excluded token-position / KV-block work for now ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L449), 23:41), and Steps 273–275 closed the last head-level re-ordering hypotheses: scaling the state/KV exchange rate (`×0.25 / ×4 / ×8`) was level or worse (Step 273), no transferable subset of late KV units beat `X` (Step 274A), and repricing KV at a 3-bit or 2-bit base moved queues by `< 3%` (`0.0–1.5%` gain, Step 275; units add in first order in `cross275.py`).

That leaves a clear diagnosis: **under the current `{8..2}`-bit state and `{4..2}`-bit KV menu, choosing *which* head goes down *when* is at its ceiling** (all three models agreed in round `i6`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5836)). Every head-level order hits the exact same memory wall (`4,563` tokens at `N4 .50`, `6,285` on `counters .50`).

**Joint `(state bits × native kept key rows × KV bits)` is the one active candidate that breaks that wall inside the user's head-level scope.** In a single cut on 20 fresh texts (`r3729–r3732`, [read286.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read286.txt)), `K63x` cut KL to **`0.31 [0.27, 0.34]` of `X`'s end widths** (`12.8` vs `43.2` m-nats/tok) at equal ledger bytes, and the directly priced gradual queue (`step 287–288`) forecasts `P / X = 0.68` at `N4 .50` with `+557–640` extra tokens of reach even after concrete 256-B page overhead. Checking natural generation *before* packing is essential because (i) KL on fixed traces has previously failed to translate to generation gains when reach or format dominates, and (ii) widening the state menu needs user sign-off.

#### Comparison with continuing and with the strongest alternatives

- **Continuing the current course (running Step 288, then moving to `N4 .50` answers if it passes):** Matches our recommendation on the immediate step, with two tightening additions: (1) pair `N4 .50` with **`counters .50`** (~0.43 GPU-h) so content recall and reach are tested together (not just `right ≈ ended` on MATH/ZebraLogic), and (2) include one matched-menu simple rival (`GGA+PW` widths + energy-ordered kept rows + `PM-KVQ`) so any gain is attributed to the joint queue rather than the extra 2.5 MB of menu capacity alone.
- **Alternative 1 (Skip kept-row accuracy and go straight to Charter deliverables — 9B transfer + exact measured peak + fresh held-out items):** Premature while Step 288 is already running. The user's 17:00 directive prioritizes a *better method tested against `X`* ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L446)). Waiting ~20 min for Step 288 (and spending ~2.2 GPU-h on accuracy only if it passes) avoids running 9B twice if `P` supersedes `X`, and cleanly pivots to 9B + peak parity if Step 288 fails.
- **Strongest unmeasured alternative — Joint KV head channel/rank pruning × bit-width (ThinK / KV-COBRA style) inside `X`'s queue:**
  - *Why it matters structurally:* Even if state key-row pruning succeeds, the ledger shows state savings are a **fixed constant independent of sequence length** (`8.85 MB` for 8→2 bits plus ~`2.5 MB` from key rows = ~`+590` tokens, shrinking from `+13%` at `N4` to `+3%` at `N16`; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5793)). Beyond 8K (and on `counters .50`, where 2-bit KV causes `+135` excess late recall errors), **KV is >80% of runtime memory**. Dropping low-energy key/value *channels* per KV head (preserving the user's no-token-position rule) is the only head-level action whose byte savings **scale linearly with length $T$** and could hold important KV channels at 3–4 bits instead of collapsing all 128 channels to 2 bits.
  - *Cheapest observation that could change the choice (~0.4 GPU-h):* A 1-cut KL screen on 8–16 texts (analogous to Step 279/284, using existing `p179h` traces) comparing `KV 3-bit with 80–96 channels kept` (equal bytes to full 2-bit KV) and `KV 2-bit with 96 channels kept` (scaling reach) against `full 2-bit KV`. Worth buying **if** Step 288 fails (or after `P` passes `N4 .50` to address `N16` / `counters .50`), noting it would also require user approval to widen the KV menu.

---

#### Progress

#### Last six hours (21:45 Dec 29 → 03:45 Dec 30; 18.92 GPU-h finished + Step 288 running)

| Step / Runs | What changed toward the goal | Status / Open |
|---|---|---|
| **Step 273** (`r3609–r3613`, 2.10 GPU-h; [grade273.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/grade273.txt)) | **Executed last review's chosen direction (`D1 D2 D3`).** Closed head-level state/KV exchange scaling on `counters .50`: `×0.25 / ×4 / ×8` scored `62.2 / 60.4 / 58.3%` vs `X` `63.3%` (`×4`: `-2.9 [-4.6, -1.2]`, `×8`: `-5.0 [-6.8, -3.1]`). Shuffling KV units hurt at `.60` (`68.0%` vs `70.6%`, `-2.6 [-4.2, -1.1]`, new recall errors `+0.51 [0.04, 0.96]`). | Left open: one synthetic task; single common multiplier for 4→3 and 3→2. Never tested: `D1`'s forced-prefix replay (unneeded once natural arms showed monotonic loss for `×4/×8`). |
| **Steps 274A & 275** (`r3616–r3641`, 3.12 GPU-h; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5806-L5835)) | Closed late KV-subset selection (held-out `-0.94` vs `X`'s 7) and lowered-base KV repricing (`Spearman .988/.979`, `0.0–1.5%` gain vs `3%` gate: **DEAD**). Confirmed first-order additivity (`cross275.py`). | Lowered *state* base for KV prices untested (low ceiling per `i6`). |
| **Steps 276a–276d** (`r3658–r3673`, `r3693–r3704`, 3.11 GPU-h; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5837-L5944)) | **Major Charter D1 repair:** Replaced 5 separate state stores + unused FP32 slab with one paged state+KV pool. Cut 100-text `N4 .50` peak from `24.38` to **`14.62 GiB`** vs `N 14.50`, `A/H/I 14.57/14.54/14.54`, `G 14.45 GiB`, bit-identical tokens (`686,771`). | Still `+1.2 MiB/slot` above `N`, `+1.84 MiB/slot` above `G` (~3 two-bit KV blocks, [p137.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p137.md#L10-L14)); `X` is `2.2×` slower (`6.4` vs `14.1` steps/s). |
| **Steps 277–284** (`r3642–r3657`, `r3662–r3692`, `r3705–r3716`, 6.57 GPU-h; [read284.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read284.txt)) | Killed state-head removal (`5,105` vs `37.8` m-nats/tok; RMSNorm blinds first-order price) and rotated-rank quantization (`9.8×` / `17.9× W`; native key coordinates are anti-aligned with queries). Found **native key-row pruning + bits**: `K63x` = **`0.33 [0.25, 0.43]`** of `X`'s end-width KL at equal ledger bytes. | One direct cut on 8 calibration texts, ledger bytes. |
| **Steps 285–288** (`r3717–r3748`, 4.02 GPU-h finished + running; [read285r.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read285r.txt), [read286.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read286.txt)) | Built masked-row engine (`*285*`, 256-B page accounting). Step 285 gradual replay **DEAD** (`1.40–2.34× X`). Step 286–287 found the cause (ratio price underpriced cheap-head row drops `0.02` vs `4.5`), confirmed one-cut win on 20 fresh texts (`0.31 [0.27, 0.34]`), and measured direct first-order row prices that retrodicted Step 285 (`back287.py`). **Step 288 running** with direct prices. | Step 288 verdict pending; `state285.py` masks rather than packs rows; natural-generation accuracy & user menu sign-off pending. |

#### Root cause of where the chain is weakest

The research chain broke out of its 3-hour stall and ran at high velocity this window, closing head-level re-ordering cleanly and discovering a genuine new compression axis (native key-row pruning). The weakest link now is **the gap between fixed-text teacher-forced KL and real fixed-memory deployment**:
1. **Menu-to-accuracy gap:** Every step from 277 to 288 has been evaluated on teacher-forced KL; `P` has not yet shown a single natural-generation accuracy or recall gain over `X`.
2. **Ledger-to-measured-peak gap:** Even for `X` itself, `+1.84 MiB/slot` over `G` remains open (`p137.md`), and `state285.py` does not physically release pages for dropped rows yet.

---

#### GPU Time Lost, Work Bought Twice, and One Fix

1. **~3.4 GPU-h spent on Step 285's dead gradual replay (`r3721–r3728`, 3.02 GPU-h) and its diagnosis (`r3729–r3732`, 0.40 GPU-h):**
   - *Why it could happen:* Step 284 evaluated only full combined plans (`K63x/K49x/K42x`) with a heuristic ratio price (`X_width_price × output_error_ratio`) without testing whether that price predicted the KL of dropped rows alone. That miscalibration (`0.02` forecast vs `4.5` measured) wasn't caught until after building and running the 8-part, 40-text gradual replay.
   - *One change that ends it:* Require a **1-part direct-price calibration check** (forecast vs measured single-cut KL for the new action axis alone, within a common scale factor, as in Step 287) before launching any multi-GPU gradual queue replay.
2. **1.21 GPU-h bought twice on measured-peak profiling (`r3668–r3673` Step 276b, 1.11 GPU-h + `r3693–r3694` Step 276c failed smokes, 0.10 GPU-h, re-run as Step 276d `r3699–r3704`, 1.25 GPU-h):**
   - *Why it could happen:* All 6 full 100-text arms were launched in `276b` before checking peak-memory parity on the 1-slot smoke, and `276c` patched an unused class.
   - *One change that ends it:* Assert process-peak parity (within a stated MiB/slot tolerance) on the smoke pair (`X` vs `N`) before fanning out all 6 full-scale peak runs.
3. **0.32 GPU-h across 12 failed/void runs (`r3614–r3615`, `r3662–r3666`, `r3693–r3694`, `r3717–r3719`) and one spec-overwrite slip (`02:20`, restored cleanly):**
   - *Why it could happen:* Step 278 (`r3662–r3665`) launched 4 parts simultaneously without a 1-part smoke (hitting a Triton `exec` source-path crash). The spec-overwrite protection added at `02:20` (`'x'` mode in `mk288.py`) already fixed the overwrite cause; enforcing the existing 1-part smoke rule on all new probe scripts (`kl*.py`) covers the rest.
4. **Carryover defect in `mk288.py:37` (minor, non-blocking):** `mk288.py` still inserts a dummy `['K', 0, 0, 3]` cut on reference row `R` ([mk288.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk288.py#L37)). `read288.py ref` cleanly protects the frozen common-window `P / X` ratio by truncating at `R`'s cut, so this is not a blocker, but it still truncates `N8 .50` extra-reach tokens (`p137.md`). Allowing empty-event reference rows in `joint164.py` ends it permanently.

---

#### Material Uncertainties

- **Step 288 (`r3741–r3748`) is still running:** Its direct row prices (`price287.py`) were measured without quantization rounding and combined additively with X's width prices (`mk288.py:10`); if row-drop × low-bit interaction is super-additive in gradual transitions, `P` could still fail.
- **User menu boundary:** Adopting kept key rows (`r < 128`) widens the state menu beyond `{8, 6, 4, 3, 2}` bits and requires user approval (`log.md 00:20`).
- **Packing overhead & speed:** `state285.py` masks dropped rows rather than packing them, and `X` is already `2.2×` slower than `N` due to per-cut full-layer decode/encode (`log.md 01:30`); variable-row packing could add kernel overhead or erode the `256-B` page-modelled reach.
- **Single model & unverified peak equality:** All results remain on Qwen3.5-4B, and `X`'s `+1.84 MiB/slot` peak gap over `G` (`r3699` vs `r3701`) is not yet closed.


## The researcher's choice
{"review": "process/review/1230-0345", "time": "2026-12-30 03:48", "chosen": "D1 D2", "why": "The reviewers are right that my stop rule for step 288 stops kept rows on the KL before X's end and ignores the one place where X scores 0: texts it must end for full memory (every N4 .50 miss, step 257). D1's late-only policy keeps every answer X finishes and spends damage only on texts X gets wrong. D2 adds that answers, not KL, decide. D3's 9B and peak gap come after this answer, or at once if rows fail.", "test": "First on the CPU: right answers of the saved .70 and .80 runs inside +128 to +640 tokens beyond X's .50 end, and the reach the late-only policy buys at page bytes. Worth it from 12 of 400. Then answers at N4 .50 of the late-only policy L (X unchanged until nothing in its menu admits the next block, then key rows by the direct price), and of P if it passes step 288, against X on the same 400 rows; counters .50 beside. L must win at least 12 answers with X's finished answers kept; else kept rows end.", "blockers": {"B1": "Step 288 keeps running: its KL reading only decides whether the early queue P is a candidate. It no longer closes kept rows; the answers of the late-only policy do. Log and plan corrected before its output was read."}}
