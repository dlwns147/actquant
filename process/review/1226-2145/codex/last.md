# Research review 1226-1545 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-26 15:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).
Track kv is worked on by a session of its own beside the lead's: KV cache precision under fixed memory as the output grows; E-0572 / E-0573 of qtopics continue here (E-0195, E-0196)

Choose on the wake that shows it: `python3 scripts/lab.py choose 1226-1545 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Move the benchmark below the present floor: on the 410 hard items at about 48 and 42 MB (AL at 60.2 MB as reference), run oldest-block eviction (BreadthKV at 2 bit, the owed rival), oldest blocks to 1 bit in the signed code, a 64-token exact window at about 54 MB, and the cheapest KV lever crossed with state HX1017 vs G8. Ask the user to lift the 2-bit KV floor for our own method. Let step 122 finish; hold step 121.
- why: At 60.2 MB / 8K the unlimited reference equals an in-cap arm, and at 185 MB / 32K static strong 2-bit is within about 1 point of 4 bit and of late lowering under the enforced end. The cap is the floor and the floor is near-lossless, so no allocator can win there; steps 116-122 explain a plan already dropped, with at most 2-3.6 points to gain.
- evidence: E-0194 step113_hard.txt lines 3-5 (EE - P8 0.0 [-3.3, 3.3]; EE - PB +3.6 [0.0, 7.1]; natural EE - PB -6.2); r1302 (+2.0 [-0.5, 4.5]); r1312 (state -0.4 [-2.9, 2.2], timing +5.7 [3.0, 8.3], interaction +2.7 [-2.2, 7.6]); r1299 (+0.5 [-1.0, 2.5]); r1281 (KI - KC -7.3); r1316 (55 heads); E-0196 r4 (D - S +0.4 [-3.1, 4.1]); RESEARCH.md:159 (no eviction, KV floor 2 bit); knowledge/literature/2610.05685.md lines 14-18 (BreadthKV not run, differs only at a tighter cap)
- test: First arm: AL at 48 MB with oldest non-prompt blocks evicted when full, against AL at 60.2 MB, enforced and natural, paired; then 1 bit, the short window, and the 2x2 with state bytes at the tight cell.; cost: About 1.5 GPU-h for the first arm, 8-10 GPU-h for all six, if 1 bit and eviction are small changes to joint115.py (not checked).
- decide: If every lever loses about 10 points or more at -20 %, the binding problem is just below the floor: build our allocator there against BreadthKV and the best static plan, and resume the finite-error score work on that target. Otherwise, if a lever loses under 3 points, the floor moves: adopt it as the new static baseline and step the cap down until it binds. If state x KV interaction is 3 points or more with its interval off 0, base the joint derivation on the state covering degraded KV.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1226-1545

#### Recommendation

**Stop testing at caps where nothing is lost, and measure what a megabyte costs below the present floor.** This is a change of operating point, not another score or schedule.

The reason is one line in `experiments/E-0194/step113_hard.txt` (line 5): on the 422 fresh hard items, the exact state with 3-bit KV throughout minus P8 at the 60.2 MB cap is **0.0 [-3.3, 3.3]** enforced. A reference with no memory limit does no better than an arm inside the cap. The cap does not bind, so no allocator can win there.

The cap does not bind because of how it is built. The scope line (`RESEARCH.md:159`) sets "no eviction, KV floor 2 bit", and the state falls off a cliff below 7 MB. The cap is therefore the floor configuration at the last token, and today's results show that floor is nearly lossless under the enforced end:

| Point | Floor arm vs reference (enforced) | Source |
|---|---|---|
| 60 MB, 8K, hard 422 | exact − PB +3.6 [0.0, 7.1]; P8 − PB over two seeds +2.0 [-0.5, 4.5] | r1252, r1302 |
| 60 MB, 8K, 410, strong code | more state bytes −0.4 [-2.9, 2.2] | r1312 |
| 185 MB, 32K, 128 maths x 2 | static signed 2-bit − 4 bit: −1.2 [-6.2, 3.5] | E-0194 log 10:53 (track kv) |
| 185 MB, 32K, 512 new maths | lowering late − static: +0.4 [-3.1, 4.1] | E-0196 r4 |

The only free resource is the spare bytes early in the text, and lowering KV when full (PM-KVQ's idea) already spends them.

#### The test

Run on the 410 hard items, with HX1017, the signed code, lowering by age, and both endpoints. Keep AL at 60.2 MB (71.0) as the reference, and add caps at about −20 % (48 MB) and −30 % (42 MB).

1. **Evict the oldest non-prompt blocks when full.** This is BreadthKV at 2 bit, the user's second named baseline. Its own note says it becomes a different rival only at a tighter cap (`knowledge/literature/2610.05685.md` lines 14-15), and it has not been run since 12-24.
2. **Take the oldest blocks to 1 bit when full**, as a sign in the signed basis with a group scale. This needs one more level in `joint115.py`.
3. **Shrink the exact window from 256 to 64 tokens** at about 54 MB. The window reserves 8.4 MB, more than the whole state; the last review raised it and it was never tested.
4. **At one tight cell, cross the cheapest KV lever with the state (HX1017 vs G8).**

Arm 4 carries the one joint hypothesis I think is worth having. In a hybrid, the recurrent state already holds a lossy summary of the tokens whose KV is degraded or dropped, so state precision should be worth more once KV goes below the floor. That predicts a positive interaction. Step 115's interaction of +2.7 [-2.2, 7.6] (r1312) is unresolved at a cap where KV is still whole.

Cost is about 6 arms at roughly 1.5 GPU-h each, near the 9 GPU-h frozen for step 121.

#### What each outcome changes

- **Every lever loses about 10 points or more at −20 %.** The floor is a real cliff and the user's problem exists just below it. Which blocks, layers or heads go under first is then a decision with large stakes, BreadthKV is a live rival, and the finite-error score work finally has plans that differ by many points.
- **One lever is nearly free.** The floor moves and the "best static plan" changes with it. Step down again until something binds. "This hybrid tolerates 1-bit or evicted old KV" is a result in itself.
- **The state × KV interaction is 3 points or more with its interval off 0.** This is the first joint effect on file, and the derivation should be built on it.

This needs the user's word. Arms 1 and 3 are allowed today as rival and benchmark runs. A method of ours below 2 bit needs the KV floor lifted; eviction stays excluded for our own method (`process/goal_sources.md:174`). I would ask now and run arms 1 and 3 meanwhile.

#### Against continuing

Steps 116 to 122 are careful and fast, and step 117 is a clean causal result. But they explain why I7 fails, and I7 is a plan already dropped. HX1017 keeps the 55 heads, and so does the older published-form plan DB7 (50 of 55, log 14:22). A perfect 7 MB score can gain at most the room, which is 2.0 to 3.6 points on hard items.

This is the same pattern as step 111 six hours ago. Let step 122 finish, since it is running and cheap. Hold step 121 until there is a point where plans differ in right answers.

#### Strongest unmeasured alternative

The hybrid-state claim above is the alternative nobody has measured. The cheapest observation is one arm: AL at 48 MB with oldest-block eviction, about 1.5 GPU-h, needing a mask and the ledger. If it loses under 3 points, the present floor is not a floor and everything else changes.

Outside work is close but has not done this:
- [DeltaS](https://arxiv.org/abs/2609.27470) uses the change in the Gated DeltaNet state to choose KV evictions on Qwen3.5-9B. It covers streaming video only, with no quantization and no reasoning generation.
- [Argus](https://arxiv.org/abs/2611.10511) reports 1.25 index bits per channel within 0.9 to 2.0 points of FP16 on its benchmarks. Its abstract shows no long reasoning tests.

So the 2-bit floor is a choice, not a law.

#### Progress

#### Six hours (09:45 to 15:45)

About 100 runs, steps 112 to 122, plus E-0196 opened by track kv. Both directions of the last review were taken and answered.

- **Exchange split (D1).** K8 − E7 was +11.1 [5.6, 17.2], but that compares G8 with the bad plan I7. On the good plan in identical batches, narrowing KV 1.54 MB earlier costs +0.5 [-1.0, 2.5] (r1299, NIL). A state stage is dropped for the fourth time.
- **Hard panel (D2).** Room +3.6 [0.0, 7.1]. P8 − PB was +3.6 on one seed and +2.0 [-0.5, 4.5] on two (r1252, r1302). With the strong code, more state bytes gave −0.4 (r1312). "More bytes for the state" is closed at 60 MB.
- **KV timing.** Lowering when full beat all-2-bit from the start by +5.7 [3.0, 8.3] enforced with one strong code on both sides (r1312). That static arm leaves bytes unused; arm AP, which spends them, was still grading at 15:45 (r1332). At 185 MB and 32K the same contrast against a static plan that spends its bytes is +0.4 enforced and +3.7 natural (E-0196 r3, r4).
- **Least-KL plan fails.** I7 has 0.40 of HX1017's KL and loses 7.3 points enforced at equal bytes and constants (r1281). The researcher found and settled their own constants confound within an hour (10:46 to 11:52).
- **Cause located.** The loss is slips at sure answer tokens, carried by 55 heads in both directions (r1265, r1316). First-order prices do not see them (r1304), and neither do the labels (r1331). A post hoc split shows a price on the open-loop coding error does see them, while a price on the deployed writes does not.
- **Noise finding.** Which text breaks depends on batch size; the rate depends on the plan (r1328). This affects every paired comparison across batches.

#### Three days

- 12-23 and 12-24 explained HX1017 (weak writes, repeated-rounding gain, stopping).
- 12-25 gave the mean law and retention.
- 12-26 produced the first real dynamic benchmark. A fixed compensated 7 MB state with KV lowered when full matches the unlimited reference at 8K. No state schedule, state size or score of ours adds to it.

#### What the last direction established and left open

- **Established:** no exchange between state and KV is worth having at 60 MB; KL does not choose the state plan; the room on fresh hard items is about 2 to 3.6 points.
- **Left open:** dynamic against a static plan that spends its bytes (AP); measured packed peak, since every byte figure is still by ledger.
- **Never acted on:** both last reviews said to change the regime if the room came in small. It did, and the work went to mechanism on I7 instead.

#### Root cause

The problem as scoped is too small at the points tested. The cap is defined as the floor, the floor is near-lossless, and the state is 7 of 60 MB with a cliff under it. Ideas and throughput are not the limit: the researcher built and killed a score, five arms and six diagnostics in six hours. Each test was sound and none could move the goal.

#### Uncertainties

- **Endpoint.** Under natural delivery the signs reverse: exact state − PB is −6.2 [-9.7, -2.6] and G8 − HX1017 is −4.4 [-7.0, -1.8] (`step113_hard.txt` line 3, r1302). More precision ends later. The forced answer is worth 23 to 30 points in every arm, more than any allocation effect. The user still has to choose which endpoint defines the goal.
- **Non-binding cap.** "Does not bind" rests on one seed for the exact arm, enforced end only, with a half-width of 3.3.
- **AP not read.** If AL − AP is 3 points or more, dynamic KV beats static at this cap. That is still PM-KVQ's gain, not ours.
- **Cost estimates.** I did not check how much code 1-bit or eviction needs in `joint115.py`; my cost assumes a small change.
- **What I read.** E-0194 `log.md` from 09:42 and `plan.md` steps 115 to 122, `step113_hard.txt`, all of E-0196's log, the charter goal, `gap.md`, and the BreadthKV note. I opened only the abstract pages of the two papers. I opened no raw generation files and ran nothing.

## D2 (direction)
- next: Test a late transition from HX1017 at 7 MB to G59 at 6 MB where progressive KV has reached its minimum width and the wider state cannot finish under the fixed cap.
- why: The existing 60.2 MB exchange buys little, while persistent 6 MB compression causes a large loss and early precision has measurable carryover. A short terminal transition tests whether dynamic allocation can avoid that loss and establishes a concrete prediction for a remaining-write cost model.
- evidence: E-0194 log.md r1165 32.5 vs 91.8 enforced at 6 vs 7 MB, r1159 damage share .67 after 1024-2048 tokens, r1299 +0.5 [-1.0,2.5] enforced for the current KV exchange, r1302 +2.0 [-0.5,4.5] for wider state, r1312 timing +5.7 [3.0,8.3] and state -0.4 [-2.9,2.2], r1316 55-head transplant restores slip 39.4 to 7.0, r1331 conversion and deployed-write prices disagree. E-0196 r4 progressive advantage +0.4 and +1.2 enforced at 32K.
- test: Use existing lengths and the byte ledger to locate a fixed-cap prompt band with roughly one or two KV blocks at stake. Replay actual 7-to-6 MB conversion versus G59 throughout on matched histories and two draws. If answers survive, compare generated accuracy with fixed G59 plus progressive KV, HX1017 with the earlier feasible answer deadline, and the strongest static plan. Screen the named eviction rival separately. Report natural and enforced outcomes and verify packed peak before a method claim.; cost: Length and ledger screen requires no GPU. Estimated 1-3 GPU-hours for the conversion screen and 4-7 GPU-hours for an approximately 200-item three-arm generation pilot, plus implementation and subsequent packed-memory verification.
- decide: If the interval matters and late conversion beats the fixed-state alternatives by a useful paired margin, replicate on fresh items and derive the horizon-dependent joint score. If earlier completion or a simple KV rival removes the gain, adopt that rival and test the independently calibrated equal-byte repair of I7 against HX1017. If intervals remain wide, keep the result open.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Move the joint experiment to a memory budget where the state must actually shrink to finish generation.** Test whether a good 7 MB state can survive a late transition to 6 MB well enough to beat both a permanently compressed state and a fixed 7 MB state that finishes its answer earlier.

This is the most promising unanswered question in the project. It combines two unusually strong findings from this morning.

- At 6 MB, the better of the two tested state plans achieved only 32.5% enforced accuracy, against 91.8% for the compensated 7 MB reference at its own budget (E-0194 r1165, 05:40).
- Starting with higher precision protected the state even after narrowing. Damage was still only 67% of the always-narrow damage 1,024–2,048 tokens later (r1159, 04:08).

The first result establishes a large cost. The second supplies a plausible way around it. Neither establishes that the protection survives the much harsher transition to 6 MB. That is the experiment to buy.

The user's target is a theory-grounded dynamic allocator that improves long-generation accuracy over the best static allocation and progressive KV with fixed state, at equal measured peak memory (`CHARTER.md` §1.1). Today's work establishes a credible benefit from progressive KV and a striking failure of state scoring. It still lacks a demonstrated decision where changing the state during generation improves the result.

#### The cheapest decisive test

Start with the existing hard-puzzle development histories. Use the signed 2-bit KV code and oldest-block-first narrowing from step 115.

1. **Find the budget before running generation.** Using the ledger, choose one fixed cap and a predetermined prompt-length band where a 7 MB state plus minimum-width KV runs out of space shortly before 8,192 output tokens, while the 6 MB plan fits. Report how many items actually enter this interval. At 598,016 bytes per 128-token block, the extra megabyte buys only about 214 tokens on average, subject to block rounding (`code/mk115.py`). This is a narrow opportunity.
2. **Test the actual state conversion on whole histories.** Compare G59 from the start with HX1017 converted directly from its stored representation to G59 at the last feasible block. Include an unchanged HX1017 continuation as a diagnostic upper reference, charging it as over budget where necessary. Measure answer correctness and the probability lost on confident answer tokens. Keep batch size, hardware, histories and rounding seeds matched. Include a second draw because step 119 found that the failing texts change with numerical conditions.
3. **If late conversion preserves answers, run the generation contest.** Compare the dynamic transition against progressive KV with G59 throughout, and against HX1017 with the answer deadline moved forward just enough to fit. Give every arm an equivalent opportunity to finish. Include the strongest available static allocation and report natural as well as enforced correctness.

The earlier deadline is essential. If surrendering roughly 200 reasoning tokens costs less than shrinking the state, the proposed exchange has little practical value. Check this first using the distribution of answer completion and forced-answer lengths already on disk. If almost nobody needs the extra capacity, stop before developing the controller.

The first test should cost approximately 1–3 GPU-hours by comparison with steps 114 and 117. A three-arm generation screen on about 200 items should cost roughly 4–7 GPU-hours, excluding driver development. These are estimates. Packed peak verification and a faithful published-baseline contest remain separate requirements.

**The theoretical opportunity** is to predict the cost of *remaining writes after conversion*, conditional on the state already accumulated and the answer horizon. The project has repeatedly priced damage from operating at a width throughout generation. A successful late transition would establish a reason to derive a different objective. It would also give the project's own score a concrete prediction to make before another benchmark run.

#### What changed in the last six hours

#### The last review's two directions were both tested

The 09:49 decision in `last.md` accepted the proposed decomposition of the state/KV exchange and the harder evaluation panel. Both paid off.

| E-0194 comparison | Result in percentage points | What it establishes |
|---|---:|---|
| K8 − I7-early, 198 long puzzles, r1251 | +11.1 [5.6, 17.2] enforced | G8 beats a particularly poor 7 MB allocation at identical KV timing |
| KI − I7-early, r1251 | 0.0 [−7.1, 7.1] | Too imprecise to establish the cost of earlier KV narrowing |
| H7 − H8, matched HX1017 batches, r1299 | +0.5 [−1.0, 2.5] enforced | The 1.54 MB exchange has little demonstrated enforced benefit at this cap |
| G8 − HX1017, 422 hard items, two seeds, r1302 | +2.0 [−0.5, 4.5] enforced, −4.4 [−7.0, −1.8] natural | Extra state memory has no established net advantage |
| G8 − HX1017, signed KV factorial, r1312 | −0.4 [−2.9, 2.2] enforced | The conclusion survives a stronger KV code, averaged over timing |

The matched H7/H8 control was especially valuable. The original E7 and KI batches diverged before the first KV difference. The replacement experiment fixed that problem and materially narrowed the uncertainty. Its natural result remains open at +4.0 [−0.5, 8.6] (`experiments/E-0194/log.md`, 11:11 and 12:34).

The hard panel also corrected the earlier estimate of available improvement. Exact state with 3-bit KV exceeded PB by only 3.6 [0.0, 7.1] points on the second pool, and matched P8 exactly in the first seed (r1252). That reference changes both memory components and exceeds the working budget. It provides a rough indication of room, with limited evidence for attainable joint gains.

**The decision to drop the proposed G8-to-I7 switch is sound.** The new evidence supports changing the operating regime. It does not establish that all dynamic state allocation is futile.

#### Progressive KV survived the stronger-code challenge at 8K

Step 115 is the best direct progress toward the benchmark goal.

| 410 hard items, 60.2 MB ledger, one seed | Static signed 2-bit KV | Progressive signed KV |
|---|---:|---:|
| HX1017, 7 MB | 66.6 | 71.0 |
| G8, 8.54 MB | 64.9 | 72.0 |

The average timing advantage was **+5.7 [3.0, 8.3] enforced and +11.8 [9.0, 14.6] natural** (E-0194 r1312, 13:41). This answers the previous review's concern that the entire dynamic benefit might come from a weak 2-bit implementation.

There are still two important qualifications. The static arms left enough capacity for a median of one additional 3-bit layer. AP, which spends that capacity, was launched in r1323–r1326 at 14:19 and had no graded result in the record I read. Also, `plan.md` step 115 describes a second fake-quantized arena. The comparison establishes an algorithmic effect under the byte ledger. The measured-peak acceptance test remains outstanding.

The method behind the positive effect is already represented by [PM-KVQ](https://arxiv.org/abs/2505.18610), which introduces progressive lowering and mixed precision across blocks. The project's new contribution must explain and improve an allocation decision left unresolved by that baseline.

#### The KV track found a different result at 32K

The previous review's requested enforced-end experiment was completed, then replicated on a much larger fresh panel.

- E-0195 r71, 10:53, 128 maths problems with two draws. Strong static signed 2-bit KV reached 74.6% enforced against 75.8% for 4-bit. Ordinary KVarN reached 68.0%.
- E-0195 r86, 12:22. Progressive lowering with three layers protected exceeded strong static by 4.5 [0.2, 9.2] naturally and 2.7 [−1.4, 7.4] enforced.
- E-0196 r3, 14:29, 512 new maths problems. Progressive D achieved 44.1% naturally against 40.4% for both static rivals, including one with the identical final block widths.
- E-0196 r4, 15:41. Enforcing an answer raised those results to 67.4%, 67.0% and 66.2%. D's leads became +0.4 [−3.1, 4.1] and +1.2 [−2.1, 4.7].

The last result arrived just before this review. It makes 32K maths a weaker immediate destination for the lead's joint experiment. The change in the lead itself remains statistically unresolved, and the second seed was still running. The KV track should finish it as planned.

There is a useful common finding across the tracks. The intervention that guarantees an answer is worth 23–27 points at 32K in this sample. Any allocation objective that fails to model or control delivery risks explaining a small fraction of the actual accuracy difference.

#### What the state investigation learned

The strongest scientific finding this afternoon is that **a plan can improve average next-token fidelity substantially while damaging the tokens that determine the benchmark answer.**

At equal state bytes, KV schedule and type of compensation constants, KI lost 7.3 [5.0, 9.5] enforced points to KC despite having about 40% of HX1017's fixed-text KL (E-0194 r1281, 11:52). This resolves the compensation confound identified at 10:46.

The subsequent experiments formed a productive causal chain.

- **Locate the loss.** On 128 forced correct histories, I7 saved 31 nats of thinking loss but lost 0.66 nats at closing and 0.73 inside puzzle solutions. Probability lost on confident answer tokens was 39.4 versus 7.8 hundredths per text (r1265). Some apparent reasoning errors were corrupted field names and labels (12:20 recount).
- **Intervene on the heads.** Giving 55 heads in I7 their HX1017 widths reduced the confident-token loss from 39.4 to 7.0. Reversing the transplant raised HX1017's loss to 46.9. The 57-head control did little in either direction (r1316, 13:58). This is much stronger evidence than another correlation between a score and seven known plans.
- **Test the proposed explanation.** The first-order log-odds model reached Spearman .71 and failed to identify both broken plans (r1304). Changing the labels used by the gradient cost also failed. With own labels, the 55 heads were valued at .83 or .99 times the controls per byte, depending on the price, and the resulting plans kept at most three of them (r1331, 15:43).
- **Identify a more promising distinction.** The post hoc split of step 120 found that pricing a single open-loop conversion kept 30–31 of the 55 heads, whereas pricing deployed writes kept 0–3. The latter contributed 93–96% of the total. The split is partly selected by construction, as `plan.md` step 122 acknowledges. It deserves a prospective test on new plans.

Another important correction came at 14:22. G7, I7 and G8 used model-drawn labels. Earlier descriptions of them as the published GGA cost were inaccurate. DB7 used the own-label form and protects 50 of the 55 heads. Step 120 now shows that the label choice alone cannot account for the contrast on the matched texts.

This is good cause-finding. Its remaining weakness is that no result yet shows a *beneficial allocation over the strong incumbent*. I55 costs 7.27 MB and repairs an inferior plan. Its confident-token loss merely returns to the HX1017 level. That limits what the investigation can establish about the user's target.

#### Why progress has felt slow over three days

The project has accumulated enough evidence to distinguish two recurring losses.

**December 23–24.** Work on compensation, retention and the original HX1017 advantage exposed the importance of persistent state errors (E-0192 r2–r3, December 23, 23:55). By December 24, the apparent +13.1-point maths advantage of switching over static A2 had fallen to +1.7 under a common forced stop. Thirty-four of 38 previously endless A2 texts contained the answer (E-0194 r800, r813).

**December 25.** The independent 746-item panel found that enforcing an answer removed 73% of the natural HX1017 advantage over DB7, leaving a real +5.9-point difference (r1062). The exact-reader intervention retained 18 additional correct items among 163 unfinished pairs (r1059). The mean-law and old-content interventions then reproduced much of the original difference (r1079, r1105, r1095). The project obtained evidence for both delivery and retained reasoning.

**December 26.** The old-content score won by 5.5 enforced points against its gradient rival at 7 MB on 746 items, while remaining 1.6 below the hand-designed incumbent (`RESEARCH.md`, step 99). It lost by 14.5 at 6 MB (r1165). Early precision persisted in replay (r1159), yet changing the release order and adding wider state at the comfortable cap produced no established benchmark gain over progressive KV (r1175, r1192, r1195, r1218, r1302, r1312).

The bottleneck has shifted. Three days ago, explaining the incumbent's advantage was a reasonable prerequisite. Today, the weakest link is **choosing an allocation problem with enough recoverable loss for a new method to matter**.

At the current budget, little depends on surrendering 1.54 MB of state. At 6 MB, a great deal depends on state precision when applied throughout the text. The project treated the latter result as grounds for imposing a 7 MB floor (`log.md`, 05:40). That inference is reasonable for a static deployment. It remains untested for a short terminal stage, precisely where the user's dynamic objective differs from the static one.

#### Current course and strongest alternatives

**Continue steps 121 and 122 as bounded diagnostics.** Step 121's full-size injection experiment can discriminate curvature, feedback and interaction. Step 111 already found an 8.8-fold increase in normalized damage for one plan's 2-bit heads (r1247), so the hypothesis has evidence. Step 122 can check sensitivity to calibration text. Neither experiment alone determines whether a better score can improve joint allocation. I would finish the work already launched and reserve the next substantial generation investment for the capacity test.

**The strongest unmeasured external alternative is spending the disputed memory on fewer cached tokens.** [BreadthKV](https://arxiv.org/abs/2610.05685) explicitly compares precision against retained token count under a fixed decode budget and finds that end-to-end calibration matters. It also identifies failure to finish reasoning as a major contributor to losses. That makes it particularly relevant here.

The cheapest observation is to compare a 7 MB state retaining its precision while removing the necessary one or two old KV blocks against the proposed late state conversion, on matched development histories. Charge metadata and the retained window. This is a diagnostic for the named rival, with eviction confined to the baseline as required by `knowledge/literature/2610.05685.md`. A successful simple eviction control would substantially reduce the value of a complex joint controller. A faithful calibrated BreadthKV run would still be owed.

The strongest internal alternative is an equal-byte repair of I7 using the newly identified heads. Its cheapest useful test is to fund the 0.27 MB transplant by taking bits from other heads, with those donor choices made from independent calibration data, then test against HX1017 under the same progressive KV schedule. I would prioritize that if the terminal capacity experiment finds no meaningful opportunity. The underlying evidence is stronger than another attempt to optimize average KL, although the likely gain over HX1017 remains uncertain.

The principal uncertainty in my recommendation is that the interval bought by one megabyte may simply be too short to matter. The existing records permit a cheap check of that risk. This is also why I would avoid starting with another large score derivation or a new 32K generation campaign.


## The researcher's choice
{"review": "process/review/1226-1545", "time": "2026-12-26 15:54", "chosen": "own: D1's tighter cap, as joint arms: at 48 MB, 2-bit KV with the oldest non-prompt blocks dropped when full (BreadthKV's lever, as rival only) under HX1017, G8 and the exact state, against the same cap without dropping and an earlier enforced end; steps 121 and 122 stay as bounded diagnostics; D2 is settled by arithmetic", "why": "Both reviews are right that no allocator can win where the cap does not bind (exact state + KV 3 bit = an arm inside the cap, 0.0 [-3.3, 3.3]). D1's KV-only levers (1 bit, exact window of 64) belong to track kv and go there; 1 bit and eviction in a method of ours need the user's word, asked now. D2: 1 MB of state buys 214 tokens; on the 410 hard items the answers that finish in the last 214 tokens before 8,192 are 1.3 points natural (AL 40.7 -> 42.0), fewer under the enforced end, so a 7 -> 6 MB stage can gain at most that before its own damage. Steps 121 and 122 are the user's standing order (find our own score beside the benchmark) and cost under 12 GPU-h.", "test": "Step 123: 410 hard items at 48 MB by ledger: drop-oldest with HX1017 against the earlier end with HX1017 (does the cap bind, and does dropping beat stopping?), then exact state - HX1017 and G8 - HX1017 under dropping (is state precision worth more once KV is dropped?)"}
