# Research review 1226-2145 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-26 21:00.
Reviewers: codex, claude (agy does not answer (not logged in?): Gemini sits out).
Track kv is worked on by a session of its own beside the lead's: KV cache precision under fixed memory as the output grows; E-0572 / E-0573 of qtopics continue here (E-0195, E-0196, E-0197, E-0198)

Choose on the wake that shows it: `python3 scripts/lab.py choose 1226-2145 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: After step 133 is read, stop state-plan contests at 7 MB and run the long class at its own budget: the 90 hard + 78 development items the original answers in 8K-16K, cap 16,384 tokens, bytes sized to the same mean KV bits at the end (2.31), two seeds, natural first: KV 4 bit throughout (reference), lowered when full, prefix static, all with HX1017; then exact state and the 8.54 MB state under lowering. Before it, with no GPU: re-read the open KV contrasts by paired tokens-to-answer (censored at the cap), and put a standing table of 7 MB state plans at the top of RESEARCH.md.
- why: In the bin where the original fits at 8K nothing is left: KV 4 bit - lowered +1.9, lowered - prefix static +1.3, more precise state negative in every group, 48 MB with dropping does not bind. Every large effect on file sits in the long class, which is still read at an 8K cut against the user's 18:33 rule. State widths are exhausted: E32 71.0 / 90.5 equals 12-25's A2u 72.6 / 90.5, and the gap to HX1017 is the forgetting that A2F put in by constants (82.6 / 93.8).
- evidence: E-0198 r6 (+1.9 [-1.9, 6.1] on 155; +10.0 [2.2, 18.3] on the 90); E-0197 two seeds (+1.3 [-1.0, 3.7] / +1.2 [-1.1, 3.4]); E-0194 r1367 step 123 (four nulls); r1387 split133.py (exact - 7 MB -4.2 / -9.2 / -10.0 / -4.8); len130.py (HX1017 - DB7 at 16K +28.2 in the 8K-16K bin); step 132 r1430-r1452 (E32 71.0 / 90.5, HX1017 81.9 / 92.6); step 80 log line 1664 (A2u 72.6 / 90.5, A2F 82.6 / 93.8, HC 81.8 / 93.6); step 104 and hist198.py (state damage lasts, KV damage does not); log lines 2126, 2142 (185 MB: 4 bit 60.5, PM-KVQ whole 53.1)
- test: On the 168 long-class items at 16K, two seeds, natural: KV 4 bit reference minus the better of lowered-when-full and prefix static; beside it exact state - HX1017 and 8.54 MB - HX1017 under lowering; cost: About 3 GPU-h an arm, 15 GPU-h for five arms, 2 h wall in parallel (estimate from E-0198 r4; joint197.py at 16,384 not checked); the tokens-to-answer re-read and the table need no GPU
- decide: If the reference leads the best in-cap arm by 5 or more with its interval above 0, the problem lives in the long class: E-0198's read x error law is tested there, and a state effect of 5 or more under long lowering becomes the joint result to derive (state damage accumulates, KV damage does not). Otherwise the fixed 7 MB state with simple KV lowering is lossless at every allowed length: tell the user, and choose between going below the 2-bit floor (their word is owed) and reporting the negative result with the closed-loop-error score as the state part.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1226-2145

#### Recommendation

**Stop contesting state plans at 7 MB once step 133 is read, and run the one cell nobody has measured under a cap: the long class (original answers in 8K–16K tokens) at a 16K budget with a cap sized for 16K.** In the cell where the original fits (answers by 8,192, 8K cap, 60 MB), the records now show nothing left to win:

| Lever at 60 MB / 8K | Result | Source |
|---|---|---|
| KV 4 bit throughout (over cap) − lowered when full, 155 items the original answers by 8,192, natural, 2 seeds | +1.9 [-1.9, 6.1] | E-0198 r6 |
| Lowered when full − prefix static, natural / enforced, 2 seeds | +1.3 [-1.0, 3.7] / +1.2 [-1.1, 3.4] | E-0197, told 20:38 |
| More precise state, natural, every length group | −4 to −10 | r1387, split133.py |
| 48 MB with oldest blocks dropped: does the cap bind (enforced) | +1.7 [-1.7, 4.9] | r1367 |
| State worth more once KV is dropped | −1.2 [-6.1, 3.7] | r1367 |

Every large effect on file sits in the long class or beyond:

- KV 4 bit − lowered when full on the 90 items the original answers in 8K–16K: +10.0 [2.2, 18.3], though read at an 8K cut (E-0198 r6).
- HX1017 − DB7 at 16K natural by the original's length: +0.7 / +7.5 / +28.2 / +18.6 (len130.py, log 18:4x).
- At 185 MB / 32K: KV 4 bit 60.5 against PM-KVQ whole 53.1 (E-0194 log lines 2126, 2142, from track kv).

The user's 18:33 rule says each bin is read at a budget the original fits. Steps 132 and 133 still read the 16K bin at an 8,192 cut, where a gain means "ends sooner than the original would".

#### The test

- **Items:** the 90 hard items of the 8K–16K class, plus the 78 development items of that class.
- **Setup:** cap 16,384 tokens, bytes sized to the same mean KV bits at the end (2.31), two seeds, natural first.
- **Arms with HX1017:**
  1. KV 4 bit throughout (reference, over the cap).
  2. KV lowered when full.
  3. Prefix static.
- **Joint arms under lowering:**
  4. Exact state.
  5. The 8.54 MB state (G8).

Arms 4 and 5 carry the one joint prediction the records support. KV damage follows what is stored now (hist198.py, E-0198 20:05), while state damage persists (step 104: .67 still there 1,024–2,048 tokens later). So the state's worth should grow with length, and 1.5 MB is about 1.4 % of a 16K cap.

Cost is roughly 3 GPU-h an arm, about 15 in all, scaled from E-0198 r4. That is an estimate; I did not check that joint197.py runs at 16,384.

#### What each outcome changes

- **Reference − best in-cap arm ≥ 5 with the interval above 0.** The problem lives here. E-0198's read × error law then has a loss to predict, and a state effect under long lowering gives the first joint result.
- **No room here either.** With this codec and its 2-bit floors, a fixed 7 MB state plus simple KV lowering is lossless at every allowed length. Tell the user so. The contribution must then come from below the floor (their word is still owed since 15:5x) or be the negative result itself.

#### Against continuing

The chain after step 133 (D32, QBitDelta, a second model) can at best confirm +5.7 natural / +2.1 enforced over DB7 at one budget, while E32 stays 10.9 below HX1017.

That gap is already explained on file. On 12-25 (step 80, log line 1664), widths from a score without added forgetting (A2u) gave 72.6 / 90.5. The same widths with forgetting put in by constants (A2F) gave 82.6 / 93.8, against HX1017 with compensation at 81.8 / 93.6. E32 today is 71.0 / 90.5.

So any reasonable score reaches about 71–73 / 90.5. The remaining +10 / +3 is the mean law, which is published in kind (2612.29580) and is not an allocation. The exact state scores 93.8 enforced, so widths have about 2 points left.

#### Strongest unmeasured alternative

The alternative is early free bytes: start KV at 4 bit and go 4 → 3 → 2, as PM-KVQ does, where the 60 MB arm starts at 3. E-0198 saw 4 bit lead by +5.1 [0.6, 9.6] at 5,120 tokens, before any lowering.

The cheapest observation is the uniform 3-bit arm track kv already proposed (245 items × 2 seeds, about 1.7 GPU-h). It separates "3 → 4 pays" from "lowering to 2 costs". I rank it second because on the 155 main items the whole lead is only +1.9.

#### Progress

#### Six hours

About 115 runs, steps 123–133, plus E-0197 closed and E-0198 opened.

- **Step 123 (the last chosen direction):** all four frozen readings null at 48 MB. It established that even dropping 20 % of KV does not bind under the enforced end. Natural fell from 42.0 to 37.6, and that difference was never given an interval.
- **Left untested:** the last review's own branch for this outcome, stepping the cap down until it binds. The work went to the state score instead.
- **Score chain (steps 124–132):** calibration text decides; the codec's closed-loop error beats the plain error by +5.8 slip at equal places (r1404); equal window weights help. E32 then cured broken answers in generation (1 of 398 wrong) and beat DB7.
- **Step 131:** which text breaks is a draw (live-live correlation .12–.24), so one-run slips are single draws.
- **Track kv:** which blocks are low decides; past low precision leaves no visible damage; finished texts are right in either arm 98–100 % of the time.

#### Three days

- 12-23/24: found the mean law and weak writes.
- 12-25: forgetting reproduces 95 % of HX1017's lead (r1095); a plan built from causes equals the hand-made one (step 80).
- 12-26: the first dynamic benchmark, then seven nulls for any state/KV exchange.

Goal status is unchanged: NOT MET.

#### Root cause

The problem is too small at the cell being tested, and the endpoint moved under the work.

- **Two causes, two endpoints.** Delay (mean law, KV now) rules the natural score. Slips at sure tokens rule the enforced one.
- **The target did not follow the endpoint.** The user set enforced at 01:41 and natural in bins at 18:33. The score target, slip, was chosen under the first and judged under the second. E32 did what it was built for, and the gap that remains is the other cause.
- **The working model does not predict.** The researcher's own forecasts missed at steps 121, 123, 127, 128, 129, 130 and 131.

#### Record not applied

Steps 124–132 requested roughly 40–50 GPU-h by the run sizes in log.md and arrived at the accuracy level of 12-25's A2u. The same day's A2F row already showed where the rest lies.

It is not a pure repeat. The closed-loop-error finding is new, and A2's score failed at 6 MB (r1165).

It could happen because step 132's frozen references were only KC and KI, and RESEARCH.md "Now" is about 180 chronological lines in which step 80 has scrolled away.

**The one change:** a standing table of 7 MB plans at the top of RESEARCH.md (exact, HX1017 + compensation, A2u, A2F, DB7, E32; natural / enforced, same items). Every new plan's forecast is written against it before GPU is spent.

#### Faster tests

Most verdicts today are OPEN with half-widths of 3–4 points on effects of 1–3. Since finished texts are nearly always right, the natural signal is the finishing time.

One pre-declared statistic on files already on disk would do it: paired tokens-to-answer, censored at the cap. It can re-read lowered-when-full against prefix static, and 4 bit against lowered, with no GPU, and it avoids "seven looks at one curve".

Outside work agrees that length is the channel:

- [Quantization Hurts Reasoning?](https://arxiv.org/html/2504.04823v2) §4.1: outputs lengthen only under aggressive quantization; 4-bit KV is near-lossless.
- [Hold Onto That Thought](https://arxiv.org/html/2512.12008v1) §4.5, 4.7: eviction at low budgets lengthens reasoning traces. It covers eviction only.

#### Uncertainties

- **Comparability.** A2u / A2F (12-25) and E32 (today) ran under KV settings that may differ. HX1017 is 81.8 and 81.9 in the two, which suggests they are comparable.
- **Power.** 168 items × 2 seeds gives a half-width of about ±6, so only effects of 6 or more are readable by right/wrong.
- **State room at 16K may be nil.** On development items HX1017 with compensation equals the original at 16K (r996).
- **What I read.** E-0194 log from 14:20 and selected 12-25 lines, the plans of steps 93–102 and 130–133, all of E-0198, RESEARCH.md "Now", and the user's words in goal_sources.md. I read E-0195–0197 only through what was told to the lead. I opened no raw outputs and ran nothing.

## D2 (direction)
- next: Finish step 133, then complete the generated 2x2 comparison of snapshot versus closed-loop write error and raw versus equal calibration-window weighting by running D32 and W32 beside the existing D32e and E32. Screen the published calibration-horizon correction and retain E32 plus targeted forgetting as a bounded diagnostic.
- why: The first promising new score improves natural accuracy over DB7 but remains 10.9 points behind HX1017. The current planned D32 comparison alone cannot separate the contribution of the deployed error from window weighting. Larger state allocations have repeatedly failed to buy natural accuracy, and the prefix static has removed the demonstrated advantage of KV-only dynamics.
- evidence: E-0194 r1367 at 48 MB, D8 minus D7 natural -4.6 [-8.8,-0.5]; r1382 equal weighting improves slip 4.4; r1404 closed-loop error improves slip 5.8 [3.0,8.9]; r1430-r1452 E32 minus DB7 natural +5.7 [2.7,8.7], minus HX1017 -10.9 [-14.0,-7.9]; r1149 A2u already beats DB7v by 8.2. E-0197 log 20:40 dynamic minus prefix +1.3 [-1.0,3.7]. E-0198 r6 harder original-length group +10.0 [2.2,18.3] for unrestricted 4-bit KV.
- test: Paired natural generated accuracy of W32 minus D32 and E32 minus D32e on matched items, codec, compensation, KV schedule, card type and bytes. Report their interaction and original-length groups. Check whether corrected GGA changes the disputed widths before promoting the score.; cost: About 3.4 GPU-hours for two additional natural development arms, approximately 5-6 including enforced diagnostics. Calibration correction begins with existing records. Step 133 is already running.
- decide: If replication holds and closed-loop pricing independently improves the credible snapshot rival, carry that price into an equal-byte state-versus-KV transition where the policies disagree. If the benefit depends on the weak D32e arm or disappears with horizon correction, pursue calibration and retention instead. If targeted forgetting restores completion without impairing solving, separate retention control from fidelity pricing.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review · December 26, 21:45 KST

#### Recommendation

**Finish step 133, then establish whether pricing the actual recurrent write error earns an advantage over a properly calibrated published allocator. Make that comparison the main experiment of the next six hours.**

The project finally has a candidate contribution that changes generated accuracy. E32 beats the older published allocation by **5.7 points naturally** on 634 development items. It also falls **10.9 points behind HX1017**, the hand-designed allocation occupying the same memory. Both results matter. There is something worth pursuing, and considerable room to improve it.

The most informative next experiment is slightly different from the one currently planned. Complete the following comparison in generated answers, reusing the plans already built.

| Error used to allocate widths | Published window weighting | Equal window weighting |
|---|---|---|
| Snapshot quantization error | D32 | D32e |
| Actual closed-loop write error | W32 | E32 |

D32e and E32 have already run. **Run D32 and W32 together.** The current plan adds D32 alone, which leaves the central attribution unresolved if E32 beats it.

The scientific question is whether accounting for the error actually introduced by the deployed codec changes which heads deserve memory, consistently enough to improve generated answers. If it does, the project has a credible basis for pricing a future change of state precision as the KV cache grows. If the gain instead comes mostly from calibration weighting, the research should move to understanding calibration and memory lifetime.

I would keep the planned E32 forgetting intervention as a bounded diagnostic alongside this comparison. I would defer another sweep of memory caps.

#### What changed in six hours

#### 1. The previous review's tighter-cap experiment answered the most useful part of its question

Step 123 finished at 19:09. It compared the same 410 hard items under the following conditions.

| Configuration | Natural accuracy | Enforced accuracy |
|---|---:|---:|
| 60.2 MB, HX1017, progressive KV narrowing | 42.0 | 71.0 |
| 48 MB, HX1017, drop oldest blocks | 37.6 | 69.3 |
| 48 MB, HX1017, stop early | 24.9 | 67.3 |
| 48 MB, larger 8.54 MB state, drop oldest | 32.9 | 70.2 |
| Exact state with the same drops, diagnostic | 32.0 | 69.5 |

Source: `experiments/E-0194/results.jsonl`, r1367, and `log.md`, 19:09–19:1x.

The frozen enforced-end test found no convincing evidence that losing KV makes additional state precision more valuable. The interaction was −1.2 points [−6.1, 3.7]. The purchasable larger state gained 1.0 [−2.4, 4.4] enforced and lost 4.6 [−8.8, −0.5] naturally.

That is useful negative evidence against the presumed exchange between two kinds of memory.

I would qualify the conclusion that the cap does not bind. **On the user's preferred natural endpoint, dropping beats stopping by 12.7 points**, and the best 48 MB arm is 4.4 points below the 60.2 MB reference. The experiment establishes that how the available output capacity is used matters. It has yet to establish that a more precise recurrent state can recover the loss.

The subsequent breakdown by original output length strengthens this conclusion. More precise state brought no natural gain in any of the four groups at either cap (`E-0194/log.md`, 20:3x–20:4x). The missing state benefit cannot readily be explained by averaging short and long questions together.

The previous decision to skip a 7→6 MB transition near the last 214 tokens was reasonable. The available natural gain was bounded at roughly 1.3 points before accounting for damage from the conversion (`decisions.jsonl`, 15:54).

#### 2. The KV track substantially raised the standard for a dynamic method

The most consequential benchmark discovery was the strength of a simple static allocation that protects the beginning of the text.

- At 32K output tokens, 512 new maths questions and two seeds, progressive narrowing gained 3.7 [1.0, 6.5] naturally over its own terminal widths applied throughout. Against a static allocation protecting the first 51–56 blocks, the gain fell to 2.1 [−0.5, 4.8]. The enforced gain was 0.5 [−1.9, 2.7] (`E-0196/log.md`, 17:45, corrected scoring).
- At 8K, 410 hard items and two seeds, late narrowing gained 1.3 [−1.0, 3.7] naturally and 1.2 [−1.1, 3.4] enforced against the prefix static. Spending those same bytes on the last blocks instead of the first lost 9.3 [5.1, 13.4] naturally (`E-0197/log.md`, 20:40).

The lead appropriately withdrew the earlier claim from step 115. This is a genuine advance toward a publishable comparison. A dynamic method must now justify itself against a static plan that exploits where the important information is stored.

There is still a promising lead. At 21:23, E-0198 r6 found that unrestricted 4-bit KV beat progressive narrowing by 10.0 [2.2, 18.3] naturally on the 90 difficult items whose original answers arrive between 8K and 16K. The preregistered group of 155 easier items gave only 1.9 [−1.9, 6.1]. The harder-group result is exploratory and uses an over-budget reference.

The KV track's suggested uniform 3-bit control is worth its estimated 1.7 GPU-hours if pursued as a causal comparison. It separates damage already present at 3 bits from the subsequent lowering to 2 bits. The timing curves alone cannot make that separation (`E-0198/whenn.txt`, `log.md`, 21:23). Keep this experiment on the KV track with a fixed state and both terminal and trajectory-average KV bits, as the user requested.

#### 3. The state investigation discovered a much more actionable problem

The progression through steps 122–132 is the strongest work of this window.

| Experiment | What it established |
|---|---|
| r1333, r1366 | Calibration text substantially changes which sensitive heads the score protects. Changing the starting position alone does not explain it. |
| r1345 | On fixed puzzle texts, the deployed-error plan calibrated on maths reasoning incurred 69.3 units of answer slip versus 19.6 with WikiText. |
| r1373 | Doubling WikiText calibration leaves most of the gap to HX1017 intact. |
| r1382 | Equal weighting of calibration windows reduces slip from 18.8 to 14.3. One window had accounted for 68% of the raw benefit. |
| r1404 | At matched write positions, the actual closed-loop error improves slip from 24.6 to 18.8, a gain of 5.8 [3.0, 8.9]. |
| r1402 | Directly measuring damage at confident tokens on WikiText orders the 13 plans worse than the equal-window gradient score, Spearman .57 versus .90. |
| r1430–r1452 | The selected plan improves generated accuracy over DB7, while remaining materially behind HX1017. |

Sources: `experiments/E-0194/results.jsonl`, `log.md`, 16:14–21:25, and `plan.md`, steps 122–132.

The generated results deserve particular attention.

| 7 MB allocation | Natural | Enforced |
|---|---:|---:|
| HX1017 | 81.9 | 92.6 |
| E32 | 71.0 | 90.5 |
| I7 | 69.6 | 85.3 |
| DB7 | 65.3 | 88.5 |
| D32e | 56.3 | 75.6 |

E32 improves over DB7 by 5.7 [2.7, 8.7] naturally and 2.1 [0.2, 4.1] enforced. Against HX1017 its natural deficits by original answer length were 3.7, 16.7, 19.4 and 0 points for the four successive groups. The difficult questions that the original can eventually answer are where the research opportunity lies.

The especially large E32 advantage over D32e cannot yet support a claim about the improvement over published work. D32e itself loses nine natural points to DB7. The 21:34 investigation found that 12 of the 33 heads it narrows relative to DB7 are in layer zero. Earlier step 52, r615, independently located a large copying deficit there. This is a credible explanation for the malformed answers, pending intervention.

Step 133 was running at the review cutoff, r1453–r1467. Its second pool of 746 items has been used in earlier investigations but has not previously been evaluated with E32. This is a useful replication with a frozen comparison. It should be allowed to finish.

#### What the preceding three days explain

The project has increasingly good evidence that the most faithful approximation of the recurrent state need not give the best answer by a fixed deadline.

- On December 23–24, E-0192 and early E-0194 separated errors in retained old content from errors in new writes. In E-0194 r145 and r168, changing retention around an already stated solution altered closing substantially.
- On December 24, the real F1→A2 carried-state switch worked technically, but the gain over a single static plan on maths largely disappeared under a common deadline. The switch remained behind compensated HX1017 (`E-0194`, r765, r800, r813, r853).
- On December 25, targeted forgetting beat moving the same amount of forgetting to other heads by 12.8 [10.4, 15.2] natural points. Yet A2F versus A2u under the common deadline gave −0.8 [−1.8, 0.2] (`r1035`, `r1031`).
- Early December 26, transferring HX1017's retention law explained 8.8 of 9.5 enforced points in the simplified compensated model (`r1133`). The direct transfer back into the real codec was much less persuasive (`r1153`). A2u had already beaten DB7v by 8.2 natural and 5.5 enforced points on the second pool (`r1149`).
- The morning's joint replay found that earlier precision has a persistent downstream effect (`r1159`), and that some scores can order state-versus-KV exchanges on fixed texts (`r1187`). Generated answers then contradicted the simple fidelity ordering. The I7 plan had substantially lower KL than HX1017 and worse accuracy (`E-0194/log.md`, 10:59–12:xx, steps 112–114).

These findings explain why another improvement over DB7 alone would be insufficient. The project already had one such score in A2u. E32 must establish what new mechanism it captures, how reliably it generalizes, and which allocation decision that mechanism improves.

The user's December 26 instructions make the priority clear. The final goal is dynamic joint allocation as output grows. A gradient score is acceptable, the project's own contribution must be identifiable, and natural accuracy by original length takes precedence over the forced ending (`process/goal_sources.md`, 02:57, 03:20, 08:4x, 18:33 and 20:31).

#### Where the research chain is weakest

**The project has been finding real causes, then changing several conditions at once when converting those causes into an allocation rule.** Consequently, expensive comparisons often establish that two plans differ without establishing which idea deserves credit.

Three related cases illustrate the problem.

#### The published comparison was already better specified than the experiments

The December 25 09:11 prior review k17 recorded both the published gradient formulation and WikiText calibration. The local paper record `knowledge/literature/2610.39931.md` specifies 32 segments of 2,048 tokens. DB7 was already available.

Nevertheless, the earlier I7/G7/G8 experiments were described as the published cost until the 14:22 correction on December 26. They used sampled labels and different calibration text. Once the distinctions were tested, calibration text alone produced an enormous difference in step 124.

The underlying experiments still taught the project about KL-based allocation. The avoidable loss was the time spent interpreting them as evidence against the wrong rival.

#### The same comparison required two repairs this afternoon

Step 124's plain-error plan priced only the beginning of the window. Step 127 was subsequently described as holding positions equal, although it compared 31 snapshots with 2,048 writes and conversion. Partner p61 and p62 identified both problems. Step 129 finally held the positions equal.

The intermediate step 127 consumed **2.13 actual GPU-hours** across r1376–r1380. The corrected dense calculation and evaluation consumed another **3.12 GPU-hours** across r1383–r1386 and r1403–r1404 (`E-0194/jobs.jsonl`). The intermediate arm did supply a useful density control. Its full cost was not wasted, but the decisive comparison could have been purchased first.

#### A previous score already won the nominal contest

Step 99's A2u result is stronger than the current E32-versus-DB7 result in some respects, although the two use different KV conditions and cannot be compared directly. The current step 133 plan goes from confirmation against DB7 to D32 and a second model without explicitly requiring a comparison against the best previous scored plan.

This makes it too easy to rediscover the same headline while the scientific question changes underneath it.

**One change would address all three cases.** Give every allocation experiment a machine-readable comparison record containing calibration corpus and positions, label source, weighting, error definition, codec, compensation, charged bytes, KV policy and endpoint. Before launching, show the differences from the named reference and require the claimed single-factor comparison to have exactly that difference. Include the strongest earlier scored plan and the strongest heuristic in the same record.

The new `code/mk133.py` already checks actual plan bytes and coefficient availability following the failed step 132 launches. Extending this approach to the scientific comparison would yield more useful experiments faster than another round of idea generation.

#### The strongest alternative from the literature

The most relevant outside direction is **correcting limited calibration horizons for heads that remember information much longer than the calibration segment**.

[GGA and Pure-Write Sliding Windows](https://arxiv.org/abs/2610.39931) already combine gradient sensitivity with candidate quantization residuals and show that both width allocation and recent-write maintenance affect reasoning length. Those ingredients cannot carry the novelty claim here.

[Lee and Lee, *Beyond the Calibration Window*, Section 5](https://arxiv.org/html/2612.12939v1) directly examine this issue for GGA. They compare head allocations based on the first 2K and 32K tokens of the same documents and adapt a memory-length correction to the GGA cost. Their quantization experiment uses a pure GDN 1.3B model, leaving transfer to this project's hybrid model, compensated codec and reasoning endpoints unresolved.

The project found this paper at 18:52 in prior k35. It is a particularly important rival because doubling the **number** of short windows in step 125 leaves their **duration** unchanged. That experiment cannot exclude a horizon bias.

The cheapest observation is to apply the published correction to the existing per-head snapshot costs using measured decay statistics, then inspect the resulting width changes and fixed-text damage. If the correction restores the important heads and removes most of the W32 advantage, promote corrected GGA to the generated comparison before claiming novelty. If the widths barely change, move on. This should require little additional GPU work if the necessary statistics already exist.

QBitDelta remains an uncertainty. The earlier k10 and k20 records report access to a listing only. I also could not retrieve the underlying manuscript. Priority over that method remains unverified.

#### The next six hours

#### First, finish the replication and complete the attribution

Use the same generation driver, items, sampling seeds, compensation construction and card type for D32 and W32. Reuse E32 and D32e where those conditions match. Grade natural accuracy first, with the original-length groups and enforced result beside it.

The four plans answer three distinct questions.

1. **W32 minus D32** measures the benefit of closed-loop pricing under the published weighting.
2. **E32 minus D32e** measures the same change under equal weighting.
3. **The difference between those effects** measures whether the apparent contribution depends on the calibration weighting.

Require an independently positive effect against a credible snapshot rival before promoting the score. An advantage concentrated in the exceptionally weak D32e arm would be interesting evidence about robustness, with a different claim.

At the observed runtime of approximately 1.7 GPU-hours per natural arm on the development pool, two additional natural arms should cost about 3.4 GPU-hours. Allow roughly 5–6 GPU-hours including forced diagnostics and grading runs. These are estimates from `E-0194/jobs.jsonl`, r1430–r1449.

#### Second, use the forgetting intervention to identify the remaining objective

The existing proposal from partner p65 is strong. On the 86 development items where HX1017 wins and E32 fails, the earlier A2 experiment recovered 62/65 correct answers with F1 forgetting across two seeds, versus 41/40 without it and 40/39 with the same dose moved elsewhere (`E-0194/partner/p65.md`).

Apply the intervention to E32 with unchanged widths, KV and compensation. Evaluate the full pool to avoid selecting on outcomes. Include the moved-dose control if the targeted intervention succeeds.

The interesting finding would be recovery of natural answers while preserving correctness under the common reader. That would justify separating two functions of a future state allocator: protecting information required for reasoning and controlling how long obsolete information persists.

The distinction matters because the remaining deficit includes solving. Among the 106 items where both E32 and HX1017 were forced to answer, HX1017 got 62 right and E32 got 52. Faster completion alone may leave that deficit untouched.

#### Third, return the surviving mechanism to the joint decision

If the closed-loop contribution survives, calculate it on either side of a real state-width transition using the carried state and the remaining decoding horizon. Compare the predicted damage of releasing a particular amount of state memory now with releasing equal bytes from KV at the same time.

The first target should be a decision on which the new price, the published price and the existing static policy disagree. Step 103 already supplies much of the replay machinery. The generated comparison should include the prefix static and KV-only progressive narrowing, with the same charged peak and a subsequent packed-memory check.

A score that cannot produce such a disagreement has little immediate value for the joint goal. Conversely, a correct prediction of an exchange that the simpler policies get wrong would be a much stronger contribution than another aggregate improvement over DB7.

The project has enough promising ideas for this window. Its largest opportunity for acceleration is making each experiment settle the causal distinction that determines which idea survives.


## The researcher's choice
{"review": "process/review/1226-2145", "time": "2026-12-26 21:54", "chosen": "D1 D2", "why": "D2: E32's win cannot be called ours until the two things we changed (closed-loop error, equal window weight) are separated against the published form on the same windows; D32 and W32 are built, 3.4 GPU-h, no new allocation. D1: the 8K-16K class was always read at an 8K cut, against the user's 18:33 rule; it is the only cell with large effects left, and the only one where a joint effect is predicted (state damage lasts, KV damage does not). Its KV-only arms belong to track kv and go there; the lead runs the state arms.", "test": "Step 134: W32 - D32 and E32 - D32e natural on the 634 items and their interaction. Step 135: on the items the original answers in 8K-16K, cap 16,384, bytes at 2.31 mean KV bits at the end, two seeds, natural: 8.54 MB state and exact state against HX1017 under the same lowering; a joint effect needs 5 points with its interval above 0."}
