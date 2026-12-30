# Research review 1230-0945 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-30 09:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1230-0945 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" --blocker B1="<how it is resolved>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: The running round-two readout cannot measure KL against an unchanged teacher over its entire declared window.
- evidence: E-0194/code/mk294.py:21-25 inserts a K0 cut into reference R at the last block. E-0191/specs/q179c50V_h285_ld_0.json has that cut at 4480 for n011 with prompt length 57 and 4480 generated tokens. E-0194/code/slope294.py:3 sums through the end. E-0194/code/read285.py:2 documents the same issue.
- fix: Before deciding, truncate each paired sum at the reference's first cut using the actual prompt length and tab, and report the full-window sensitivity beside it. If the decision changes, rerun the contenders with a genuinely uncut reference. Make the shared reader enforce this boundary in future.

## D1 (direction)
- next: Finish the 19-direction search and use its full text-by-queue loss matrix to test whether pre-cut state and KV statistics predict a better allocation for each request.
- why: Global repricing and the first additive whole-queue predictor have found little improvement over X. The same candidate wins on one panel and loses on the other, and the project has never established how much of that variation is predictable before compression.
- evidence: E-0194 partner/p143.md quarter mix 1.048 versus .925, r3803-r3810 pooled .984 [.928,1.030], gradient ranking .96/.74 versus learned .65/.67, r3759 retained counter content .18 for held X versus .77 for P, r3811-r3818 running.
- test: Rescore clean common windows. Bound per-request room among the 39 queues, then compare a cross-fitted pre-cut selector with X, the training-fold best constant queue and shuffled features. Validate one frozen selector on fresh requests before counter and natural-answer tests.; cost: No additional GPU cost for the loss matrix and optimistic bound. Estimate 1-3 GPU-hours for a small fresh paired replay if saved pre-cut features suffice, with feature collection extra if needed.
- decide: If predictable selection beats the best constant choice and saves at least 3% KL on fresh texts with a paired interval excluding zero, advance to .50/.60 content and measured-peak accuracy tests. Otherwise retain the best validated global queue and compute the relaxed schedule-optimization bound before further GPU search.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Use the 39 queues already running to test whether the best allocation differs predictably between requests.** Finish the planned direct search, then use its measurements to decide whether the next predictor should learn **which queue fits the current request**.

The strongest evidence for this direction arrived this morning. The same quarter-mix queue costs **1.048 times X’s KL on one half of the calibration texts and 0.925 on the other**. Its pooled result, 0.984, hides that difference. Meanwhile, all 38 random price perturbations lose on average, and the learned global predictor ranks nearby queues worse than X’s existing gradient price (`experiments/E-0194/partner/p143.md`, `log.md` 09:32–09:38, r3803–r3810).

That difference could be sampling noise. Establish whether it is repeatable before building another scoring method. The running experiment provides the cheapest opportunity to do so.

#### The decisive experiment

1. **Measure the available improvement on the CPU.** From r3811–r3818, retain the matrix of KL by text and queue. Compare X, the best single queue, and the best queue separately for each text. Use identical clean-reference windows. Report the distribution of paired gains and the fraction of texts preferring each direction. The last comparison is an optimistic bound within these 39 queues.
2. **Test whether the improvement is predictable.** Split by request. On training requests, fit a small regularized predictor of each queue’s excess KL over X from quantities available before the first cut, such as per-head state energy, quantization residuals at candidate widths and K/V scale dispersion. Start with the broad state-versus-KV and width directions already measured. Compare against the best constant choice selected on the same training fold and a shuffled-feature control. Keep X as an available choice.
3. **Validate one frozen selector.** If there is meaningful room and the held-out selection improves on the constant choice, run the selected queue, X and the strongest global challenger on fresh texts. Require at least 3% less aggregate KL with a paired interval excluding zero before expanding. Then measure counter accuracy at .50 and .60, natural MATH and ZebraLogic answers, and equal measured peak memory. Keep PM-KVQ on GGA+PW 4, 5 and 6 bit beside X.

The 16 current calibration requests are all mathematics (`E-0191/specs/q179c50V_h285_ld_*.json`). They can identify a reason to proceed, but cannot establish generalization across tasks. The selector must use pre-cut information only, with no answer labels, generated future tokens, termination objective, token allocation or pruning. This stays inside the user's latest directions (`process/goal_sources.md`, 12-29 15:1x–23:41 and 12-30 05:43–05:47).

The conceptual change is small enough to test quickly. X estimates the average damage of each head. A conditional predictor asks whether the **relative damage of two feasible allocations changes with the state actually being compressed**. The published [Ada-KV](https://arxiv.org/abs/2407.11550) provides precedent for heterogeneous attention-head budgets. Its eviction mechanism is outside the present scope, and it supplies no evidence that this proposed joint recurrent-state selector will work.

#### What changed in six hours

The previous review's chosen direction produced a real improvement in reach, along with a useful demonstration of why reach alone is insufficient.

| Experiment | Finding | Consequence |
|---|---|---|
| Step 288, r3741–r3748 | Early row pruning P/X KL was 0.87 at N4 .50, 0.98 at N4 .60, 1.03 and 1.04 at N8 | The apparent advantage was confined to one cell. |
| Step 289, r3751–r3752 | P rescued 68 N4 answers and lost 64 previously correct answers | A favorable aggregate KL and four additional correct answers provide weak evidence of a better allocation. |
| Corrected late policy M, r3757–r3758 and r3760–r3761 | N4 .50 gained 29/400 answers, +7.2 points [4.8, 10.0]. N8 gained 18/400, +4.5 [2.5, 6.8]. All previously correct answers survived. | The last review correctly identified the value of extending X after its menu is exhausted. |
| Steps 290–292, r3756 and r3759 | M recovered only .24 [.19, .29] of the uncut model’s additional correct counter lines. Holding X’s final allocation without further cuts recovered .18 [.14, .22]. Early P recovered .77 [.67, .87]. | The late collapse was already largely determined by X’s preceding allocation. Extra capacity alone cannot repair it. |

Sources are `experiments/E-0194/log.md` 04:00–06:52, `code/mk289.py`, `facts292.md` and `code/why290.py`.

M is worth retaining as a measured capacity extension. Its row savings remain ledger estimates with masked rows, and the user questioned pruning as the main research direction at 05:43. Further row-menu development should wait. The important unresolved finding is the separation between P’s much better retained counter content and its disappointing natural-answer result.

#### The score investigation made genuine progress

The researcher followed the 05:47 request to revisit earlier work. `score_history.md` recovered 31 comparisons, including the static 7 MB group-JSD result HG7 over DB7 of +3.5 [0.5, 6.5] in E-0190 r65. This corrected the earlier blanket statement that JSD always lost in answers. `score_literature.md`, ideas i7–i10 and prior checks k89–k92 also supplied relevant alternatives before the present experiments.

Three new results narrow the search considerably.

- **Repricing at the allocation already reached changed little.** Step 293 recovered 99% of X’s freed bytes in the same units, 95% for state alone. The signed first-order component reproduced poorly across halves of the calibration texts, .13–.48. The 99% figure exaggerates agreement because even shuffled prices overlap by .933. The new queue was never replayed, so its actual gain remains unknown (r3775–r3781, `log.md` 07:57).
- **The age explanation weakened.** After correcting the horizon, measured learned-queue N/X was 1.120, reconstructed with ages 1.137 and without ages 1.046. Both rank X first. The original apparent reversal came from integrating beyond reachable tokens (`partner/p143.md`, `log.md` 09:32). The correction was appropriate.
- **The first whole-queue predictor failed its selection test.** Near X, held-out ranking correlations were .65/.67 with ages and .41/.67 without, against .96/.74 for X’s original price. The best of 42 alternatives was .984 [.928, 1.030]. The 19-direction direct search started at 09:42 and had no result at this review’s cutoff (`code/fit294c.py`, `code/pr294d.py`, r3803–r3818).

This tests a useful version of the proposed predictor. It does **not** settle the user's broader ActQuant question. The current fit still represents a whole queue through additive unit prices, and the first failed ranking gate switched to direct search before a repeated measure–refit cycle on successful proposals.

#### Why progress has stalled over three days

The project has established that allocation matters. The remaining difficulty is identifying a decision that improves on a strong allocation.

On December 27–28, the progressive joint method established large advantages over fixed-state PM-KVQ at tight caps. With the corrected X and no added forgetting, N8 .50 gained 23.5 points over plain PM-KVQ, and N16 gained 13.0 (`RESEARCH.md`, r3018–r3019 and corresponding N16 comparison). Much of the advantage came from reach. The improved fixed-state rivals narrowed it considerably.

On December 29, the project learned why shortening generation was a misleading objective. The apparent gains from added forgetting carried a **21.2-point counter loss** on an 8-bit state, and a prompt-dependent choice of fixed widths beat the proposed rising-width rule by nine points at N16 .50 (r3572, r3471–r3472, `oracle248.txt`). The latter is evidence of heterogeneity in a different intervention. It does not establish that X’s best head allocation varies predictably.

The counters introduced a more informative test. At the settled .50 and .60 caps, X scored 63.3 and 70.6 against 52.2 and 62.9 for the strongest tested PM-KVQ plus GGA+PW rival (r3594). Shuffling state heads caused large losses. Uniformly changing KV prices, reweighting by old-content demand and repricing KV on lowered KV bases produced no convincing advance (steps 271–275).

The persistent weakness is that **most score experiments average over requests before asking whether the same choice is appropriate for each one**. Step 235’s .905 whole-plan KL correlation came from eight unseen head sets on puzzles. It established that large differences can be ranked. It never established the resolution needed to choose among nearly equivalent gradual queues (`score_history.md`, row 28). The current predictor likewise averages block losses within panels. The project has now measured enough competing trajectories to check the assumption directly.

The panel disagreement identified by p143 was used to correct validation. Its possible implication for the allocation itself remains untested. That is the most consequential opportunity I found in the existing record.

#### Comparison with continuing the current course

**Finish round two.** Its paired perturbations are a sensible way to find broad errors in X’s price table. If a global queue earns the frozen improvement on fresh texts, take it forward as the new constant baseline. A failure to reject all 19 slopes only establishes insufficient evidence along those finite perturbations. It cannot establish that X is stationary, particularly with 16 texts and a discrete greedy queue.

The strongest other unmeasured alternative is **global schedule optimization at X’s existing prices**. `code/loop294.py` repeatedly takes the cheapest current damage per freed byte. A KV cut also lowers future memory growth, whereas a state cut frees a fixed amount. Current marginal cost alone need not minimize cumulative damage under every subsequent cap.

The cheapest observation is a CPU lower bound. At each successive memory constraint, solve the relaxed minimum additive damage over feasible widths independently, allowing earlier decisions to be undone for this bound only. Sum the minima with their actual durations and compare with X’s predicted cumulative damage. If even this optimistic bound saves under 3%, close the search-only question for that price. If it saves materially more, construct a feasible monotone schedule and replay it. This is a strong fallback if per-request differences prove unpredictable. I would prioritize the conditional test because the existing panel discrepancy supplies a measured reason to investigate it.

#### Resource use and corrections

- **The faulty first late cut cost 2.69 GPU-hours.** r3749, r3750, r3753 and r3755 consumed .719, .727, .605 and .640 GPU-hours respectively (`jobs.jsonl`). `late.py` first drove all 145 remaining higher-width heads to two bits. The predicted cost jumped from 46 to 460 millinats per token although row cuts could free the same bytes for about two. M corrected the policy. Add a CPU assertion and print the first transition beyond X’s endpoint, including its competing actions and total predicted damage, before launching the natural-answer and permutation runs.
- **Another .98 GPU-hours went into the four held-plan runs subsequently stopped**, r3791–r3794 (`jobs.jsonl`, `log.md` 08:59). The first eight texts already supported the decision. Make held-plan measurements sequential by panel when their purpose is an early screen, particularly once real gradual replay is available.
- `gpu_use.txt` covers 14.0 observed card-hours at 70% mean utilization, with 1% idle and 21% slow. It missed 270 E-0194 runs. There is insufficient coverage to attribute additional hours to idle cards or inefficient kernels.

One measurement issue still affects the running decision. The step-294 generator inserts a real K-head cut in the nominally uncut reference’s final block. For example, `info294_ld.json` records n011’s prompt length as 57 and output length as 4,480, while the actual `q179c50V_h285_ld_0.json` reference converts K0 at absolute position 4,480. Its last approximately 57 generated positions therefore have a changed reference. `slope294.py` sums through the end. The same issue was recognized in step 285, whose reader provided a clean-reference calculation. The corrected step-294 horizon still needs that protection. The existing outputs can be rescored before any rerun.

Finally, equal measured peak remains open. The 04:56 sensitivity calculation deducting 384 tokens leaves X ahead of the strongest fixed-state rivals by 12.0, 9.8 and 10.8 points at N4, N8 and N16 .50 respectively. It does not account for earlier cuts under a genuinely reduced cap. This supports continuing the score investigation while reserving the deployment claim for a measured comparison.

## D2 (direction)
- next: Finish step 294 round 2 on its frozen rule and open no further price variant near X; run X against its own end widths from the first token (Z) on the counters at .50 and .60, and in parallel price the 9B with the frozen procedure and run X, Z, PM-KVQ on a plain 8-bit state and PM-KVQ on GGA+PW 5 bit there
- why: Answers have no room for a better order (step 257) and a 13 % KL gain gave +1.0 points (steps 288, 289); X equals the uncut model on the counters at .60; what is unproven is that gradual lowering beats the static end plan in content (X - Z +3.5 to +4.8 on reach-scored items, intervals touching 0) and that the procedure holds on a second model
- evidence: room257.txt +1.5/+3.2/-3.2; r3741 .87 [.85,.89] then r3752 +1.0 [-4.5,6.2]; r3775 same queue 99 %; r3803 best .984 [.928,1.030], predictor .65/.67 vs gradient .96/.74; counters X 70.6 = nothing cut 70.6 (r3570-r3593); Z rows r2980, r3018, r3020; r3759 X's end plan keeps .18; 9B gate r2087; score_history.md A2 +8.2, E32 +5.0, HG7 +3.5 for static plans
- test: Z vs X on file, counters .50 and .60, 100 texts, grade269b.py as frozen; cost: about 1 GPU-h for Z; 9B pricing about 1.6 GPU-h plus arms, my estimate under 10 GPU-h in all
- decide: if X - Z is at least 3 points of right lines with the interval above 0 then carry X, Z and the rivals to the 9B and fresh items and claim the criterion with its evidence of local optimality; otherwise treat timing as worth nothing beyond the final plan and test the A2 / E32 state rankings as the chooser of that plan on the counters

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1230-0945 (blind reviewer: claude)

#### Recommendation

**Let round 2 of step 294 (r3811–r3818) finish on its frozen rule, then stop buying price variants near X. Spend the next six hours on what the dynamic queue is worth in content, and on whether the frozen procedure transfers to the 9B.**

Three days of records agree that the score is not where the room is.

- **Answers have almost no room for a better order.** Step 257 put the room at +1.5 / +3.2 / −3.2 points at N4 / N8 / N16 .50 and +1.0 / +1.5 / −1.2 at .60, no interval above 0 (log 12-29 11:56, `room257.txt`).
- **A real KL gain did not reach answers.** Step 288 gave the early queue P 13 % less KL than X at N4 .50 (.87 [.85, .89]). Step 289 then gave P +1.0 [−4.5, 6.2] points (log 04:00, 04:56).
- **X's price is already nearly right where it is used.** Summed over a real queue the forecast is within about 5 % of measured (log 08:02). Prices retaken at the reached plan give the same queue, 99 % of bytes and 95 % of state bytes (step 293, log 07:57).
- **The measured-pick loop found nothing.** None of 42 real queues is 3 % below X; the best is .984 [.928, 1.030]. The learned predictor orders unseen queues worse than the gradient price alone (.65/.67 against .96/.74; log 09:37).
- **On the content instrument X is at its ceiling at .60.** Counters: X 70.6, nothing cut 70.6 (RESEARCH.md table, r3570–r3593).

So the 3 % KL bar of step 294 can be passed or failed without moving any number the user's goal is judged by. That is the honest answer to the user's 05:45 question, and it is a positive finding: X's queue is a measured stationary point under every test tried.

What remains unproven is the goal's own wording, "dynamically", and "one model":

- **Goal (a), against the best static plan, is the weakest claim on file.** X against its own end widths applied at once (arm Z) is +3.5 / +4.0 / +4.8 at N4 / N8 / N16 .50, each interval touching 0 (RESEARCH.md rows r2980, r3018, r3020). Those items score reach, and Z has the same reach.
- **I found no record of Z on the counters.** That is the one task on file where content, not ending, is graded.
- **Nothing has run on the 9B** since its exact gate passed (r2087). Pricing now costs about 1.6 GPU-h with `price271f.py` (last.md, D3).

#### The cheapest decisive test

1. **Z on the counters at .50 and .60**, 100 texts, graded by `grade269b.py` as frozen, against X on file. Z is X's final widths from the first token, with the same cap, codec and KV. Cost is about 0.45 GPU-h an arm (r3584 timing), so about 1 GPU-h.
2. **In parallel, the 9B**: price with the frozen procedure, then X, Z, PM-KVQ on a plain 8-bit state, and PM-KVQ on GGA+PW mean 5 bit, at N4 .50 and .60 plus the counters. Nothing in step 1 blocks it; eight cards are available.

| Outcome of step 1 | Meaning | Next |
|---|---|---|
| X − Z at least 3 points of right lines, interval above 0 | Gradual lowering pays in content; goal (a) is shown where reach cannot explain it | Carry X, Z and the rivals to the 9B and to fresh items; the claim is the criterion plus the evidence that it is locally optimal |
| X level with Z | Timing adds nothing beyond the final plan; the problem is a static allocation plus reach | Move the score question to the choice of the final plan, where three label-free prices already beat GGA+PW's price for static plans (below) |

#### Against continuing, and the strongest alternative

- **Continuing as is** means round 2, then, if a slope passes, a 3 % check on texts 16–32. Finishing round 2 is right: the user asked for the loop, it costs 3.5 GPU-h, and it ends by rule. Opening a third round or another price form is not, for the reasons above.
- **Kept key rows (arm M)** is the only lever that moved answers: +7.2 [4.8, 10.0] at N4 .50 and +4.5 [2.5, 6.8] at N8 .50 (r3757–r3761). It is reach by published row cuts, and the user called it pruning at 05:43. It waits on their word on the menu; no further work is right.
- **Strongest alternative nobody has measured: a different state price inside the joint queue.** `score_history.md` (log 05:53) records three label-free prices that beat GGA+PW's price for static 7 MB plans:
  - loss of old content (A2): +8.2 [5.5, 11.0];
  - deployed-error gradient with equal window weights (E32): +5.0 [2.3, 7.6];
  - group JSD with KV at 3 bit (HG7): +3.5 [0.5, 6.5].

  The entry says none is in the present queue. Steps 293 and 294 then tested the retaken gradient and a fitted predictor instead. The cheapest observation is one arm on the counters at .50 with X's state ranking replaced by the A2 or E32 ranking, about 0.45 GPU-h. I rank it second because those wins were scored on items where right means ended, and each lost at a neighbouring budget (6 MB, 9 MB). If step 1 comes out level, it becomes first.

#### Progress

**Six hours (03:45 to 09:45).** The last review's chosen direction (D1 + D2: judge kept rows by answers, late-only policy) was run within two hours and answered.

- **Early queue P: dropped.** N4 .50 +1.0 [−4.5, 6.2]; counters +2.0 [−0.1, 3.9] (r3751–r3754).
- **Late arm L: void by a driver fault.** It sent 145 dear heads to 2 bit first (log 04:52). It was repaired as arm M within the hour.
- **Arm M: passes on answers twice, fails the content bar.** Its added text on the counters keeps .24 of the uncut model's right lines against a bar of .5 (r3756).
- **Step 292 (r3759): X's own end plan does not hold.** Held with no further cut, it keeps .18 of the uncut model's added right lines; right lines fall 33 → 17 → 8 → 4 % by 128-token block. This is the most informative result of the window: the plan every order ends in at .50 is not sustainable, and no price sees it because the text ends there.
- **Measured peak: charged.** X docked its extra 1.84 MiB a text keeps its .50 lead: +12.0, +9.8, +10.8 at N4, N8, N16 (log 04:56, saved answers, no GPU).
- **Score line, after the user's words at 05:40–05:47.** Rounds i7, i9, i10, a score history, a literature report and priors k89–k92 all landed in about three hours. Step 293 is dead by its rule. Step 294 test 0 failed, test 0b passed, and round 1 is null.
- **Arm N of step 293: no stored-up damage.** With no further cut after half the state is freed, KL a token stays flat at 2.7–3.2 m nats while X rises to 23.1 (r3763). X's later loss is made by its later cuts.

**Three days.** 12-27 built X. 12-28 gave the baseline table: X leads at .50 by reach and ties the fixed 5-bit state with PM-KVQ at .60. 12-29 exposed right = ended and built the counters. 12-30 closed order, exchange rate, repricing, and now the retaken and learned prices.

**What the last direction's test left open.** Whether a menu floor below 2 bit belongs in the method is the user's decision. The content collapse at X's end is unexplained: partner p140 notes that error gathered from earlier cuts is not excluded.

**Root cause of the stall.** The problem as measured is too small for the idea being sought. At .50 every order ends in the same all-floor plan at the same token. At .60 X equals the uncut model on content. The search for a better price runs between those two walls.

#### Records missed, work bought twice, GPU time

- **One cause covers the largest spend.** A KL gate was frozen without the answer-level room beside it. Step 289's result (13 % KL, no answers) was on file at 04:56. Steps 293 and 294 froze 3 % KL bars at 06:00 and 07:29 and used about 8 GPU-h (r3762–r3810). The warning was noted twice (log 07:29, and the k90 decision at 06:52) but not applied to the bar. The work was owed to the user, so it was not waste, but its bar could not change the method. One change ends it: each open-decision row in `plan.md` carries the answer room from step 257 or the counters ceiling, and a KL gate smaller than the gain that last failed to reach answers is not opened.
- **Cards 3–7 stood free with ready work unstarted.** They were kept "on purpose" from 05:49 to 06:55 and again around 08:15–08:54, roughly 5 card-hours. `gpu_use.txt` shows the cards that were held worked well (70 % mean utilization, 1 % idle). The 9B pricing and the Z arm were ready and independent. The last review named the same pattern at 22:23 and 02:17. One change ends it: when a design round is out, the plan names one independent run to start.
- **Smaller.** Step 293's X arm subtracted a KV price twice (p141), caught the same hour. Round 1's held-plan cost was misjudged at 8 minutes a text against 30, and r3791–r3794 were stopped. Fitted prices were closed on 12-29 by a "no third fit" rule and reopened on the user's word.

#### Uncertainties

- "None of 19 directions passes Holm" on 16 texts is weak evidence of a stationary point. It bounds broad directions, not single units.
- Z on the counters may exist under a name I did not find. I searched the notebook, not every result file.
- The counters are one own task, one sample a text, one model. A published content task is still owed: countdown and belief tracking failed the reference gate (log lines 5747–5748). [LongProc](https://arxiv.org/abs/2501.05414) lists four more tasks (HTML to TSV, pseudocode to code, path traversal, travel planning); I read only its abstract and did not check their input lengths against the long-input deferral.
- The 9B cost per arm is my estimate from 4B timings.
- I ran no code and wrote nothing.



Sources:
- [LongProc: Benchmarking Long-Context Language Models on Long Procedural Generation (arXiv 2501.05414)](https://arxiv.org/abs/2501.05414)

## D3 (direction)
- next: Finish Step 294 Round 2 (r3811-r3818) under its frozen gate; if no direction yields >=3% held-back KL gain, close fixed-menu head-level re-scoring, report the stationary-point evidence to the user, and pivot to Qwen3.5-9B transfer (price271f.py + N4 .50) and closing X's +1.2-1.84 MiB/slot measured-peak gap.
- why: Six independent lines (Steps 271b, 273, 274A, 275, 293, 294 R1) show X's gradient queue is already within ~2-5% KL of the fixed {8..2}x{4..2} head-level ceiling and pre-wall damage has <=~1.5-3 pp accuracy room (Step 257). Continuing fixed-menu KL search cannot move D1, whereas 9B transfer and peak-parity directly close unmet Charter D1 deliverables.
- evidence: E-0194/log.md (Step 293 r3775-r3781: 99% byte overlap, 8.7-9.0 vs 9.2 nats; Step 294 r3787-r3790: ~24% unit scatter; r3803-r3810: best .984 [.928,1.030], gradient ranks unseen queues .96/.74 vs predictor .65/.67); room257.txt (+1.5 [-4.2,7.2] pre-wall); r3699-r3704 & p137.md (X 14.62 GiB, +1.84 MiB/slot over G); r2087 (9B exact gate pass).
- test: Read r3811-r3818 via slope294.py (if any Holm pass, confirm the 1 combined step on texts 16-32, >=3% KL gate -> counters .50 & N4 .50 answers). On close: run 9B 32-text pricing (price271f.py) + N4 .50 answers for X vs PM-KVQ+8b (N) and PM-KVQ+GGA+PW 5b (H), and verify X at equal measured peak (removing or charging the +1.84 MiB/slot overhead).; cost: Round 2 already running (~0.5h wall); ~0.5 GPU-h if 1 confirmation step passes; ~4-5 GPU-h for 9B pricing (~1.6h) + 9B N4 .50 3-arm screen + peak-parity check.
- decide: if Round 2's combined step beats X by >=3% KL on texts 16-32 and wins on counters .50 / N4 .50 answers then adopt that reweighted queue before 9B; otherwise close fixed-menu head-level re-scoring, run 9B transfer + equal-peak verification for X, and ask the user whether to finish D1 on X or widen the head-level menu below 2 bit (where arm M replicated +7.2 / +4.5 pp).

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let Step 294 Round 2 ([r3811–r3818](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/jobs.jsonl), ETA ~10:12) finish and enforce its frozen gate. If no direction passes Holm—or the single combined step fails to beat `X` by ≥ 3% KL on calibration texts 16–32—formally close head-level re-scoring on the fixed `{8..2}-bit state × {4..2}-bit KV` menu, report the stationary-point evidence to the user, and pivot the next ~5 hours to closing Charter D1 on `X`: Qwen3.5-9B transfer (`price271f.py` + `N4 .50`) and eliminating `X`'s remaining `+1.2–1.84 MiB/slot` measured-peak gap.**

#### Why this is the best way forward

Over the last three days, six independent lines of attack on the fixed head-level menu (`state {8,6,4,3,2}-bit × KV {4,3,2}-bit`, no token positions) have converged on the same conclusion: **`X`'s first-order squared-gradient queue is already at (or within ~2–3% KL of) the head-level optimum of this menu.**

- **Pre-wall KL has almost no accuracy room left:** In Step 257 (`room257.txt`), every `N4 .50` miss was a full-memory stop, and removing almost all pre-wall compression damage (`X .80` truncated to `X .50`'s reach) was worth only `+1.5 [-4.2, +7.2]` points. Every fixed-menu head-level order hits the exact same memory wall (`4,563` tokens at `N4 .50`, `6,285` on `counters .50`).
- **X's gradient price is already near-exact on real gradual queues:** Step 293 ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6097-L6110)) showed that X's exact-base gradient predicts the real gradual KL increment from half-freed (`a_mid`) to three-quarters-freed within ~5% (`8.7–9.0` forecast vs `9.2` measured nats/text). Re-taking gradients at `a_mid` freed 99% the same bytes (`94–95%` on state alone, `< 3%` forecast gain), and the signed first-order KL-to-teacher term was mostly codec path noise (`r = .13–.48` across text halves).
- **The predictor loop confirmed the ceiling:** On 175 held-still plans (`r3787–r3790`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6137)), unit prices scattered around X's gradient by only ~24% (`t1=.18, t2=.15`, capping single-head re-ranking gains at ~2% KL). In Round 1 on real gradual queues (`r3803–r3810`, 42 queues), none beat `X` by 3% (best `.984 [.928, 1.030]`), all 38 posterior draws lost (`1.05–1.26× X`), and the learned predictor ranked unseen queues near `X` worse (`.65/.67` with ages, `.41/.67` without) than `X`'s gradient alone (`.96/.74`).

If Round 2 (`r3811–r3818`, 19 broad directions of `X`'s price table stepped `±1`) confirms `X` is a measured stationary point, that directly and rigorously answers the user's 05:45–05:47 questions ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L454-L456)): nothing has beaten `X`'s gradient score not because JSD or a predictor loop was overlooked, but because the fixed head-level menu is saturated.

#### Comparison with continuing and with the strongest alternative

- **Versus continuing fixed-menu score search:** Continuing to invent another head-level KL/JSD surrogate after Round 2 spends GPU hours chasing a ≤ 2–3% KL delta that Step 257 shows cannot move benchmark accuracy. Meanwhile, Charter D1 ([CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/CHARTER.md#L12-L16), [RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md#L66)) remains unmet on three concrete fronts: **only one model (4B)**, **development items only**, and **`X`'s `+1.2–1.84 MiB/slot` measured-peak excess** (and `2.2×` slowdown, `6.4` vs `14.1` steps/s, [plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L3)). Moving to Qwen3.5-9B (`r2087` exact gate already passed; 32-text pricing takes ~1.6 GPU-h with `price271f.py`) and closing the measured-peak gap advances D1 immediately and checks whether `X`'s joint criterion holds when state-to-KV proportions change. *(Note: do not re-ask the user about token-position allocation, per their 12-29 23:41 instruction.)*
- **Strongest unmeasured alternative — KV-head channel/rank pruning (ThinK / KV-COBRA style) inside `X`'s queue:** State key-row pruning buys a fixed constant (~590 tokens, shrinking from `+13%` at N4 to `+3%` at N16), whereas KV is >80% of runtime memory at long outputs. Dropping low-energy channels per KV head (still head-level, no token positions) is the **only** head-level lever whose byte savings scale linearly with length `T`—potentially addressing `N16` and the `+135` late KV recall errors on counters.
  - *Cheapest observation that could change this recommendation (~0.5–1.0 GPU-h):* A zero-GPU ledger check of tokens gained at N4/N8/N16 when cheap KV heads keep 96/128 K channels, followed by one 1-cut direct KL screen on 16–20 texts (as in Step 286) comparing 3-bit KV × 96 channels (equal bytes to 2-bit full KV) and 2-bit KV × 96 channels against full 2-bit KV. It is **not** worth launching before user sign-off because it widens the `{4,3,2}` KV menu and the user expressed skepticism at 05:43 that pruning counts as the core score/search contribution.

---

#### Progress

#### Last six hours (03:45 → 09:45 Dec 30; 26.07 GPU-h finished across 70 runs + 8 running)

1. **Last review's chosen direction (`D1 + D2`: test kept key rows in answers, especially late-only after `X`'s menu runs out) — executed and resolved:**
   - **Step 288 (`r3741–r3748`):** Early queue `P` with direct row prices passed the KL gate (`0.87 [.85, .89]` at N4 .50, `0.98` at N4 .60, `1.03 / 1.04` at N8 .50/.60).
   - **Steps 289–290 (`r3749–r3761`):** Early queue `P` failed N4 .50 answers (`65.2` vs `X 64.2`, `+1.0 [-4.5, 6.2]`; dropped) and was open on `counters .50` (`65.3` vs `63.3`, `+2.0 [-0.1, 3.9]`). First late arm `L` failed (`+1.0`) due to a bug in `late.py`. Repaired late arm `M` (`X` unchanged to its end, then one queue over widths + rows) **passed and replicated**: N4 .50 **`71.5` vs `X 64.2` (`+7.2 [4.8, 10.0]`, +29/400)** and N8 .50 **`62.8` vs `X 58.2` (`+4.5 [2.5, 6.8]`, +18/400)**, keeping 100% of `X`'s finished right answers.
   - **Step 292 (`r3759`):** `M`'s added 512 tokens on `counters .50` kept only `.24 [.19, .29]` of uncut right lines (failing the `.5` content bar), but holding `X` past its cap with **no further cuts** collapsed even worse to `.18 [.14, .22]` (`33 → 17 → 8 → 4 → 3 → 1%`), whereas `P` (which avoided pushing 623 heads to 2 bit) held `.77 [.67, .87]` (`34–39%` flat). Thus `X`'s terminal 2-bit state—not row cuts—caused the collapse.
   - **What it left open / never tested:** On the user's 05:43 word ("feels like just pruning"), kept rows were rightly set aside as a contribution before building a packed variable-row store or running matched-menu rivals (`GGA+PW + 2612.12939 rows + PM-KVQ`); it remains only a menu-expansion option for the user.
2. **Equal-peak docking check (04:56, CPU):** Charging `X` its `+1.84 MiB/slot` measured-peak excess (docking its last 384 tokens on saved `.50` answers) keeps its lead over the best rival at `+12.0 [5.5, 18.3]` (N4), `+9.8 [5.0, 14.8]` (N8), and `+10.8 [5.8, 15.5]` (N16)—though earlier cut timing under a lower cap is not yet measured.
3. **Score history, literature, and Steps 293–294 (05:45 → 09:45):**
   - Compiled [score_history.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/score_history.md) (31 past score attempts) and [score_literature.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/score_literature.md), followed by blind idea rounds `i7–i10`.
   - **Step 293 (`r3762–r3781`):** Closed reached-plan re-pricing (DEAD: 99% byte overlap, `< 3%` forecast gain, noisy signed first-order term) and proved via arm `N` (`r3763–r3770`) that KL/tok stays flat (`2.7–3.2` m-nats/tok) if cuts stop at `a_mid`.
   - **Step 294 (`r3782–r3818`):** Test 0 failed (`1.33×` real KL); Test 0b passed with cut ages (`.974` X, `1.008` N), though [p143.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p143.md) corrected the claim that ages rescued the ranking within reach (`1.046` age-free vs `1.120` real). Round 1 on real gradual queues (`r3803–r3810`) found no queue ≥ 3% below `X` and showed the learned predictor ordered queues worse than `X`'s gradient. Round 2 (`r3811–r3818`, direct search along 19 directions) is running.

#### Three-day arc and root cause where the work stalled

- **Dec 27–28:** Built `X` (single greedy queue over 768 state heads + 64 KV head-roles) and established `+11.5 to +16.5 pp` leads at `.50` over all published baselines, while tying `GGA+PW 5-bit + PM-KVQ` at `.60`.
- **Dec 29:** Exposed `right ≈ ended` and the forgetting confound, built the `counters` content benchmark (`X +11.1 / +7.7 pp`), and closed exchange-rate scaling (Step 273), late KV subsets (Step 274A), and KV-base repricing (Step 275).
- **Dec 30:** Brought measured peak to within `+1.2–1.84 MiB/slot` (Step 276d), showed late key-row pruning buys `+7.2 / +4.5 pp` of reach (Step 289 `M`), and closed state reached-plan repricing (Step 293) and the Round 1 predictor (Step 294).
- **Root cause of the stall:** **The problem inside the current constraints is saturated.** Once token positions and sub-2-bit pruning are excluded, the remaining space—re-ordering cuts within `{8..2}-bit state × {4..2}-bit KV`—has almost no unexploited room left above `X`, so each new score/surrogate cycle burns hours rediscovering that `X` is already near-optimal on this menu.

---

#### GPU Time Lost, Work Bought Twice, and One Fix

About **7.7 GPU-h (~30% of the window's 26.07 finished GPU-h)** was lost to two failures with a single root cause: **launching full multi-GPU fan-outs before a cheap prerequisite check had passed.**

1. **Faulty arm `L` (`r3749, r3750, r3753, r3755`: 2.69 GPU-h):** `late.py` forced 145 high-price heads (still at 3–6 bit at `X`'s end) down to 2 bit before touching cheap key rows, spiking the forecast price from `46 → 460` m-nats/tok and ruining all four answer runs (including Step 291's permuted-head control). A 1-second CPU check (`why290.py`) caught it immediately afterward.
2. **Premature Round 1 on held-still plans (`r3787–r3794`: 4.97 GPU-h):** Launched at 07:58—8 minutes after Test 0 (`r3783–r3786`, 07:50) and 17 minutes before Test 0 failed (`1.33×` real KL, 08:15)—without checking per-plan runtime (`10 s/plan` vs assumed near-free). Four runs were killed (`0.98 GPU-h`) and four downgraded to a side note (`3.97 GPU-h`), requiring a full rerun on real gradual queues (`r3803–r3810`, `2.23 GPU-h`).
   - *Smaller items:* `mk293.py` double-subtracted `4→3` KV prices on arm `X` (`r3763–r3770`, caught by `p141`; arm `N` stayed valid), and `p143` caught a 127-token truncation (14.3% of X's KL) in `fit294.py` before Round 2. `gpu_use.txt` reports 70% mean utilization (1% idle, 21% slow) across 14.0 observed card-hours over 24h; keeping 5 cards free for 45 min (05:49–06:34) during the `i7/i9` design pause was reasonable.

**One change that ends both:** Add a pre-launch gate in `send.sh` / schedule-makers (`mk*.py`) that (a) blocks launching a downstream stage while its prerequisite gate job (`test 0`, smoke) is still running, and (b) asserts basic schedule sanity on CPU (no marginal price-per-byte spike above the cheapest available action; exact match to saved `X` when `X` is included as a control).

---

#### Material Uncertainties

- **Step 294 Round 2 (`r3811–r3818`) is still running:** One of the 19 macro-directions (e.g., `s2` / `s3` or `KvsV`) could still pass Holm and beat `X` by ≥ 3% KL on texts 16–32, in which case that single combined step should be tested in natural-generation answers before closing fixed-menu re-scoring.
- **9B transfer is untested:** `X`'s state-vs-KV dynamics and measured-peak gap have only been measured on Qwen3.5-4B; 9B could expose a larger or smaller state-allocation gap.
- **Docked-peak check is approximate:** Docking `X`'s last 384 tokens on saved `.50` answers does not capture earlier cut timing under a truly `1.84 MiB/slot`-lower cap.


## The researcher's choice
{"review": "process/review/1230-0945", "time": "2026-12-30 09:51", "chosen": "D1 D2", "why": "Round 2 finishes on its rule (all three). D1's free part (text by queue matrix: room if each text had its own queue, and whether it repeats) answers whether averaging over texts hides the gain; no GPU. D2's X against its own end plan on the counters tests goal (a) where content, not reach, is graded, and is running beside. No further price variant near X after round 2. 9B (D2, D3) comes next with the unchanged method, once round 2 is read. A2 / E32 rankings in the joint queue stay second.", "test": "slope294.py ld by Holm; per-text choice cross-fitted on halves of the time blocks and of the texts; X - F right lines on the counters >= 3 points, interval above 0", "blockers": {"B1": "Checked: true. The reference row gets one K head to 3 bit in its last block. slope294.py now ends every window at that cut; round 1 rescored (quarter mix .974 [.915, 1.021], none below .97): verdict unchanged; round 2 is read with the clean window, the full one beside it. New specs will leave the reference uncut inside the window."}}
