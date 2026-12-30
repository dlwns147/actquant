## Recommendation

**Use the 39 queues already running to test whether the best allocation differs predictably between requests.** Finish the planned direct search, then use its measurements to decide whether the next predictor should learn **which queue fits the current request**.

The strongest evidence for this direction arrived this morning. The same quarter-mix queue costs **1.048 times X’s KL on one half of the calibration texts and 0.925 on the other**. Its pooled result, 0.984, hides that difference. Meanwhile, all 38 random price perturbations lose on average, and the learned global predictor ranks nearby queues worse than X’s existing gradient price (`experiments/E-0194/partner/p143.md`, `log.md` 09:32–09:38, r3803–r3810).

That difference could be sampling noise. Establish whether it is repeatable before building another scoring method. The running experiment provides the cheapest opportunity to do so.

### The decisive experiment

1. **Measure the available improvement on the CPU.** From r3811–r3818, retain the matrix of KL by text and queue. Compare X, the best single queue, and the best queue separately for each text. Use identical clean-reference windows. Report the distribution of paired gains and the fraction of texts preferring each direction. The last comparison is an optimistic bound within these 39 queues.
2. **Test whether the improvement is predictable.** Split by request. On training requests, fit a small regularized predictor of each queue’s excess KL over X from quantities available before the first cut, such as per-head state energy, quantization residuals at candidate widths and K/V scale dispersion. Start with the broad state-versus-KV and width directions already measured. Compare against the best constant choice selected on the same training fold and a shuffled-feature control. Keep X as an available choice.
3. **Validate one frozen selector.** If there is meaningful room and the held-out selection improves on the constant choice, run the selected queue, X and the strongest global challenger on fresh texts. Require at least 3% less aggregate KL with a paired interval excluding zero before expanding. Then measure counter accuracy at .50 and .60, natural MATH and ZebraLogic answers, and equal measured peak memory. Keep PM-KVQ on GGA+PW 4, 5 and 6 bit beside X.

The 16 current calibration requests are all mathematics (`E-0191/specs/q179c50V_h285_ld_*.json`). They can identify a reason to proceed, but cannot establish generalization across tasks. The selector must use pre-cut information only, with no answer labels, generated future tokens, termination objective, token allocation or pruning. This stays inside the user's latest directions (`process/goal_sources.md`, 12-29 15:1x–23:41 and 12-30 05:43–05:47).

The conceptual change is small enough to test quickly. X estimates the average damage of each head. A conditional predictor asks whether the **relative damage of two feasible allocations changes with the state actually being compressed**. The published [Ada-KV](https://arxiv.org/abs/2407.11550) provides precedent for heterogeneous attention-head budgets. Its eviction mechanism is outside the present scope, and it supplies no evidence that this proposed joint recurrent-state selector will work.

## What changed in six hours

The previous review's chosen direction produced a real improvement in reach, along with a useful demonstration of why reach alone is insufficient.

| Experiment | Finding | Consequence |
|---|---|---|
| Step 288, r3741–r3748 | Early row pruning P/X KL was 0.87 at N4 .50, 0.98 at N4 .60, 1.03 and 1.04 at N8 | The apparent advantage was confined to one cell. |
| Step 289, r3751–r3752 | P rescued 68 N4 answers and lost 64 previously correct answers | A favorable aggregate KL and four additional correct answers provide weak evidence of a better allocation. |
| Corrected late policy M, r3757–r3758 and r3760–r3761 | N4 .50 gained 29/400 answers, +7.2 points [4.8, 10.0]. N8 gained 18/400, +4.5 [2.5, 6.8]. All previously correct answers survived. | The last review correctly identified the value of extending X after its menu is exhausted. |
| Steps 290–292, r3756 and r3759 | M recovered only .24 [.19, .29] of the uncut model’s additional correct counter lines. Holding X’s final allocation without further cuts recovered .18 [.14, .22]. Early P recovered .77 [.67, .87]. | The late collapse was already largely determined by X’s preceding allocation. Extra capacity alone cannot repair it. |

Sources are `experiments/E-0194/log.md` 04:00–06:52, `code/mk289.py`, `facts292.md` and `code/why290.py`.

M is worth retaining as a measured capacity extension. Its row savings remain ledger estimates with masked rows, and the user questioned pruning as the main research direction at 05:43. Further row-menu development should wait. The important unresolved finding is the separation between P’s much better retained counter content and its disappointing natural-answer result.

### The score investigation made genuine progress

The researcher followed the 05:47 request to revisit earlier work. `score_history.md` recovered 31 comparisons, including the static 7 MB group-JSD result HG7 over DB7 of +3.5 [0.5, 6.5] in E-0190 r65. This corrected the earlier blanket statement that JSD always lost in answers. `score_literature.md`, ideas i7–i10 and prior checks k89–k92 also supplied relevant alternatives before the present experiments.

Three new results narrow the search considerably.

- **Repricing at the allocation already reached changed little.** Step 293 recovered 99% of X’s freed bytes in the same units, 95% for state alone. The signed first-order component reproduced poorly across halves of the calibration texts, .13–.48. The 99% figure exaggerates agreement because even shuffled prices overlap by .933. The new queue was never replayed, so its actual gain remains unknown (r3775–r3781, `log.md` 07:57).
- **The age explanation weakened.** After correcting the horizon, measured learned-queue N/X was 1.120, reconstructed with ages 1.137 and without ages 1.046. Both rank X first. The original apparent reversal came from integrating beyond reachable tokens (`partner/p143.md`, `log.md` 09:32). The correction was appropriate.
- **The first whole-queue predictor failed its selection test.** Near X, held-out ranking correlations were .65/.67 with ages and .41/.67 without, against .96/.74 for X’s original price. The best of 42 alternatives was .984 [.928, 1.030]. The 19-direction direct search started at 09:42 and had no result at this review’s cutoff (`code/fit294c.py`, `code/pr294d.py`, r3803–r3818).

This tests a useful version of the proposed predictor. It does **not** settle the user's broader ActQuant question. The current fit still represents a whole queue through additive unit prices, and the first failed ranking gate switched to direct search before a repeated measure–refit cycle on successful proposals.

## Why progress has stalled over three days

The project has established that allocation matters. The remaining difficulty is identifying a decision that improves on a strong allocation.

On December 27–28, the progressive joint method established large advantages over fixed-state PM-KVQ at tight caps. With the corrected X and no added forgetting, N8 .50 gained 23.5 points over plain PM-KVQ, and N16 gained 13.0 (`RESEARCH.md`, r3018–r3019 and corresponding N16 comparison). Much of the advantage came from reach. The improved fixed-state rivals narrowed it considerably.

On December 29, the project learned why shortening generation was a misleading objective. The apparent gains from added forgetting carried a **21.2-point counter loss** on an 8-bit state, and a prompt-dependent choice of fixed widths beat the proposed rising-width rule by nine points at N16 .50 (r3572, r3471–r3472, `oracle248.txt`). The latter is evidence of heterogeneity in a different intervention. It does not establish that X’s best head allocation varies predictably.

The counters introduced a more informative test. At the settled .50 and .60 caps, X scored 63.3 and 70.6 against 52.2 and 62.9 for the strongest tested PM-KVQ plus GGA+PW rival (r3594). Shuffling state heads caused large losses. Uniformly changing KV prices, reweighting by old-content demand and repricing KV on lowered KV bases produced no convincing advance (steps 271–275).

The persistent weakness is that **most score experiments average over requests before asking whether the same choice is appropriate for each one**. Step 235’s .905 whole-plan KL correlation came from eight unseen head sets on puzzles. It established that large differences can be ranked. It never established the resolution needed to choose among nearly equivalent gradual queues (`score_history.md`, row 28). The current predictor likewise averages block losses within panels. The project has now measured enough competing trajectories to check the assumption directly.

The panel disagreement identified by p143 was used to correct validation. Its possible implication for the allocation itself remains untested. That is the most consequential opportunity I found in the existing record.

## Comparison with continuing the current course

**Finish round two.** Its paired perturbations are a sensible way to find broad errors in X’s price table. If a global queue earns the frozen improvement on fresh texts, take it forward as the new constant baseline. A failure to reject all 19 slopes only establishes insufficient evidence along those finite perturbations. It cannot establish that X is stationary, particularly with 16 texts and a discrete greedy queue.

The strongest other unmeasured alternative is **global schedule optimization at X’s existing prices**. `code/loop294.py` repeatedly takes the cheapest current damage per freed byte. A KV cut also lowers future memory growth, whereas a state cut frees a fixed amount. Current marginal cost alone need not minimize cumulative damage under every subsequent cap.

The cheapest observation is a CPU lower bound. At each successive memory constraint, solve the relaxed minimum additive damage over feasible widths independently, allowing earlier decisions to be undone for this bound only. Sum the minima with their actual durations and compare with X’s predicted cumulative damage. If even this optimistic bound saves under 3%, close the search-only question for that price. If it saves materially more, construct a feasible monotone schedule and replay it. This is a strong fallback if per-request differences prove unpredictable. I would prioritize the conditional test because the existing panel discrepancy supplies a measured reason to investigate it.

## Resource use and corrections

- **The faulty first late cut cost 2.69 GPU-hours.** r3749, r3750, r3753 and r3755 consumed .719, .727, .605 and .640 GPU-hours respectively (`jobs.jsonl`). `late.py` first drove all 145 remaining higher-width heads to two bits. The predicted cost jumped from 46 to 460 millinats per token although row cuts could free the same bytes for about two. M corrected the policy. Add a CPU assertion and print the first transition beyond X’s endpoint, including its competing actions and total predicted damage, before launching the natural-answer and permutation runs.
- **Another .98 GPU-hours went into the four held-plan runs subsequently stopped**, r3791–r3794 (`jobs.jsonl`, `log.md` 08:59). The first eight texts already supported the decision. Make held-plan measurements sequential by panel when their purpose is an early screen, particularly once real gradual replay is available.
- `gpu_use.txt` covers 14.0 observed card-hours at 70% mean utilization, with 1% idle and 21% slow. It missed 270 E-0194 runs. There is insufficient coverage to attribute additional hours to idle cards or inefficient kernels.

One measurement issue still affects the running decision. The step-294 generator inserts a real K-head cut in the nominally uncut reference’s final block. For example, `info294_ld.json` records n011’s prompt length as 57 and output length as 4,480, while the actual `q179c50V_h285_ld_0.json` reference converts K0 at absolute position 4,480. Its last approximately 57 generated positions therefore have a changed reference. `slope294.py` sums through the end. The same issue was recognized in step 285, whose reader provided a clean-reference calculation. The corrected step-294 horizon still needs that protection. The existing outputs can be rescored before any rerun.

Finally, equal measured peak remains open. The 04:56 sensitivity calculation deducting 384 tokens leaves X ahead of the strongest fixed-state rivals by 12.0, 9.8 and 10.8 points at N4, N8 and N16 .50 respectively. It does not account for earlier cuts under a genuinely reduced cap. This supports continuing the score investigation while reserving the deployment claim for a measured comparison.

```review
direction: {next: "Finish the 19-direction search and use its full text-by-queue loss matrix to test whether pre-cut state and KV statistics predict a better allocation for each request.", why: "Global repricing and the first additive whole-queue predictor have found little improvement over X. The same candidate wins on one panel and loses on the other, and the project has never established how much of that variation is predictable before compression.", evidence: "E-0194 partner/p143.md quarter mix 1.048 versus .925, r3803-r3810 pooled .984 [.928,1.030], gradient ranking .96/.74 versus learned .65/.67, r3759 retained counter content .18 for held X versus .77 for P, r3811-r3818 running.", test: "Rescore clean common windows. Bound per-request room among the 39 queues, then compare a cross-fitted pre-cut selector with X, the training-fold best constant queue and shuffled features. Validate one frozen selector on fresh requests before counter and natural-answer tests.", cost: "No additional GPU cost for the loss matrix and optimistic bound. Estimate 1-3 GPU-hours for a small fresh paired replay if saved pre-cut features suffice, with feature collection extra if needed.", decide: "If predictable selection beats the best constant choice and saves at least 3% KL on fresh texts with a paired interval excluding zero, advance to .50/.60 content and measured-peak accuracy tests. Otherwise retain the best validated global queue and compute the relaxed schedule-optimization bound before further GPU search."}
blockers:
  - {claim: "The running round-two readout cannot measure KL against an unchanged teacher over its entire declared window.", evidence: "E-0194/code/mk294.py:21-25 inserts a K0 cut into reference R at the last block. E-0191/specs/q179c50V_h285_ld_0.json has that cut at 4480 for n011 with prompt length 57 and 4480 generated tokens. E-0194/code/slope294.py:3 sums through the end. E-0194/code/read285.py:2 documents the same issue.", fix: "Before deciding, truncate each paired sum at the reference's first cut using the actual prompt length and tab, and report the full-window sensitivity beside it. If the decision changes, rerun the contenders with a genuinely uncut reference. Make the shared reader enforce this boundary in future."}
```