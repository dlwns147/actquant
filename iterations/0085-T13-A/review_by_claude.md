# Blind analysis — E-0025 (thread T13: what limits fixed-cost joint compression search)

## Summary

E-0025 tested C-0096, the hypothesis that choosing a separate compression allocation for each task transfers a practical gain over choosing one shared allocation. I recomputed the experiment from its raw per-draw and per-cluster files, and every reported number matches. At the primary memory cap of 5.762 GiB, the per-task choices scored **3.0 percentage points (pp) below** the shared choice on the held-out half. The 95% interval was [−6.26, +0.26] pp. Its upper bound is below the preregistered +2 pp threshold, so the decision rule says **KILL**, and I agree that C-0096 is refuted for these locked choices. I am confident about the verdict. I am less sure *why* it failed: selection noise at 50 clusters per task explains the data at least as well as an absence of real task-specific structure, and this experiment cannot tell the two apart.

## 1. Preregistered rule and engine call

- **Design.** Each cap has a frozen pool of 20 band-uniform allocations from E-0022 (random full-budget W/KV/pruning configurations near the cap). Six fresh tasks were used: json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, icl_banking77 and icl_clinic150, with 100 question clusters each. A salted hash split each task's clusters into a 50-cluster selection half and a 50-cluster held-out half.
- **The two rules compared.** The "common" rule picks the single draw with the best six-task macro on the selection half. The "task-specific" rule picks, for each task separately, the best draw on that task's selection half.
- **Primary statistic.** At 5.762 GiB: the equal-weight six-task mean of held-out paired differences (task-specific minus common), with an approximate Welch 95% interval.
- **Win row:** lower bound ≥ +2 pp means support. **Kill row:** upper bound < +2 pp means refute. Anything else is HOLD.
- **Engine call** (`verdict.json`): **KILL** (kill_flag = 1 at heldout_5.762). My reading agrees.

## 2. What the raw data shows (recomputed)

I took the selection-half scores from `results/analysis/all_draws_task_scores.csv`, which holds every draw's per-task score on each half. From those I redid the selections and the held-out contrasts by hand.

**5.762 GiB (primary)**

| Task | Task-specific pick (selection → held-out score) | Common pick band_13 (held-out score) | Held-out difference |
|---|---|---|---|
| json_kv | band_13 (98 → 90; tied with band_15, broken by manifest order) | 90 | 0 |
| kilt_nq | band_09 (38 → 46) | 58 | −12 |
| kilt_triviaqa | band_02 (88 → 78) | 84 | −6 |
| kilt_hotpotqa | band_08 (46 → 36) | 34 | +2 |
| icl_banking77 | band_10 (82 → 88) | 90 | −2 |
| icl_clinic150 | band_09 (94 → 90) | 90 | 0 |
| **Six-task mean** | 74.33 on selection → **71.33** held-out | 70.33 on selection → **74.33** held-out | **−3.0 pp** |

- The per-task standard errors (0, 4.64, 4.44, 6.05, 2.00 and 4.04 pp) combine to a six-task SE of 1.65 pp. With the t-critical value of 1.97 (df ≈ 191), the interval is [−6.26, +0.26] pp, which reproduces `metrics.json` exactly.
- The selection-half gap was +4.0 pp and the held-out gap is −3.0 pp. That 7-point reversal is the signature of winner's-curse selection.
- **5.155 GiB (secondary):**
  - The common pick is band_05. Task-specific beats it by only +0.33 pp, interval [−3.44, +4.11]. The selection half had shown +8.0 pp.
  - Against the knapsack (knap7): task-specific −14.0 pp [−18.8, −9.2]; common −14.3 pp [−19.1, −9.6].
- **5.762 GiB against the knapsack (knap13):** task-specific −6.0 pp [−9.5, −2.5]; common −3.0 pp [−6.6, +0.6].
- **Sanity checks:**
  - The synthetic fixtures passed.
  - Clusters are disjoint across tasks, and every task has 100 clusters.
  - No arm has decode failures.
  - All draws are under the byte cap. The knapsack arms use slightly more memory than the draws: about 0.8% more at 5.762 GiB (6.187 GB vs about 6.134–6.151 GB).
- **Seeds/runs:** one frozen pool and one greedy run per allocation, so there is no estimate of variation between pools or between runs.

## 3. Decision rule applied as written

The upper bound is +0.26 pp, below +2 pp, so the kill row is met. **C-0096 is refuted** for the locked choices at 5.762 GiB. The point estimate is negative, and the interval is wider than the size planned in the prereg (half-width 3.26 pp vs 2.1 pp planned). The upper bound still clears the threshold by 1.7 pp.

## 4. Deviations and their impact

1. **The decoding check was redefined after the outputs were seen** (this is the main deviation).
   - The first version flagged any row whose generated first token differed from `top20_ids[0]`. That flagged 132 rows, which invalidated every comparison and made the outcome HOLD.
   - Every one of those rows is an exact bf16 logit tie in which the generated token has the maximum logit.
   - So the revised check ("the generated token has the maximum logit") is the correct definition of a greedy-decoding error, and the point estimates and intervals are unchanged.
   - I judge the impact on the conclusion as none. It still deserves a note because the change was made after unblinding.
2. The gold-hash definition, the exact salt concatenation and the failure taxonomy were all filled in by the executor where the prereg left them unspecified. None of them affects the selections or the contrasts.
3. The one-item command failed at first (rc 2) because the script did not exist yet. It was rerun after the script was written, which is procedural only.

The exec report and the raw data agree everywhere I checked.

## 5. Alternative explanations

- **Selection noise at n = 50 (strong; I cannot rule it out).**
  - Most clusters score 0 or 100, so per-task binomial noise at 50 clusters is about 6–7 pp for KILT tasks near 40–80% accuracy.
  - The spread between draws on kilt_nq and kilt_hotpotqa within a cap is about 12–26 pp on the selection half.
  - So per-task argmax picks are largely noise-driven. Only json_kv has a draw effect large and reliable enough to survive the split; at 5.155 GiB, band_05 scored 92 then 72, and band_18 scored 6 then 2.
  - The refutation therefore covers *this selection procedure at this sample size*. It does not cover the existence of task × allocation interaction.
- **Normal approximation with few discordant clusters (weak).** banking77 has one discordant cluster, and kilt_nq has 0 vs 6. A permutation or exact interval would change the bounds slightly. With 1.7 pp of margin, it would not move the upper bound to +2.
- **Pool quality (context, not a confound).** Both rules trail the knapsack, so even a perfect selection rule on this pool would compete poorly. This matches C-0105, the observation that even the per-task oracle over this pool loses to the knapsack.
- **Single pool and single run.** Another 20-draw pool could produce different picks, but the prereg scoped the claim to these locked choices.

## 6. Proposed status changes

- **C-0096 → refuted.** Evidence: `{"type":"experiment","ref":"E-0025"}`.
- **C-0094** (the open problem: whether the limiting factor is coverage, calibration repeatability or objective misordering) stays **open**. E-0025 makes "pick per task from a random pool" an unpromising route, but it does not settle which of the three limitations binds.

## 7. New observation (seed, not surprising beyond the thread)

On a 20-draw band-uniform pool scored on 50 clusters per task, the score differences between draws on the KILT and ICL tasks are about the size of binomial sampling noise. json_kv is the only task whose draw differences reproduce across disjoint halves. A plausible reading is that the knapsack's lead is driven mainly by structure the random pool lacks on retrieval-copy tasks, not by task-specific trade-offs. Support: reasoning from the observed per-half scores, with no formal reliability estimate yet.

## 8. Counter-proposal and next stage

**Counter-proposal (CPU only, about 0 GPU-h, a few minutes):**
- Estimate the task × allocation interaction variance directly from the existing 100-cluster rows, using the split-half reliability of each draw's per-task score after removing the draw's main effect.
- **What it settles:** a reliability near 0 for every task except json_kv would show that no practical per-task gain exists to transfer in this pool. Then the KILL reflects the pool, not the selection procedure, and the thread should move to coverage, i.e. proposal generation.
- **Kill row:** if reliability is non-trivial (e.g. ≥ 0.5 on at least two non-json_kv tasks), only a larger selection panel can say more about specialization.

**Recommended next stage:** P (proposal) for T13, aimed at candidate *generation/coverage* rather than per-task selection. The common pick trails the knapsack by 3 pp at 5.762 GiB, and even the per-task oracle loses (C-0105). No experiments are queued for this thread, so nothing needs cancelling.

```verdict
pass: true
claims:
  C-0096: refuted
  C-0094: open
issues:
  - issue: "The decoding check was redefined after outputs were seen (strict first-token check would have given HOLD on 132 rows); all flagged rows are exact bf16 logit ties where the generated token has the maximum logit, so the redefinition matches greedy decoding and leaves estimates unchanged, but it was a post-unblinding change."
    counter_proposal: "Record in the ledger that the decoding check for greedy outputs is 'generated token has maximal logit (ties allowed)', and pre-specify it in all future preregs that reuse E-0022/E-0023 outputs."
    severity: minor
  - issue: "The refutation of C-0096 covers per-task argmax selection on 50 clusters from one 20-draw pool; between-draw spreads on KILT and ICL tasks are comparable to binomial noise at n=50, so the result cannot distinguish 'no task-specific structure exists' from 'selection was too noisy to find it'."
    counter_proposal: "CPU-only check on the existing 100-cluster rows: estimate split-half reliability of each draw's per-task score after removing the draw main effect; near-zero reliability outside json_kv means the pool has no transferable specialization and T13 should move to proposal coverage."
    severity: minor
  - issue: "Intervals use a normal/Welch approximation on mostly binary cluster scores with few discordant clusters (e.g. banking77 has 1 discordant cluster)."
    counter_proposal: "Report a paired cluster permutation or bootstrap interval for the primary contrast alongside the Welch interval; with 1.7 pp of margin below the +2 pp threshold it is not expected to change the KILL."
    severity: minor
```