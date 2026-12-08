# S1 Diagnose — thread T07, C-0038 ("Small pool plus noise hides winners")

**Summary.** C-0038 is the hypothesis that at least 10% of uniformly sampled, memory-feasible Qwen3-8B 16K configurations score at or above the knapsack at 5.155 and 5.762 GiB. If true, the five archived J-selected arms lost only because there were too few of them. The direct test was costed at about 300 A100-h in the R15 round and never run; the graveyard records that decision as G-0091. That cost is far above the 64 GPU-h cap per experiment. So I propose three cheaper experiments, each of which separates C-0038 from its two rivals. Rival H2: the knapsack sits far in the tail (about 1% prevalence or less, as Codex forecast in R15). Rival H3: the knapsack's archived lead is mostly item-sampling noise. The top proposal is a 0-GPU-h variance decomposition of verdict outputs we already store. It can make C-0038 implausible, or keep it alive, before any benchmark GPU is spent. I am moderately confident it discriminates. Its main weakness is that the archived arms are J-selected, not uniform, so it constrains spread only indirectly. Proposal 2 fixes that with a small uniform pilot.

**Graveyard status.** G-0091 (the R15 archive witness test / tail extrapolation, not run for cost) has the revive condition "a new mechanism with a stated prediction that differs from this row on a named observation." C-0038 does name a mechanism that differs: pool size plus noise, rather than headroom. It predicts about 10% prevalence, where the R15 forecast was about 1%. But none of the proposals below re-runs the R15 design. P1 is a 0-GPU-h computation. P2 is a pilot capped under 64 GPU-h that estimates where the knapsack sits in the uniform distribution, not a witness count. P3 re-measures the noise half on fresh items. The nearest previous attempt for all three is R15 (G-0091). P3 is also close to C-0036, which asks on the archived items whether the six-task subset reproduces the eight-family contrast.

**Competing hypotheses used in the tables**
- **H1 (C-0038):** winners are common (at least 10% of uniform draws reach the knapsack).
- **H2 (tail):** the knapsack is far in the tail of the uniform distribution (1% or less), so selection quality, not pool size, is what matters.
- **H3 (noise):** the knapsack's lead over s0le (our J search pick) at the targets, +0.87 and +1.06 macro points (paired 95% CIs [+0.11, +1.60] and [+0.38, +1.75]), is mostly item-sampling noise and shrinks toward 0 on fresh items.

---

## Proposal 1 (top): Signal-vs-noise decomposition of archived between-config spread (0 GPU-h, CPU only)

1. **Target:** C-0038, against H2 and H3.
2. **What is measured.** Use the stored per-item verdict outputs under `save/awq_table/*/m_helmet200_a100` and `m_lb16k_a100` for every knapsack-independent arm at all 10 budgets. Fit a random-effects model: item-level score = budget effect + config effect + item effect + residual, with items clustered by prompt hash (TREC repeats). This yields σ_true, the noise-free standard deviation of config scores within a budget, and σ_noise, the sampling SD of one config's macro score. Then compute the knapsack's standardized gap z = (knapsack − mean of independent arms) / σ_true at 5.155 and 5.762 GiB. Report it per task and per budget, as the directives require. A normal tail gives the implied uniform-draw prevalence P(score ≥ knapsack) = 1 − Φ(z). J-selected arms are probably better than uniform draws, so this value is optimistic, i.e. an upper bound for uniform sampling [INFER].
3. **Predictions:**

| Quantity | H1 (≥10%) | H2 (≤1%) | H3 (noise) |
|---|---|---|---|
| z at both targets | ≤ 1.28 | ≥ 2.3 | small, and the knapsack's lead is within 2·σ_noise·√2 |
| Implied prevalence (upper bound) | ≥ 10% | ≤ 1% | not interpretable; noise dominates |
| σ_true / σ_noise | ≥ 1 | any | < 1 |

4. **Smallest setup:** existing archived outputs only. The analysis script goes under `tests/rloop/` and runs through the CPU job command.
5. **Known-answer check:** score the same arm's outputs twice by splitting items into halves. The config effect must be identical across halves, and the variance attributed to configs must be close to 0 when arm labels are permuted within a budget. Also inject a synthetic +2-point config shift and recover it within its interval.
6. **Cost:** 0 GPU-h, about 1 CPU-hour.
7. **Ledger consequences.**
   - z ≥ 2.3 at both targets: C-0038 → `refuted-likely` (the bound is optimistic, so a low value is strong evidence). Its graveyard entry records z and the revive condition "a uniform pilot shows z < 1.28."
   - z ≤ 1.28: C-0038 stays alive and goes to S2 with Proposal 2 as the PoC.
   - σ_true < σ_noise: H3 gains weight and Proposal 3 runs next, which also bears on C-0036 (thread main) and on C-0033 (thread T05, seeds selecting distinct near-ties).

## Proposal 2: Uniform-sample pilot locating the knapsack in the uniform distribution (≤ 60 A100-h)

1. **Target:** C-0038 vs H2 directly. This is the first metric-free uniform sample ever verdict-scored (C-0004 records that none exists).
2. **What is measured.** Draw configurations uniformly from the joint W / KV / ThinK space, subject to memory ≤ b and memory ≥ b − 1 grid step. A lower bound tied to the grid step avoids a hand-tuned margin. Draw at 5.155 and 5.762 GiB, with seeds and the sampler frozen before scoring. Score each draw and the unchanged knapsack on a fresh six-task item set (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150) that is disjoint from any future final verdict items. Report the knapsack's rank and z within the sample, per task, with generated tokens and the answer-token logits.
3. **Predictions** (n draws per target):

| Outcome | H1 | H2 | H3 |
|---|---|---|---|
| Fraction of draws ≥ knapsack | ~10–20% | ~0 | high, because the knapsack is not special on fresh items |
| Knapsack z in the sample | ≤ 1.3 | ≥ 2.3 | ~0–1, and the knapsack ≈ s0le |

   With n = 6 per target, H1 still gives about a 47% chance of zero hits. The decisive readout is therefore z and its interval, not the hit count.
4. **Setup:** 6 draws + knapsack + s0le per target = 16 scored configs. The cost of a fresh six-task-only pass per config is unknown. The only number on record is about 4.4 A100-h per full row (R15: 105 A100-h for 24 rows). Cheapest check: a one-item timing smoke test per task. If one config costs more than 3.5 A100-h, cut to 4 draws per target and say that the z interval widens.
5. **Known-answer check:** rescore the knapsack on a 20-item slice of archived items and require it to match the stored outputs token for token. Also confirm that every draw's recomputed memory is ≤ b, using the same byte formula for every arm (this links to C-0037).
6. **Cost:** at most 56 A100-h, under the 64-h cap. It runs on A100 only, so comparisons stay on one GPU type.
7. **Ledger consequences.** z ≤ 1.3 at both targets supports C-0038 and sends it to S2, with the next question being a search method that samples more widely. z ≥ 2.3 refutes it. This also tells us whether the charter's kill condition in §8 ("a uniform sample shows no knapsack-beating config") is approaching.

## Proposal 3: Fresh-item re-measurement of the knapsack-minus-s0le gap (about 16–32 A100-h)

1. **Target:** H3, the "noise" half of C-0038's title. It is independent of whether winners exist.
2. **What is measured:** the paired knapsack-minus-s0le difference at 5.155 and 5.762 GiB on fresh six-task items, compared with the archived values of +0.87 and +1.06. Report per task, with tokens and decision-token logits.
3. **Predictions:**

| | H1 / H2 (real lead) | H3 (noise) |
|---|---|---|
| Fresh paired difference | positive, with an interval overlapping the archived value | interval covers 0 and excludes the archived value |

   H1 and H2 predict the same outcome here. P3 therefore only tests H3, and that is why it ranks below P1 and P2.
4. **Setup:** 2 arms × 2 budgets on the same fresh items as Proposal 2. The rows are shared if both run.
5. **Known-answer check:** score s0le against itself with two loads. The difference must be exactly 0.
6. **Cost:** about 16–32 A100-h, or about 0 extra if P2 runs, since P2 already includes these rows.
7. **Ledger consequences.** If H3 holds, C-0038 is restated as a noise claim. C-0036 (thread main) and C-0033 (thread T05) are both affected, and every "the knapsack wins" premise in C-0039 through C-0044 is weakened. I would flag this to those threads.

---

## Why the top proposal beats the others

Proposal 1 costs nothing on the GPU, uses data we already have, and is the only proposal whose outcomes split all three hypotheses at once. Its prevalence estimate is biased in C-0038's favour, which makes it a fair one-sided screen: a large z kills C-0038 without the 56 A100-h pilot. A small z justifies the pilot (Proposal 2), which is the only proposal that measures uniform-sample prevalence directly. Proposal 3 tests only the noise rival and is nearly free once Proposal 2 runs, so it should share Proposal 2's fresh items rather than run alone.

**Parking lot:** none.