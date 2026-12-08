# T03 / C-0031: S1 diagnostic proposals on whether repeated queries made the archived 5.155 GiB interval too narrow

## Summary
C-0031 says the archived 95% interval for "knapsack minus s0le" at 5.155 GiB, +0.87 [+0.11, +1.60] macro points, is too narrow. s0le is the lowest-J pick from our prose search. The claimed cause is that the interval came from an item-level bootstrap, which treats repeated or shared queries as independent. The logs confirm that the interval is an "item bootstrap" [OBS:context/PROJECT_recent.md]. They also confirm that TREC's 200 rows reduce to 175 (coarse) and 152 (fine) unique prompt hashes [OBS:context/LEDGER.md]. On top of that, TREC coarse and fine share query clusters [OBS:process/directives.md].

The top proposal is a re-analysis that uses no GPU. It recomputes the same paired contrast from the stored verdict outputs under nested cluster definitions. Two further proposals test competing explanations for a mis-sized interval: run-to-run numerical noise, and shared source documents. I am moderately confident the top proposal resolves C-0031 in either direction. Whether the lower bound actually crosses zero is unknown.

**Arithmetic that frames everything below.** The archived half-width is about (1.60 − 0.11)/2 = 0.745 points, and the point estimate is 0.87. The lower bound reaches zero only if correct clustering widens the interval by a factor of at least 0.87/0.745 ≈ 1.17. That corresponds to a variance design effect of about 1.36 [INFER]. Duplicates inside TREC alone (200→175 rows) give a design effect of at most about 1.14 for TREC's own variance, and TREC is only part of one of the 8 families. So for C-0031 to hold, cross-task sharing (coarse↔fine) or document-level dependence in other tasks must contribute substantially [INFER]. This is a real, falsifiable bar, not a foregone conclusion.

## Competing hypotheses (defined here, not yet ledger claims)
- **H-dup (C-0031 as stated):** dependence comes from exact duplicate prompts and TREC queries shared between coarse and fine. Clustering on these widens the 5.155 interval enough to include zero.
- **H-doc:** the dominant dependence is several questions per source document, for example in qasper, the KILT tasks, and the LongBench QA tasks. Only document-level clustering widens the interval to include zero. Duplicate-only clustering does not.
- **H-null:** dependence is too small to matter. The design effect is below 1.36 under every cluster definition, and both target lower bounds stay positive.
- **H-run:** item resampling is not the main missing variance. Run-to-run numerical nondeterminism is. A re-run on the same GPU type changes enough discordant items to move the gap by an amount comparable to the half-width. Evidence that run-to-run noise exists: a re-measurement on L40S gave a gold log-prob of −6.06 versus the stored −6.10 [OBS:CHARTER.md §4].

The nearest previous attempt is the Dec 1 `icctl_read2.py` reader. It introduced "one common set of unique hashes" and "ONE joint cluster bootstrap", but only for the ICL hybrid contrasts, which are forbidden as method evidence [OBS:context/PROJECT_recent.md]. It was never applied to the unchanged knapsack-minus-s0le macro contrast. E-0001 also designed clustered resampling for power, but its outcome was I (inconclusive) and it did not report this interval [OBS:process/directives.md].

---

## P1 (top). Clustered re-analysis of the stored knapsack−s0le verdict at all four budgets (0 GPU-h)

1. **Target:** C-0031. It also feeds C-0014 and C-0023: the variance-limited explanation needs the right resampling unit.
2. **What is measured:**
   - The paired 8-family macro gap and its 95% percentile and BCa intervals under four nested resampling units:
     - U0: rows, which reproduces the archive;
     - U1: unique prompt hash within each task;
     - U2: normalized query string across tasks, so shared TREC coarse/fine queries are drawn once and their rows carried into both tasks with their original weights;
     - U3: source-document hash across tasks.
   - The design effect per task and per family (clustered variance divided by row variance).
   - Each task's share of the macro variance.
   - The number of discordant items per task, with their generated tokens and gold-span log-probs, so that the clusters driving the change can be read directly.
   - Task weights and the point estimate are held exactly fixed.
3. **Predictions:**

| Reading | H-dup | H-doc | H-null |
|---|---|---|---|
| 5.155 lower bound under U2 | ≤ 0 | > 0 | > 0 |
| 5.155 lower bound under U3 | ≤ 0 | ≤ 0 | > 0 |
| Macro design effect, U2 | ≥ 1.36 | < 1.36 | < 1.36 |
| Largest variance share after clustering | ICL (TREC) | RAG / LongBench QA | unchanged from U0 |
| 5.762 (+1.06 [+0.38, +1.75]; needs widening factor ≥ 1.54) | stays positive | likely positive | positive |

4. **Smallest setup:** read the stored outputs only. These are `m_helmet200_a100` and `m_lb16k_a100` for knapsack and s0le at 4.548, 5.155, 5.357 and 5.762. Use 10,000 resamples, run as a CPU job (cpu-max10 / nogpu). The script is new, under `tests/rloop/`, and reuses the hash and duplicate-consistency checks from `icctl_read2.py`.
5. **Known-answer sanity checks:**
   - (a) U0 must reproduce the archived intervals, for example [+0.11, +1.60], to within Monte-Carlo error of 0.03.
   - (b) Synthetic check: duplicate every row of one task k=2 times. The U1 interval must match the unduplicated interval, while the U0 half-width shrinks by about 1/√2.
   - (c) Every duplicate group must have identical per-arm scores. Greedy decoding on identical prompts should give identical outputs. If any group differs, report it as a finding about run-to-run noise (see P2) and do not average it away.
6. **Cost:** 0 GPU-h, a few CPU-hours.
7. **Ledger effect:**
   - If the 5.155 lower bound is ≤ 0 under U2: C-0031 is supported. The archived "REAL LOSS" at 5.155 is downgraded to unresolved. This also changes the main thread's premise that the knapsack wins at both targets, and the feasibility statements built on that premise.
   - If it is ≤ 0 only under U3: C-0031 is falsified as stated, and a new H-doc claim is opened.
   - If all lower bounds stay positive: C-0031 is falsified and moves to the graveyard.
   - In every case, the chosen unit becomes the mandatory resampling unit for every later verdict, which matters for C-0023's delta80.
   - Next stage: S7 (audit) or, if supported, S8 (synthesis) for the main thread's verdict design.

## P2. Run-to-run noise: re-score both arms at 5.155 once more on A100 (≈ 2×4 GPU-h, estimate)

1. **Target:** H-run versus C-0031. Both claim the archived interval is too narrow, but for different reasons.
2. **What is measured:** for each item, whether the generated tokens and logits agree between the stored run and a fresh run of the unchanged knapsack and s0le configs. Also: the change in the paired gap, the number of flipped discordant items, and the per-task flip types (json_kv copy, qasper "unanswerable", TREC label identity).
3. **Predictions:**

| Reading | H-run | H-dup / H-null |
|---|---|---|
| Fraction of items with different output | > 2% and spread across tasks | ≈ 0 (deterministic) |
| \|Δ gap\| between runs | ≥ 0.4 points | < 0.15 points |

4. **Setup:** the existing verdict command, the same A100 partition, and only the 5.155 GiB budget. Smoke-test on one item first.
5. **Sanity check:** an FP16 run repeated twice must give identical tokens if kernels are deterministic. Otherwise it gives the noise floor directly.
6. **Cost:** about 8 GPU-h. This is my estimate from the earlier ~35 A100-h power check covering more budgets, and it is unverified.
7. **Ledger effect:** a positive result opens a new run-noise claim and requires repeated runs in every future verdict. A null result removes H-run as a competitor to C-0031.

## P3. Leave-one-family-out sensitivity of the 5.155 sign (0 GPU-h, folded into P1's script)

This checks whether any significance that survives clustering rests on one family, mostly ICL/TREC, which carried about 59% of the HELMET deficit [OBS:context/LEDGER.md]. Under H-dup, removing ICL should collapse both the gap and its variance inflation. Under H-doc, removing RAG should do so instead. The cost is negligible. It ranks third because it describes where the gap and variance sit without telling the hypotheses apart as cleanly as P1's cluster ladder does.

## Why the top proposal beats the others
P1 costs no GPU time and uses outputs that are already stored and verified. It is the only proposal whose outcomes separate all three dependence hypotheses (H-dup, H-doc, H-null) through one pre-stated threshold: a design effect of 1.36 at 5.155. Whatever the result, it settles the resampling unit that every later verdict and the power analysis in C-0023 must use. P2 tests a different mechanism and needs about 8 GPU-hours. Its information is complementary rather than competing, so it can run in parallel if the main thread wants it. P3 is a nearly free add-on to P1.

## Parking lot
- If clustering erases the 5.155 loss, the charter's success test (§7) will need the same clustered unit for its "simultaneous positive lower bounds" requirement. That is a process change for the PI, outside T03's scope.