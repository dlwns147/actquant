# Round 8 — Claude (written before reading R8_codex.md)
Question: is it impossible to use benchmark-free metrics?

## Answer: not impossible in general; impossible as a UNIVERSAL scalar order of trade-off pairs. Which case we are in is measurable.
Setup. Benchmark utility U_w(c) = sum_t w_t s_t(c), with tasks t and weights w (the 8-family macro is one choice of w). Write the deviation of config c from FP16 as a vector of per-task losses d(c) = s(FP) - s(c).
1. DOMINATED pairs (d(a) <= d(b) in every task): every w orders them the same way, so a benchmark-free metric CAN order them in principle; it only needs to see each mechanism (coverage).
2. NON-DOMINATED pairs (a better on some tasks, b on others): the sign of U_w(a) - U_w(b) depends on w. A benchmark-free metric m does not depend on w. So for any m there is a w under which m orders the pair wrongly, unless m happens to encode that w. Any scalar benchmark-free metric therefore implicitly chooses a task weighting. This is a short theorem, not an empirical claim.
3. Equal memory makes trades likely: at fixed bytes, more bits in one part means fewer elsewhere, so configs are rarely dominated in bits. Whether they are dominated in OUTCOMES is the empirical question.
Checkable criterion. On the 40-config panel, per budget, take the config x task score matrix. Remove item-sampling noise (per-task binomial / bootstrap variance), then measure how much of the reliable between-config variance lies on one factor with same-sign task loadings.
- If one same-sign factor carries >= 80 % of the reliable variance at every budget, outcomes are effectively one-dimensional. A scalar benchmark-free metric is possible in principle, and J's failures are a COVERAGE problem (its text does not excite copy / label-mapping mechanisms).
- If < 60 % with opposite-sign loadings, the failures are mostly TRADES. No scalar benchmark-free metric can order them without a declared w.
Prediction committed now: < 60 % with opposite-sign loadings at 4.548 (json_kv vs qasper / RAG) and at 5.762 (ICL vs re-rank). At 5.357 the reliable variance is about 0: configs are equal there, and any metric is "right".

## What remains possible (and the weakest extra information)
- A VECTOR of benchmark-free distortion readings, one per mechanism (copy fidelity from long context, label mapping in long prompts, local fluency), each computed on non-benchmark text. Plus a DECLARED utility w: the deployment mix, a single user decision, not benchmark data. The search then targets the Pareto set of that vector, and w picks the point. The weakest extra information is w, not labels.
- With no w, the honest product is the benchmark-free Pareto set plus the dominated-pair guarantee: we never ship a config that is worse on every mechanism.

## Red team on myself
- The theorem is trivial. The real question is whether trades are LARGE. If outcome differences between principled picks are mostly within noise plus one real factor, the "trade" framing is an excuse.
- The vector route needs per-mechanism probes. Copy / needle / key-token objectives were closed as SCALAR metrics. They were never tested as Pareto coordinates, but they may simply not transfer either.
- 40 selected configs at 4 budgets is a small, non-random sample for factor analysis. The factor share is noisy with 8-12 configs per budget, and I will report its bootstrap interval.

## Data computed before reading Codex (tests/analysis/outcome_rank.py, /login2-data/leesangjun/out/actquant/cpu/orank_1686655.out; paired item noise; config bootstrap)
| budget | configs | between-config var | paired noise | first-factor share (18 tasks) | what loads |
|---|---|---|---|---|---|
| 4.548 | 8 | 677 | 135 | 0.78 [0.67, 0.91] | json_kv alone (+), popqa (-); family space 0.91 = Recall |
| 5.155 | 12 | 128 | 64 | 0.58 [0.43, 0.84] | trec coarse/fine + lcc (+); re-rank family -0.22 |
| 5.357 | 9 | 68 | 51 | 0.44 [0.39, 0.77] | json_kv, RAG, banking/clinic, qasper (+) vs trec (-) |
| 5.762 | 11 | 50 | 40 | 0.50 [0.42, 0.83] | RAG + all ICL (+); family: re-rank/ICL/SDQA same sign |
Reading against my prediction:
- WRONG at 4.548. Outcomes there are essentially one-dimensional, and the dimension is ONE task (json_kv exact recall). That is a COVERAGE failure, not a trade. A benchmark-free metric is possible in principle there if its text contains the mechanism: exact copy of a long, high-entropy span from deep context. The logit pass already shows the teacher-forced gold-span log-prob separates the 50 knapsack-only wins (49/50) and the 12 s0le-only wins (11/12).
- At >= 5.155 the between-config variance is only 1.2-2x the paired noise and splits over >= 2 factors. With 9-12 selected configs, one cannot tell trades from noise. So "impossible" is not shown there; it is unresolvable at this panel's resolution.
Revised answer: the benchmark-free route is NOT impossible. Its first concrete target is coverage of exact long-span copy (a mechanism, not a benchmark). Above 5.155, the binding limit is measurement resolution, not theory.
