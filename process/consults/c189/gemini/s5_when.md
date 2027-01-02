# S5: when to lower precision as memory fills (contribution 1)
2027-01-02. Tags: [read] = arXiv HTML opened (WebFetch small-model extract; long pages only to about 100k characters); [snippet] = search result only, do not rest on it; [memory] = not checked; [derived] = my own argument or a local CPU check on synthetic vectors.

## Short answer
- **Nobody found** lowers KV and a recurrent state together on demand (three targeted searches plus s1/s4; a bounded negative).
- On-demand lowering of KV alone is published (PM-KVQ, Downshift, ElasticKV; ARKV in lots at the limit). None of those opened compares it with a fixed schedule at equal peak memory.
- "As late and as little" is provable cheaply for a **fixed order of steps whose re-coding is exact**. It fails when a late cut leaves doubly rounded data behind.
- Our ladder 4->3->2 is not exact under min-max affine codes. A dyadic (bit-plane) code is.

## 1. Who lowers on demand

| work | trigger | step | lowers | state? | on-demand vs scheduled | reason given |
|---|---|---|---|---|---|---|
| PM-KVQ [read v1, v2] https://arxiv.org/html/2505.18610v2 (2025) | "memory budget is fully utilized" | 16->8->4->2; final width per block | existing KV | no | none | early low-bit storage wastes budget and accumulates error |
| Downshift [read] https://arxiv.org/html/2612.18060 (2026) | block allocation fails (or decode latency) | INT8->INT4->K4V2, one rung, only requests needed to cover the shortfall | KV, whole blocks freed | no | none | avoid preemption; a fixed format cannot track load |
| ElasticKV [read] https://arxiv.org/html/2609.33536v1 (2026) | dry run shows demand > free blocks, before failure | at least 16 pairs, surplus kept | KV | no | none (watermark ablation only) | avoid preemption; batch transitions |
| ARKV [read] https://arxiv.org/html/2603.08727v1 (2026) | "KV cache reaches the limit" | a lot, keeping a buffer (alpha .75) | KV tokens: full / low / evict | no | none | avoid frequent tailoring |
| StateTier [read] https://arxiv.org/html/2612.07603 (2026) | pressure -> evict or skip checkpoints, **no** precision change | n/a | only resting state copies are int8, by design | running state stays fp32 | n/a | a running state accumulates every rounding |

PM-KVQ details: no token-position schedule table and no per-layer shrink order. Appendix C.8 says the first 16K tokens of long answers sit in higher precision. No ablation isolates progressive shrinking against fixed widths. Its Table 4 compares shift rules only (pass@1: 16-bit 44.17, direct shift 12.08, equivalent shift 38.33).

Neighbouring fields:
- **Streaming quantile sketches** [read] https://ar5iv.labs.arxiv.org/html/1907.00236 (2019): the closest precedent for the argument. "Lazy KLL" shares one memory pool and compacts only when it is full, instead of when each buffer fills. Memory use rises (about 60% to 90% in their figure) and maximum error falls about 28-40% at two sketch sizes. Their reason: each compaction costs error, and lazy ones are fewer and larger. Compaction there drops items, it does not narrow them.
- **Storage** [all snippet]: time-series "geometric aging" fired when storage is 95% full (https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12007759); surveillance patents and UniFi Protect re-encode old video at lower quality, irreversibly (https://help.ui.com/hc/en-us/articles/29393161732119); "A Database System with Amnesia" simulates forgetting and offers no optimality result. VStore's age-based erosion is scheduled [memory].

## 2. Is "lazy" optimal?
I found no published theorem for our setting (searches returned maintenance threshold rules and a lazy-sampling 1/2-bound, neither applies). MemPrice (s1) proves irreversible compression can force linear regret, which is about what is discarded, not when. The needed result is elementary and needs no exchange argument [derived]:

**Claim.** Fix a chain of configurations c_0 > c_1 > ... and a memory limit M. Let k(t) be the smallest k with bytes(c_k, t) <= M. Every feasible schedule that follows the chain is at index >= k(t) at every t; the lazy one is at exactly k(t). So if damage at time t is non-decreasing in the chain index *and does not depend on when earlier steps were taken*, lazy is pointwise best, for every chain, every damage growth law and every text length.

**Corollary (our measurement).** Splitting lots into single units refines the chain; lazy on the refined chain is pointwise no lower in precision. The expected gain is the damage integrated over byte-time freed but not yet needed, matching "loss grows with the time spent at the freed bytes".

**When it fails** [derived]:
1. **Path dependence in KV.** Compare a cut at t_early with one at t_late. Rows older than t_early end the same. Rows written between are coded once at low width (early) but written high and re-coded (lazy). Lazy therefore leaves more doubly rounded rows, permanently. It vanishes only if re-coding equals direct coding.
2. **One-off cost per re-coded row** (a refit, a pause): it grows with the rows present at the cut, so lazy maximises it.
3. **Rewritten state.** History is folded in, so the premise "content depends only on the set of steps" is false. Nothing proves that more precision at every earlier time gives less error now, least of all in a closed loop.
4. **Order not fixed.** If the best set at a small budget does not contain the best set at a larger one (non-nested, knapsack-like), one-way steps bind and lazy greedy can lose. Our record (order hardly matters) says this is small here.
5. **Forced lots** (pages): lazy is still minimal, but the atoms are coarser.
6. **Damage not monotone in configuration** (a codec that does better with fewer bits on some head).

## 3. Re-coding loss and droppable codes
**Measured anywhere?** I found no paper that reports KV re-coding from width b to b' against direct coding at b'. PM-KVQ's "equivalent right shift" is proven equal to dequantize-then-requantize, not to direct coding, and that error is not reported. Downshift truncates nested INT8 codes and fills dropped planes with the cell midpoint, but reports no truncated-versus-direct gap. ElasticKV zero-fills low bits and restores from a CPU copy. KVarN's accumulation is a different mechanism (s4).

**Arithmetic** [derived]. With the same offset and range, round-to-nearest then re-rounding equals direct rounding when the step ratio is an odd integer: 4->2 (15/3=5) and 8->4 (17) are exact. 4->3 (15/7) and 3->2 (7/3) are not. Synthetic check, groups of 128, min-max affine:

| chain | squared error / direct (uniform; Gaussian) |
|---|---|
| 4->2, 8->4 | 1.000; 1.000 |
| 4->3 | 1.21; 1.11 |
| 3->2 | 1.16; 1.10 |
| 4->3->2 | 1.32; 1.22 |

Our code's conversion refits offset and step to the stored values (`conv2` in E-0194/code/joint109.py), so its number will differ; only the 3->2 path was looked at.

**A code with no such loss.** Dyadic cells: k_4 = floor(16u), drop low bits, reconstruct at the cell midpoint. floor(floor(16u)/2) = floor(8u), so truncation *is* direct coding at 3 and at 2 bit, through any ladder, and costs a shift and mask with packed planes. Same synthetic check, dyadic error / min-max error: .92, .80, .59 at 4, 3, 2 bit (similar for Laplace). This is squared error, not answers.

## GAPS

**G1. Lazy lowering is only sound with an exact-droppable code, and KV ladders through 3 bit are not.**
No work opened measures the gap. Here: after the lot to 2 bit fresh recall errors rise +2.4 [1.7, 3.2] per 100 lines, against +0.1 to +0.4 after 4->3; on-demand puts more rows through a second rounding.
Hypothesis (could be false): a real part of the to-2-bit loss is the re-rounding and the endpoint grid, not the 2-bit width.
Equation: k_b = k_4 >> (4-b); x_b = m + (k_b + 1/2) R / 2^b.
Cheapest kill: offline on stored rows, output KL of (a) current 3->2 conversion, (b) direct 2-bit, (c) dyadic truncation. Dead if (a) is within about 5% of (b) and (c) is not below them.
Against: the excess is only 10-32% in squared error; answers jump from 3 to 2 bit probably because of width; changing the grid departs from the user KIVI code and must be told to the user first; our record says output closeness can rank two codes wrongly.

**G2. "When" may need no score at all, but nobody has shown on-demand against scheduled at equal peak memory for precision.**
Here: +2.7 [1.1, 4.3] and +4.3 [3.5, 5.1] for single-unit on-demand over two lots.
Hypothesis: the gain is set by unused byte-time alone, so the search only has to output the chain, and lazy execution decides the time.
Equation: loss(schedule) - loss(lazy) = sum_j r_j (t_lazy,j - t_sched,j), r_j >= 0.
Cheapest kill: on existing runs plus one intermediate lot size (same order), plot lines lost against unused byte-time; dead if not monotone, or if a schedule that acts *earlier* ever beats lazy outside the interval.
Against: largely follows from the claim in section 2 and has a sketch precedent (lazy KLL), so novelty is thin alone; it is a support for contribution 1, not the contribution.

**G3. The claim does not cover the rewritten state, and no work says whether late state steps are safe.**
Here: rounding at every write at 4/3/2 bit loses 47/62/66% of a step's net change in slow heads; Falcon's 8-bit state already loses content (+3.1 lines for exact).
Hypothesis: state-cut damage saturates with time since the cut at a per-head horizon, so for slow heads a later cut is better and for fast heads the time is irrelevant.
Equation: err^2(n) = s_b^2 (1 - a^(2n)) / (1 - a^2), n = tokens since the cut.
Cheapest kill: exact-versus-coded twin state error against n, per head, cut at two different times on the same text; dead if the two curves at equal final time agree for all heads (then the state behaves like stored data and needs no separate treatment).
Against: width lowering costs no answers on Qwen; may matter only for Falcon; a linear noise model ignores deadband.
