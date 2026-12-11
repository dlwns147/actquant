**I would advance crossed W × KV search to a small out-of-archive test. I would keep precision-order search as a CPU control.** Crossed search recovered the best feasible configuration in 139 of 150 near-budget trials at 5.155 GiB and 211 of 228 at 5.762 GiB. The precision-order method recovered the exact archived minimum at both budgets with fewer evaluations, but 32 observed reversals invalidate its strongest pruning guarantee. Neither result establishes a held-out benchmark gain.

I read the 10,520 architecture records and the `product_bo3` implementation. The actual run used the block-structured GP, four-dimensional hypervolume acquisition, and batches of 50. Each archive row contains the joint architecture, one scalar loss, and two cost coordinates. The protocol lists 16 search-document IDs. I recomputed 16K memory from the architectures with the repository function, including the sink and residual settings, and used hard memory caps. Both tests used **0 GPU-hours** and no benchmark observations. The workspace was read-only, so the report is delivered here. [Archive](/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats) · [Search implementation](/login2-data/leesangjun/SJ/actquant/search/tests/elite_search.py:496) · [Block GP](/login2-data/leesangjun/SJ/actquant/search/tests/elite_search.py:968) · [Memory accounting](/login2-data/leesangjun/SJ/actquant/search/utils/func.py:296)

## 1. Search by crossing complete W and KV configurations

**Observation.** A W configuration fixes all 252 linear precisions, preserving the Q/K/V and MLP tuples used to choose AWQ scales. A KV configuration fixes both caches’ bits, groups, and pruning dimensions in every layer. The archive contains 9,544 distinct W configurations and 1,843 distinct KV configurations. Where two W configurations were each measured with the same two KV configurations, there is a direct experiment available: hide one corner and ask whether measuring the other three would have told the search to query it.

**Research gap.** Low-rank bandit theory shows that entrywise information can reduce the sample requirement from dependence on the number of matrix entries toward dependence on the number of rows and columns. The relevant open question here is whether that structure survives **among alternatives at the same deployment budget**. Recovering broad quality differences between cheap and expensive models would be insufficient. The published contextual-bandit rates also have sampling and noise assumptions that the BO archive does not satisfy. [Jedra et al., arXiv:2402.15739](https://arxiv.org/abs/2402.15739) · [Jang et al., arXiv:2402.11156](https://arxiv.org/abs/2402.11156)

**Hypothesis and search rule.** On a finite panel, write \(F_{ij}\) for the full-document calibration loss of W configuration \(i\) paired with KV configuration \(j\). In the simplest case, one row and one column span the response. Query that cross, reconstruct the panel, and query the predicted best feasible cell for each requested cap. Every query uses every search document. A measured cell can serve multiple caps and lengths. The rank-one version has no fitted bandwidth, acquisition weight, or per-model rank choice.

The more general algebra explains what the search buys. If \(F\) has rank \(r\) and the queried rows \(I\) and columns \(K\) have a nonsingular \(r\times r\) intersection, then

\[
F=F_{:K}(F_{IK})^{-1}F_{I:}.
\]

The selected columns span every column, and restricting to the selected rows uniquely determines its coefficients. Thus \(r(m+n-r)\) full measurements identify the optimal feasible cell of an \(m\times n\) panel for **every** memory cap. For rank one, that is \(m+n-1\) queries, with any nonzero pivot. If the reconstruction instead has uniform entry error at most \(\epsilon\), its feasible minimizer has loss at most \(F^\star+2\epsilon\), by applying the error bound once to the proposed cell and once to the true optimum. The archive replay tests rank one. It supplies no uniform \(\epsilon\) for unseen cells.

Grid obtains an unconditional panel optimum by measuring all \(mn\) cells. MCKP has no joint cross measurements from which to recover this result. The current GP can learn interactions, but its acquisition does not require the informative crosses, and its posterior supplies no such finite-panel identity.

**Falsification and CPU PoC.** Before running the replay I committed to at least 75% winner recovery. I enumerated every fully observed W × KV rectangle and hid each corner in turn. For hidden \(F_{22}\), the prediction was \(F_{21}F_{12}/F_{11}\). The decision was the lowest predicted-or-measured feasible loss. Ties with the true minimum count as successes. The memory control chose the feasible cell consuming the most memory.

| 16K feasible set | Eligible hidden-corner trials | Cross recovered winner | Memory control recovered winner |
|---|---:|---:|---:|
| At or below 5.155 GiB | 60,900 | 98.8% | 91.5% |
| At or below 5.762 GiB | 151,913 | 98.1% | 86.9% |
| Within 0.5% below 5.155 GiB | 150 | 92.7% | 58.7% |
| Within 0.5% below 5.762 GiB | 228 | 92.5% | 64.9% |

The near-cap rows require the hidden cell and at least one competitor to lie in the band. Other measured corners can lie outside it and inform the prediction. The 75% gate alone was weak: with four unrestricted cells and one hidden, simply keeping the best visible cell already wins about 75% of the time. A stronger result is that **when the hidden corner was itself a feasible winner**, the cross chose it in 99.1% and 98.9% of cases under the two caps. The principal limitation is support: all 56,456 complete rectangles came from just **528 architectures, 72 W configurations, and 13 KV configurations**. The trial counts are overlapping decisions, not independent replications.

**Minimal prospective PoC.** Freeze an 8×8 panel per target cap before inspecting losses. Draw distinct W and KV configurations from the stage-one libraries, independently of knapsack, conditioning on the known memory coordinates so each panel contains competing feasible cells near its cap. Use a fixed random permutation for the pivot row and column. Give the cross policy 15 full-document queries plus one query for its feasible nominee. Exhaustively measure each panel for the audit, keeping all hidden entries invisible to the policy. Compare against GP/HVI and grid subsampling with the same 16-query allowance, same panel, and same calibration loss. My prospective prediction is **at most 1% relative calibration regret on each panel**, with lower regret than both equal-query controls. Two exhaustive panels cost at most 128 configuration evaluations. At an assumed 15–60 seconds per full configuration, that is **0.53–2.13 GPU-hours**, excluding setup and final benchmarking. That throughput is a planning assumption.

## 2. Search the maximal elements of the feasible precision order

**Observation.** More total GiB does not establish that one architecture is a precision upgrade of another. A stronger relation is available from the genome. Write \(x\preceq y\) when every W and KV bit count in \(y\) is at least as high, every KV group is at most as large, and every pruning count is at most as high. For a conservative first test, I used comparisons with either the entire W configuration or the entire KV configuration held fixed. This leaves arbitrary sideways reallocations incomparable, including most interesting W/KV trade-offs.

**Research gap.** Order-constrained level-set estimation can exploit monotone responses. The architectural order here is observable, but the response order is uncertain: changing one AWQ precision can also change the jointly chosen scale. The empirical questions are how many feasible measurements the order eliminates and how much an actual violation can cost the search. Recent bi-isotonic theory gives a precedent for exploiting order under explicit assumptions. Its results do not establish those assumptions for a quantized transformer. [Graf, Carpentier and Verzelen, arXiv:2408.15356](https://arxiv.org/abs/2408.15356)

**Hypothesis and search rule.** Generate a finite joint candidate pool independently of loss and knapsack. For each deployment cap, compute its feasible maximal elements under the chosen upgrade relation, then query the union of those sets on all documents. Choose the measured minimum for each cap. The same construction applies at every length by recomputing feasibility. On a large pool the number of maximal elements is available **before spending any GPU time**, so the method’s query cost is directly inspectable.

Let \(P_B\) be the feasible pool and \(M_B\) its maximal elements. Every \(x\in P_B\) has a maximal descendant. If \(F(y)\le F(x)\) for every \(x\preceq y\), then

\[
\min_{y\in M_B}F(y)=\min_{x\in P_B}F(x).
\]

The query count is \(|M_B|\), bounded by the width of the feasible order. There is also an approximate statement. If **every** feasible point has some maximal descendant whose loss is at most \(\eta\) worse, maximal-element search has regret at most \(\eta\). Apply that condition to the feasible optimum. A high fraction of correctly ordered pairs cannot certify this bound because the optimum could be among the exceptions.

Grid measures dominated points too. MCKP optimizes its sensitivity model without establishing where the measured joint optimum lies. The current GP can choose a dominated point or skip a maximal point. Neither procedure gives this conditional optimum or the up-front query count.

**Falsification and CPU PoC.** I committed to at least 95% non-worsening upgrades before the test. Of 41,185 comparable W-upgrade pairs with KV fixed, **41,153** preserved or improved archived \(J\). All **183** comparable KV-upgrade pairs with W fixed did so. The worst W reversal increased \(J\) by **2.24%**. I then executed the search rule on the archived candidate pool, removing a point only when an observed feasible same-block upgrade existed.

| 16K cap | Feasible architectures | Retained for measurement | Queries saved | Best retained \(J\) | Regret against exhaustive archive |
|---|---:|---:|---:|---:|---:|
| 5.155 GiB | 4,869 | 2,834 | 41.8% | 0.04158783 | 0 |
| 5.762 GiB | 9,214 | 4,351 | 52.8% | 0.01677322 | 0 |

The frequency prediction passed, and exhaustive archive labels verify zero regret at these two caps. The exact monotonicity hypothesis **failed**. In particular, 183 KV comparisons are a thin basis for transferring this rule to a new cache library.

**Minimal prospective PoC.** Freeze 128 architecture IDs per cap by uniform sampling without replacement from a fresh feasible pool. Compute the retained fraction before reading losses. Evaluate all 256 or fewer configurations on all search documents, revealing only the maximal elements to the search policy. The rest provide the exhaustive audit. My prediction is **at least 25% fewer queries and at most 1% relative calibration regret at each cap**. A fresh pool that is nearly an antichain fails the efficiency test immediately at **0 GPU-hours**. A complete audit would cost **1.07–4.27 GPU-hours** under the same throughput assumption. I would run the geometry check before allocating that time.

## Benchmark hypothesis and red team

For the prospective comparison I would fix the **existing ordinary next-token cross-entropy** on natural calibration documents for both proposals and for the equal-query GP and grid controls. This uses an implemented objective with no fitted mixture or benchmark labels. Archived \(J\) served only to test search structure. Cross-entropy gives a limited reason to expect transfer: whenever the observed next token loses the top-one decision, its loss is at least \(\log 2\). Thus mean cross-entropy divided by \(\log 2\) upper-bounds the observed token error rate. A search that discovers a jointly compatible W/KV configuration can improve predictive decisions that a single-layer sensitivity table misses. The bound applies to the scored text. Long-context retrieval and task-level benchmark accuracy still require direct measurement. [Repository cross-entropy path](/login2-data/leesangjun/SJ/actquant/search/utils/eval.py:617) · [Quantization evaluation across benchmarks, arXiv:2402.16775](https://arxiv.org/abs/2402.16775)

My end-to-end prediction for **each** method is a positive held-out difference against knapsack at both 5.155 and 5.762 GiB, averaging **at least +0.3 benchmark points** across them. Freeze one architecture per method and cap before opening benchmark results. Also report 4.548 and 5.357 GiB, where the existing J pick wins, and paired item-level uncertainty. A method that beats knapsack while losing to the same-objective GP has failed to demonstrate a search-method advantage.

- **The crossed result could be driven by easy rows and columns.** Thirteen repeatedly measured cache configurations can generate tens of thousands of rectangles. Agreement on those rectangles can coexist with large errors on new KV genomes. The near-cap control makes a pure memory explanation less plausible, but the fresh-panel and equal-query tests carry more weight than another archive split.
- **Rank-one reconstruction can miss precisely the interactions worth finding.** An isolated excellent cell can leave every queried cross entry unchanged. A small average reconstruction error offers no protection against this failure. The finite-panel regret test should decide whether the method advances.
- **The order method already has counterexamples.** It saves queries only when the candidate generator produces comparable points. Front-selected architectures can form a wide antichain, and a single favorable lower-precision scale change can hide the optimum below the maximal set. Its strongest current evidence is the measured saving and zero regret on two archived feasible sets.
- **Neither archive result explains the 0.86-point benchmark deficit.** Matching the archive optimum would reproduce the J pick on these caps. A benchmark gain requires the structure to survive the change of calibration objective and the resulting configurations to transfer. The same-objective GP control distinguishes a gain from changing the loss from a gain due to the search itself.