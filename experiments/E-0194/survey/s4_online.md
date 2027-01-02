# S4: scores read online from what the text still reads (contribution 1)
2027-01-02. Tags: [read] = arXiv HTML opened (WebFetch extract by a small model; long pages only to about 100k characters); [snippet] = search result only, do not rest on it; [memory] = textbook, not checked here.

## Short answer
Online read-driven scores are well occupied for KV **tokens** (what to evict or demote). At **head** level there is decoding-time budget routing from attention scores. In what I found, none prices a recurrent state against KV, none re-codes a KV head's width from a live read signal, and none is free of the "closeness / attention-mass" family. Our own record already speaks against most of the obvious moves. No strong gap survives; two weak, testable ones are listed.

## 1. Who predicts future reads from past reads
"Closeness?" = is the signal a distance to the uncompressed output.

| work | decides from what | unit | acts as text grows | KV+state | closeness? |
|---|---|---|---|---|---|
| EpiKV https://arxiv.org/html/2606.26472 (2026) [read] | softmax of the last 8 queries over cached keys, every 128 steps, plus a hidden-state change score -> eviction | token | yes | KV | no (read mass) |
| ReasonAlloc https://arxiv.org/html/2606.11164v1 (2026) [read] | R-KV score (attention + novelty), pooled per layer -> head token budgets every 128 steps; layer budgets offline | **head** budget (tokens) | yes | KV | no (read mass) |
| Hard-KV https://arxiv.org/html/2606.28831v1 (2026) [read] | per-head temperature so attention mass gives comparable budgets | head | yes | KV | no |
| ARKV https://arxiv.org/html/2603.08727 (2026) [read] | mu + gamma*sigma^2 of attention per token -> full / FP8 / evict | token | yes | KV | no |
| Conf-KV https://arxiv.org/html/2605.24786v1 (2026) [read] | alpha*attention EMA + (1-alpha)*recency; output confidence sets budget | token | yes | KV | no |
| AvoKV-E https://arxiv.org/html/2610.03007 (2026) [read] | 0.1 read pressure - 0.9 key redundancy + 0.05 value norm | token | every 128 | KV | no |
| ForesightKV https://arxiv.org/html/2602.03203 (2026) [read] | MLP ranks entries, trained on an oracle = max future block attention | token | yes | KV | no (read oracle) |
| KV Policy https://arxiv.org/html/2602.10238 (2026) [read] | MLP(key, value, position), reward from stored future attention; one agent per KV head; uses no queries | token | yes | KV | no |
| RefineKV https://arxiv.org/html/2611.28171 (2026) [read] | current query -> bound on ‖o - o_hat‖ per 32-token cluster -> expand it | block | yes | KV | yes (attention output) |
| OVAL https://arxiv.org/html/2610.06686 (2026) [read] | key basis eta-mixed with attention-output error (values, W_O); eta offline, pages built while decoding | head | yes | KV | yes |
| Distance-KV https://arxiv.org/html/2609.32663 (2026) [read] | retrieval score per head per distance bin, fixed offline mask | head x distance | no | KV | no |
| Entropy-guided https://arxiv.org/html/2606.09508v1 (2026) [read] | attention entropy; says patterns shift once decoding starts, so heads are classed per input | head | partly | KV | no |

Points that matter for us:
- **EpiKV** is the nearest evidence that a live read signal does something a frozen score does not: under eviction most lost accuracy is generations that never stop, and dropping the query term raises cap hits (Llama-8B 91 -> 122). But it is about eviction, and its gain shows through stopping, which we may not use as a score.
- **RefineKV** is a true query-driven error bound, but it keeps the full cache (it saves time, not memory). Its bound cannot guide an irreversible cut: the query that matters has not been seen.
- All of these rank what to *remove*. None says how many bits a kept head needs.

Cautions from elsewhere: a learned next-use predictor for MoE expert caching did worse than the causal baseline (https://arxiv.org/pdf/2608.07911 [snippet]). Belady's rule assumes known future, equal sizes and a keep/drop choice [memory]; our choice is multi-level and one-way.

## 2. Theory of uncertain future reads
- **Risk of KV compression**, https://arxiv.org/html/2607.01520 (2026) [read]. A query-agnostic summary has worst case of order trace/K, a query-aware one the spectral tail/K, with instances separating them. Token-count reduction only; no quantization. For us: knowing the read distribution can matter in the worst case; nothing says it does in typical text.
- **Sequential Wyner-Ziv bounds**, https://arxiv.org/html/2605.25085v1 (2026) [read]. Online KV compression with the next query as decoder side information; tight window scaling for suffix-only policies under polynomial truncation sensitivity. It leaves open whether a recurrent summary beats it. No usable price.
- Irreversibility / option value: see s1 (MemPrice); I found nothing further.

## 3. Redundancy between two memories
- I found **no** measure or price of redundancy between KV and a recurrent state (no partial-information or side-information treatment; two searches).
- https://arxiv.org/html/2612.01267v2 [read; already in s3]: no redundancy metric and no state x KV cross-term of quantization error.
- https://arxiv.org/html/2606.11052 (2026) [read]: long-range recall in hybrids rests on the softmax layers; no quantization, no long output.
- Our fact that only 3-4% of a stated fact is carried by state alone says there is almost nothing for the state to stand in for on facts. A Wyner-Ziv design ("code KV given the state") has little to save there. Treat as dead unless measured otherwise on non-fact content.

## 4. Read-side error measures instead of output distance
- Attention-product or logit-preservation objectives for KV codes: NOVA-KV https://arxiv.org/abs/2608.04074, RoPE-aware bits https://arxiv.org/abs/2606.24033 [both snippet]. Closeness one step earlier.
- https://arxiv.org/html/2606.08635v1 (2026) [read]: int4 fails on low-entropy attention; e^(-2 eta) p <= p_hat <= e^(2 eta) p; key cosine does not predict it. The entropy predictor is a conjecture; no long output.
- I found no retrieval-margin bound for quantized KV in generation, and no study of copying own far output under KV quantization.

## 5. Failure in long output
- **KVarN**, https://arxiv.org/html/2606.03458 (2026) [read]: generated tokens attend to coded entries, then are coded themselves; scale errors compound. Fix is a codec (variance normalisation), not a score.
- **VaSE**, https://arxiv.org/html/2606.03928 [read]: evicting large-range value entries makes loops; attention mass alone misses value size.
- **Reasoning eviction benchmark**, https://arxiv.org/html/2512.12008v1 [read]: recency-window re-scoring (SnapKV-D) is the strongest; eviction only.

## What in our record bounds all of the above (checked)
- E-0185 (state): a correction built on the oracle's future reads recovers 93-97% of damaged KL; the recent-query version fails. Causal bases reach .81-.87 of the oracle's read energy and, per the step-296 summary, none of its KL. **Past queries are not a proven stand-in for future reads** (shown for state directions, not for KV head prices).
- 80 other orders: none more than 1% better in KL. Offline price order adds nothing on the long counter task. Which unit goes first hardly changes answers.

## GAPS

**G1 (weak). No score prices a KV head by whether its read will still succeed as competitors pile up.**
What is missing: attention-mass scores say which entry is read, output-distance prices are measured at one length. Neither says how close a needed read is to going to the wrong entry, and that margin should shrink as the model's own similar lines accumulate. It matters because content is lost where a long output re-reads its own far output.
Hypothesis (could be false): on such reads, the noise-to-margin ratio of some KV heads grows with distance and text length, so the KV-versus-state exchange rate should move during one text.
Equation (per KV head h, over recent queries that attend sharply): price_h(b,t) = mean_q Phi( -(s1 - s2) / (sigma_h(b) ‖q‖) ), s1, s2 = top and runner-up scores over positions outside the exact window.
Cheapest kill: on stored counter traces, no generation: code K at 3 and 2 bit, count top-1 flips on far reads against length. Dead if flips are flat in length, or if the head ranking matches the existing gradient price (rank correlation > .9).
Against: never cutting KV gains only +2.0 lines, less than gradual one-unit cuts give (+2.7 to +4.3); order adds nothing on this task; all KV at 2 bit is the smaller part of the loss (10.2 of 37.7 m-nats at X's last plan). Top-1 margin is still a closeness measure moved into the attention.

**G2 (weak). The price horizon is fixed (2,048 tokens after the cut) while the reads that lose content are set by the task and can be farther.**
What is missing: online scores look back at recent queries, offline prices look a fixed distance ahead. Neither measures a head's read reach in the running text and rescales its price.
Hypothesis: the share of a KV head's attention going beyond 2,048 tokens differs by task and predicts when its offline price is too low.
Equation: price_u(t) = offline_u x (1 + R_u(t)/R_u_cal), R_u = running attention mass of head u at distance > 2,048, R_u_cal the same on the price texts; state prices unchanged.
Cheapest kill: log R_u on existing counter generations and on the 32 price texts. Dead if R_u/R_u_cal is near 1 for all heads, or if the counter reads fall inside 2,048 tokens.
Against: "per-text scores" gave nothing; the order is at a flat optimum; ReasonAlloc already routes head budgets online from attention, so the novelty would be only the state-versus-KV exchange.

**Not gaps (do not spend a run):** a redundancy or side-information price between state and KV (state alone carries 3-4% of facts); a learned next-read predictor (token-level work is crowded, our unit is a head, and learned whole-plan prediction gave nothing); a recent-query sensitivity sketch for state directions (E-0185 already failed); option value for irreversible cuts (order hardly matters).

**Overall:** I would not build contribution 1 on an online read score without G1's offline test passing first. The measured gain sits in cutting gradually, and nothing found here improves on the choice of *which* unit beyond that.
