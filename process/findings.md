# Findings digests (newest first)

## 2026-12-17 06:5x
Where the project stands: on a hybrid 4B model with 4-bit weights we split one per-request memory budget between the attention cache and the recurrent state. A joint allocation that prices cache and state in one measured unit no longer loses at any budget, but it does not yet win clearly either; the published baseline is now reproduced, and the state's precision ceiling is settled.

- Is our reimplementation of the published state method (gradient-aware bit allocation with a pure-write window) faithful? We reran the paper's own protocol (16-bit weights and cache, 100K-token generation cap, 5 samples per problem) on AIME 2026 and HMMT February 2026. All four numbers (full-precision state and the published method, on both tasks) land within our 95% intervals of the paper's values, e.g. AIME 77.3% vs the paper's 74.0% for the published method; the intervals are wide (about ±15 points with 30-33 problems). Changes: comparisons against "the published method" now rest on a reproduced implementation. [E-0128 p59]
- How many bits does the recurrent state need at most? Every state head at the same width, on 120 math problems run 8 times: 8 bits with the published write window equals the unquantized state (+0.4 and +0.0 points in two independent halves, ± about 2); 6 bits loses 4-8 points; turning the write window off at 8 bits loses about 9 points; plain 16-bit floats without a window still lose about 3. So the window that keeps recent small writes matters more than extra bits, which is what our cost model's "small writes erased by per-token rounding" term predicts. Changes: the state width menu stops at 8 bits. [E-0128 p60]
- Can cache and state be allocated together with one measured cost and no hand-tuned exchange rate? Cache costs from measured output divergence, state costs from the same divergence measured with the state re-rounded at every token over a short window (missing cells filled from scaled gradients). Over 8 runs it ties or slightly beats the best separate plans at all three budgets: -1.4 ± 1.4 points at 72 MB, +1.8 ± 1.2 at 82 MB, +1.1 ± 1.4 at 93 MB; the earlier single-score version lost 7.1 and 3.1 points at 72 and 93 MB. Changes: the exchange problem is fixed but there is no significant win yet; the remaining state costs are being measured directly, and gradient-based costs are being removed from the method (they are the published method's own score). [E-0128 p62]
- Does the cost model's key approximation hold? The model says gradient costs rank state groups correctly only if they behave like the model's own expected loss; measured, the gradient ranking matches the model-sampled version (rank correlation 0.99) and the deployed per-token cost inside 128-token windows (0.89-0.96 at 2-4 bits), but absolute sizes are off by 10-25 times. Changes: gradients may rank, never size; sizes must be measured. [derivation cak1, E-0128 p57, p61]

## 2026-12-17 01:5x
Where the project stands: on a hybrid 4B model (4-bit weights) we split one per-request memory budget between the attention cache and the recurrent state. Our state bit allocation beats the published method's rule when state memory is scarce; a method that wins at every total budget is still missing, and the published method we compare against has so far been our own reimplementation.

- Which bit widths should the recurrent state be allowed to use? Same per-head gradient cost, same compressor, same bytes; only the set of allowed widths changes. Adding 3 bits to {2, 4, 6, 8} helps a lot at 7 MB of state (+16 and +19 points in two independent sets of 4 runs, ± about 2.5, i.e. 6-7 standard errors) and not at 9 MB (+2.1 ± 1.8, noise). Removing 6 and 8 bits ({2, 3, 4} only) is a disaster: 25-28% instead of 44-47% at 7 MB, and with at most 4 bits the state cannot even use 9 MB (it tops out at 8.3 MB and scores 27% against 79%). So some heads need 6-8 bits even when memory is tight. Changes: the width menu is now {2, 3, 4, 6, 8}; whether 8 bits is a high enough ceiling is being measured with uniform 6/8/16-bit states against the unquantized state. [E-0128 p52, p54, p55, p60]
- Does the published allocation rule (GGA+PW) catch up if it gets the same 3-bit option? No: at 9 MB its accuracy is unchanged (73.8% with and without 3 bits) and stays 4-5 points below ours (± 2, about 2 standard errors); at 7 MB with only {2, 3, 4} it falls further (16.7%). [E-0128 p56]
- Is there a mathematical model of the joint cache + state quantization cost? A derivation, written by one AI model and checked as a proof by another (one revision), now holds: the expected extra loss of a plan equals the sum of per-unit costs plus pairwise interaction terms plus a bounded remainder, in one unit (nats per token) for cache and state. It shows when the gradient cost used by the published method equals this loss (only when labels are drawn from the model itself) and when output divergence does (only when the reference is the quantized-weight model), and it removes the hand-tuned cache-to-state exchange rate. Its limit: for 2-4-bit state, the regime that decides the tightest budgets, the needed quantity cannot be identified without per-token measurements the user ruled out, so there the plan must be chosen with a safety constraint and direct comparisons. Changes: the cost for the joint allocator comes from this model; one key assumption (gradient vs model-sampled-label cost) is being measured. [derivation cak1, E-0128 p57]
- Is the published method's accuracy reproduced? Not yet: its gradient cost is taken from a third-party library and the serving compressor is ours; the paper's numbers (74.0% AIME, 57.6% HMMT at about 5.8 bits per state value) have never been rerun. A reproduction on the paper's own protocol has started. Changes: until it reports, "beats GGA+PW" means "beats our implementation of it". [E-0054, E-0128 p59]

## 2026-12-16 20:4x
Where the project stands: on a hybrid 4B model (4-bit weights) we split one per-request memory budget between the attention cache and the recurrent state. Our state bit allocation beats the published method's rule where state memory is scarce, and a single-score allocation of cache and state together wins at one budget (82 MB) but loses at 72 and 93 MB, so a method that wins at every budget is still missing.

- Does our state bit allocation beat the published GGA+PW allocation rule across state budgets? Same per-head cost (a gradient-weighted quantization error), same calibration text, same state compressor, same bytes, attention cache fixed at 3 bits; only the rule that turns costs into bit widths differs (theirs: widths 2-8 plus 32 forced 16-bit heads, two passes; ours: one exact knapsack over widths 2-32, per head or per group of 8 heads). Math accuracy on 120 problems x 4 runs: at 7 MB of state, 40.6% (ours, per head) vs 22.9% (+17.7 ± 2.4 points, ± = one paired standard error); at 9 MB, 78.5% (ours, per group) vs 73.8% (+6.5 ± 1.3 over 8 runs); at 12 MB +1.8 ± 1.3 (within noise); at 15-20 MB a tie; at 6 MB every method collapses. Whether per-head or per-group allocation is better flips with the budget. Changes: the state allocation gain is real but confined to scarce state; the head-vs-group choice is being re-tested with per-head costs measured on text (below). [E-0128 p50]
- Does it matter whether state costs come from gradients or from measured output divergence? With the same calibration text (contiguous WikiText windows, the actquant protocol), a state plan built from measured divergence ties the gradient plan (-0.6 ± 1.3 points over 8 runs) and beats GGA+PW by +4.4 ± 1.7. The earlier gradient-over-divergence gap came from calibrating divergence on the model's own math answers instead of WikiText. A first attempt collapsed because the project's data loader yields only 4 windows of 2048 tokens; 128 windows fixed it. Changes: one divergence score can price both the cache and the state. [E-0128 p35, p41, p44, p47]
- Does a single divergence score that allocates cache and state together beat the best separate plan? At 82 MB: 80.6% vs 77.9% (+2.6 ± 1.2 over 12 runs in three batches, all positive) while using less measured memory (75 vs 78 MB). At 72 MB it loses by 7.1 ± 1.75 points; swapping in its cache plan alone costs 4.4 points and its state plan alone 4.0, so both parts are mis-priced there, although the divergence measure blamed only the cache. At 93 MB it loses by 3.1 ± 1.9. Changes: not adoptable yet; next is per-head state costs on the same text, then fixing how cache and state costs are exchanged across budgets. [E-0128 p47, p48]

## 2026-12-15 22:3x
Where the project stands: the strongest result so far is a fixed recipe, not an adaptive one: keep the attention cache at 3 bits and give the recurrent state's limited bytes to the heads that need them most, chosen by our per-head cost measurement. Re-dividing the budget between cache and state by length has not beaten it.

- Does our per-head state allocation still win when the attention cache is really quantized to 3 bits (not kept at full precision)? On 120 new math problems run four times each, against the published method's own allocation rule (GGA+PW) with the same state compressor and the same bytes: +16.2 ± 2.5 points at 7 MB of state (39.4% vs 23.1%), +3.5 ± 1.7 at about 9 MB and +4.6 ± 1.7 at about 20 MB (± is one paired standard error over problems; all three are two or more standard errors). With about 20 MB of state it scores 78.8%, the same as KIVI 3-bit or 4-bit with an uncompressed state (79.0%), which needs 29-45 MB more memory per request. Changes: this recipe is the candidate method for the comparison against published methods. Fairly sure on one problem set; not yet reviewed, and a second task is still needed. [E-0128 p12-p13, PI replication]
- Does choosing 4, 3 or 2 bits separately for each layer's keys and values, with the rest of the budget given to the state, beat that fixed recipe? No: −0.4 ± 1.6 and −3.3 ± 1.9 points at 82 and 93 MB; the plans it picks are almost all 3-bit anyway. It only helps below about 75 MB, where 3 bits no longer fit (+7.9 ± 2.9 over 2-bit, with the comparison using 8 MB more memory). Lowering the cache precision step by step as the answer grows is worse still (−5.8 ± 2.6 at 80 MB) because 2-bit cache late in long answers hurts. Changes: the 'adaptive split' claim holds, at most, only at very low memory. Fairly sure. [E-0128 p11-p12]

## 2026-12-15 19:2x
Where the project stands: on a hybrid 4B model whose per-request memory is split between the attention cache and the recurrent state, the state side now has a clear win; the claim that re-splitting the whole budget by memory and answer length beats fixed recipes is not yet shown.

- Does our per-head choice of state bit widths beat the published method's own choice (GGA+PW), with the same state compressor, the same bytes, and an uncompressed attention cache? At 6-9 MB of state per request, ours stays much closer to the original model's outputs (divergence lower by 7 to 16 standard errors), and on 120 math problems run twice it scores +18.3 ± 3.4 points at 7 MB (± is one paired standard error, so this is about five standard errors). At 12 MB the outputs are equally close but accuracy differs by +5.8 ± 2.1 points, which the divergence does not explain and may be noise. Re-measuring costs per group of eight heads gave mostly noise, so per-head measurement is what makes it work. Changes: the state allocation is a contribution on its own; it is being re-tested on new problems and a logic-puzzle task. Moderately sure (one item set, not yet reviewed). [E-0136 p2]
- Does a combined method (cache precision lowered step by step as the answer grows, plus our state allocation, with the split chosen per memory and length) beat the best fixed recipe at equal memory? On output divergence it wins only at low memory (8K tokens, 80 MB) and ties above 96 MB. On accuracy it does not win: +3.8 ± 2.5 points at 96 MB (not significant), −2.1 ± 2.9 at 80 MB, and −13 to −14 points for plans sized for 2K-token answers, because real answers run about 9K tokens and those plans fell to 2-bit cache. Changes: the test was mis-sized; it is being rerun with plans sized for the real answer length and memory matched at its actual peak. Not yet a result. [E-0128 p10]

## 2026-12-15 16:3x
Where the project stands: we are testing whether splitting one memory budget between the attention cache and the recurrent state, and re-splitting it by budget and answer length, beats fixed published recipes on a hybrid 4B model. Today's first clean win is on the state side.

- Does our way of choosing a bit width per recurrent-state head beat the published method's own choice (GGA+PW) at the same state memory? Both use the same state compressor and the same attention cache; only which heads get more bits differs. At about 9 MB of state per request, ours is closer to the original model's outputs (divergence lower by about six standard errors) and scores +3.8 ± 2.2 points higher on 120 new math problems (two runs each). At 20 and 30 MB the state is near-lossless for every choice, so there is nothing to win there. A second version of our chooser, built on freshly re-measured per-head costs, did much worse (−14.6 points), so the gain depends on how the per-head costs are measured; that has to be understood before the method is fixed. [E-0136 p1]

## 2026-12-15 14:3x
Where the project stands: we are trying to show that, on a hybrid model (Qwen3.5-4B with 4-bit weights) whose memory per request is split between the attention cache and the recurrent state, re-dividing that memory by budget and output length beats fixed recipes. So far our best fixed settings beat two published methods clearly but are level with the strongest one (GGA+PW).

- How much better than the strongest published method could any memory-allocation method be? We ran the same 120 new math problems twice with no memory limit at all: the 4-bit model scores 80.8%, versus 73.8% (96 MB per request) and 75.0% (128 MB) for GGA+PW under the limit. Most of that 6–7 point gap is lost because long answers run out of memory and old cache entries are thrown away; quantizing the cache to 3 bits or the state to a mixed format costs at most ~2 points, within noise (±2.5 points is one standard error here). What it changes: the gain has to come from fitting more of the answer into the same memory, not from finer bit choices. Fairly sure on the direction, the per-factor sizes are noisy. [E-0132 p6]
- Does the picture hold on a second long-output task (logic grid puzzles)? On 120 hard puzzles, our 3-bit-cache + mixed-state settings beat KIVI by 7–8 points at 96 MB and are level with GGA+PW (0.6–1.8 points, under one standard error), except one setting at 128 MB that leads by 5.5 ± 3.0 points (weak). Most puzzles hit the 16K-token output limit, so only the paired differences mean anything. [E-0132 p5]

## 2026-12-15 12:2x
- E-0132 p4 (fresh items, unaudited): against the published methods at equal memory, our best fixed cells (K3 KV + head-mixed state) clearly beat PM-KVQ (+7..+22 pt) and KIVI at 96 MB (+5..+7, 3–4 SE), tie KIVI at 128 MB, and are not separable from GGA+PW (+0.8..+3.3, < 1.3 SE). Matters: GGA+PW is the rival D1 must beat; a new method needs ≥ 3 pt over it, which allocation alone has not shown. Next: E-0134 (compact GDN recurrence) and E-0135 (recurrent-signal eviction) first tests.

## 2026-12-15 11:5x
- E-0132 p3 (fresh items, unaudited): the late switch K3-LS20's +3 pt dev lead disappears on 120 new items — pooled +0.8±1.6 pt at 96 MB and +0.2±1.0 at 128 MB over the best fixed setting. Matters: no joint or time-varying KV×state plan tried so far (λ picks, DP front, length ladder, late switch) beats simply choosing the best fixed setting per memory cap; D1 still has no method. Next: a new idea batch asking where real headroom exists.

## 2026-12-15 10:5x
- E-0128 p4 (dev, unaudited): reading the one-search front as a length ladder (re-plan every 1K tokens, one-way demotions) loses to the simple late switch K3-LS20 — 96 MB −8.9±2.4 pt, 128 MB −3.6±1.8; its first-stage plan already quantizes the state, costing short answers 8–11 pt. Matters: keeping the state exact until memory binds is what the late switch gets right; the front-ladder line is dropped. Next: K3-LS20 replicate on fresh items (E-0132 p3) decides whether to preregister the method contest.

## 2026-12-15 10:2x
- E-0126 p8 (single runs, unaudited): the packed engine reaches the D3 serving bar — K2S5 6,858, JK128L16 6,466, S20 6,010 tok/s per RTX PRO 6000 (600 s window, continuous admission). Matters: D3 within reach for every arm; S20 margin is thin (one run, +0.2%); repeats + state-codec kernel in p9.

## 2026-12-15 10:1x
- E-0132 p2 (dev 120x3, fast path, unaudited): a length-adaptive joint allocation — K3 KV with fp32 state until it no longer fits, then S20 (K3-LS20) — is the best measured cell at 96 MB (78.9%, +3.1±2.2 vs K3-S20, +3.3±2.1 vs the one-search DP pick) and 128 MB (82.2%, +3.9 vs K3-S20, +0.8 vs K3-fp32); no comparison at 2 SE. Matters: D1 — the first sign of a gain source the static grid lacks is TIME (switching the state precision as output grows), consistent with E-0129 (best cell moves with length) -> E-0128 p4 (front as length ladder).
- E-0128 p2u: strided JSD (stride 8-128) ranks the 44 cells like accuracy pooled (rho −0.94) but picks the accuracy-best cell at only 4/7 caps (regret +2.2..+3.1 pt); cheapest setting stride 128 x 40 traces, 13 s/plan. Matters: per-cap selection still needs accuracy confirmation; the score is a screen, not a selector.

## 2026-12-15 08:5x
- E-0128 p3h (DP PoC, dev, exploratory): the one-search DP pick ties the best static (KV width, state plan) cell — 96 MB @8K −2.5±2.2, 128 −1.4±2.5, 160 +0.3±1.7, 192 +3.3±2.2 points; no cap separates at 2 SE. Matters: D-104/D-106 PoC works end to end (one front, caps = lookups) but shows no accuracy advantage over the best static cell yet; the D1 method needs a source of gain the static grid lacks -> scout batch 261215-0852-jointwin.

## 2026-12-15 07:3x
- E-0128 p3g (dev, unaudited, fast128 JSD): the D-107 propagation / cross-term model does not improve the joint DP. Closed-form costs fail for KV units and predict measured plans worse than the plain sum of measured unit costs; measured KV x state pair interaction is ~0 (within 4%); adding fitted cross terms changes the 96/128/160 MB picks to plans that measure worse (up to +46% JSD). Matters: D1 method — measured additive unit costs + one DP front is the search; the "joint" content is in the joint byte split, not a joint error model (agrees with E-0129's separability evidence).

## 2026-12-15 07:1x
- E-0122 p2 (32/41 cells, unaudited; old trace-replay protocol): the long-horizon JSD score transfers to non-benchmark traces — rho +0.970 vs the MATH-trace score and −0.945 vs accuracy (same as on MATH traces); window 8-16K picks the accuracy-best cell in 6/7 caps; 30 traces suffice for the pooled rank. Matters: a search score can be calibrated without benchmark data (D-005); the no-decode replacement (fast128 / strided) must now match this.
- E-0126 p7: serving throughput K2S5 5,254 / JK128L16 3,672 tok/s after batched refill prefill; remaining gap needs new attention and state-codec kernels (p8 running).

## 2026-12-15 05:4x
- Correction (E-0128 p3e audit of records): E-0121 K3-S30 @160 MB 98.0% is a partial file (98 rows, 43 easy items); every "vs best cell" at 160 MB in E-0124 p2 (−13.3) and p3b (−10.5) is invalid. 96/128 unaffected.
- E-0128 p3b (dev, unaudited): additive v1 unit costs predict measured plan JSD rank almost exactly (Spearman 0.998 on 34 front points); measured JSD is a superlinear but monotone function of the sum (p3f: exponent 1.15), and depth weights do not beat a constant — so far no evidence that a propagation-aware DP would pick different plans (cross terms untested). Matters: D-107 — the non-additive model has not yet shown a decision it changes.

## 2026-12-15 05:0x
- E-0130 p1 (First test K1, dev, unaudited): compressing the running state (S20) at 96 MB gains accuracy (+6.7 vs fp32, +11.7 vs fp16 seed 0) only by freeing pool bytes for KV; modeled goodput gain is 1.10x vs fp32 (needs 1.15) because the S20 state kernel runs at 39% of its roofline (fp16/fp32 at ~80%). Matters: D3 + D1 — the state codec kernel, not the allocation, now limits running-state compression; result = kernel work, no verdict.
- E-0126 p4 (unaudited): batched KV flush + fused conv lift steady throughput to 7.2-8.0K (K2S5) / 5.9-6.6K (JK128L16) tok/s, but the whole 600 s window stays at 4.6K / 4.0K (prefill + late drop). Matters: D3 bar is a scheduling/tail problem now, not per-step.
- Batch 0145 K2 dropped by its author after a CPU screen (no selector clears +3 pp over the best fixed recipe). Batch 0145 closed with 0 adopted.

## 2026-12-15 04:3x (first digest: last 24 h)
- E-0121 p1d (dev probe, single run per cell, unaudited): head-mixed state wins at the tightest cap — K3-S20 78.1% @96 MB vs K3-fp32 71.4 (+6.7) and PK 53.1; at 128/160 MB the top cells tie (PK432-S20 80.3 / K3-S20 79.7 / K3-fp32 78.6; PK432-S30 81.4 / K3-fp32 80.8). Matters: D1 — the state budget is worth spending only when memory is tight; the "joint" gain is cap-dependent.
- E-0124 p2 (dev, 1-3 seeds, unaudited): JSD-calibrated knapsack picks do not beat the best static cell at any cap (96: −2.8±2.0 vs K3-S20; 128: −2.5±4.0 vs PK432-S20; 160: −7.5±3.6 vs K3-fp32). Matters: a short-calibration additive cost is not a good enough objective -> E-0128 v1 costs / propagation DP.
- E-0128 p2 (dev, unaudited): chunk-boundary state quantization (seg64) does not rank plans (Spearman −0.07); token-level teacher-forced fast128 does (0.979 vs existing reference, 21 s/plan). Matters: a seconds-scale evaluator without decode (D-108) exists; provisional.
- E-0128 p3: the 2-D MCKP DP with v0 costs reproduces the E-0124/JNT byte splits — no new information until v1 costs.
- E-0129 p1 (records only): KV overtakes fp32 state at 4.9K (KV4) – 9.3K (KV2) tokens; PK JSD grows ×103 from 0-2K to 8-16K while state-quant JSD grows ×1.6; state sensitivity is heavy-tailed (top 5% heads = 86% cost, cost vs decay ρ 0.90); the best cell changes across 15 (cap, length) slots (8 winners). Counter-evidence: separable scores lose only 1.5e-5..4.4e-5 nats/token (E-0082/E-0117) — joint WIDTHS are motivated, a joint SCORE is not (yet).
- E-0125 p1 (unaudited): in-place fast state path doubles S20/S30 throughput (≈2.0-2.4K tok/s), JSD equal, but accuracy −1.9 (±1.5-2.3) vs old path, cause open.
- E-0126 p3: packed engine K2S5 4.9-5.2K tok/s, joint JK128L16 3.9-4.5K — below the 6K D3 target.
- Gates: batch 0145 (math model) 0 adopted (K1 propagation-cost DP blocked by missing same-split static control; model term kept as E-0128 p3c fact probe). Batch 0400: K1 (compress running state under pool pressure) -> First test E-0130 running; K2 (state-codec-conditioned KV demotion) retired by E-0131: schedules are deterministic, 0 decision points with two legal state writes.

## Digest 12-16 02:3x (for an outsider)
- PM-KVQ comparison now at 4 seeds: our method D (3-bit KV + per-head optimized recurrent-state bytes) beats PM-KVQ-style progressive KV + rule-based state by +6.0±1.7 pt (82 MB) and +9.4±2.0 pt (93 MB) on 120 MATH items. Dev data, not reviewed.
- A design flaw was found in the earlier "mixed-precision KV loses to uniform 3-bit KV" result: the mixed plan also cut the state budget by half, so the two effects were mixed together. A clean test (same state plan, same KV bytes, only the KV bit layout differs) is running (E-0128 p22, result ~04:00).
- The confirmatory test E-0137 (240 new MATH items, D vs rule-based state at the same bytes) has a locked plan; its memory gate now uses measured engine memory. Two code-fix rounds addressed the pre-launch checker; a third check is running.

## Digest 12-16 04:3x (for an outsider)
- How to measure the damage of compressing one unit (one KV layer side, or one group of recurrent-state heads): compare the compressed model's next-token distribution with the original model's, chunk by chunk. Doing this with the 4-bit-weight model as the student gave mostly noise; doing it with the full-precision student gives clean, positive, 4-8x more precise numbers. The measurement is fully deterministic.
- The ranking of units by damage barely depends on how far into a long answer we measure (rank correlation 0.95), so short traces suffice for ranking; the relative price of KV vs state damage does change with length (~3x), which matters when trading bytes between them.
- A full re-measurement under this rule is running; its one-score allocation plans will be tested on accuracy next. The confirmatory test (E-0137) is held because its comparator was a weak extension of the published rule.

## 12-16 06:4x digest
For an outsider: we pick how many bits each piece of the model's runtime memory (KV cache, recurrent state) gets. A plan built from one measured score for every piece now ties our earlier best plan at 82-93 MB and beats a 2-bit-KV plan at 72 MB by ~5 points of MATH accuracy. But twice the state part of that plan lost ~4 points to an older gradient-based state plan at the same bytes, even though both damage the next-token distribution equally on short text. Our guess: state errors grow over long answers, and short-text scores do not see that. More seeds are running; the next test measures the same score late in long answers.

## 12-16 07:3x digest
For an outsider: a state plan built from short-text damage scores lost ~4 points to an older gradient-based plan, but the two also differ in granularity (groups of 8 heads vs single heads), so the cause is not yet known. Running now: (A) does the best split of memory between KV cache and recurrent state change with answer length, on 240 fresh MATH items; (B) does damage measured on the model's own generated answers rank state plans the way accuracy does. One process slip: an exploratory run briefly used the held-out item set of a pre-registered test; those items are now dev items and that test will redraw.

## 12-16 08:3x digest
For an outsider: on the same training-like text, the memory plan chosen by our damage score really does change the model's next-word predictions less, yet it answers ~4 points fewer math problems. So for deciding which recurrent-state heads get more bits, this damage score points the wrong way. A test now separates whether the score type or the coarser grouping of heads is to blame; a length test of the KV-vs-state split runs alongside.

## 12-16 09:3x digest
For an outsider: (1) splitting memory between KV cache and recurrent state by answer length did not help on MATH: the best fixed split was best for short and long answers alike. (2) Giving the recurrent state less than ~7 MB makes the model collapse (20-34 % accuracy). (3) For deciding which state heads get more bits, a gradient-based sensitivity score beats our next-token-damage score by 6-7 points. A test using the gradient score for both KV and state is running.

## 12-16 10:3x digest
For an outsider: we wrote down a cost model in which the KV cache and the recurrent state are priced in the same unit (expected next-word divergence per generated token). It explains why our first "one score for both" plan collapsed: the state was re-quantized every token but priced as if once, so it looked ~2,000x too cheap. It also predicts a second failure source — tiny state updates erased by repeated rounding — which a November 2026 preprint (arXiv 2611.38968) independently saw as answers that repeat until the length limit. The model and an efficient implementation (one calibration pass, a seconds-long allocation, existing kernels) are now under review and first tests.
- (12-16 10:5x) p29 reading (cx): rank reversal holds at stride 1 (deployed path); not cadence/noise/plan-level memory; open confound = calibration corpus + student precision differ between the two scores (Eq. 8 WikiText-2 vs JSD MATH traces). DEC-1216-e: 2x2 score x corpus becomes stage 0 of the why-gradient candidate.
- (12-16 11:3x digest) kit 3f38d38; G-36 p33 / G-37 p34 dispatched (p34 W16 traces: 115/120 stop, 5 cap; unit sweep sharded to GPUs 0+4); G-38 comparison rule; JW72>D72 withdrawn; gate on 261216-1044-ABl1 running; RESEARCH rewritten.
- (12-16 11:4x digest) kit c1fee59 (Contrast: line, Component structure draft in CHARTER for user confirmation); p33/p34/p32 running; gates running.
- (12-16 11:5x) Gate 261216-1044-ABl1 applied (dispositions.md): K1, K2 -> First tests exec_p35, exec_p36.
- (12-16 12:4x digest) p38: no setup difference between seed batches, yet DG82 − DW82 +9.0 (s0-3) vs −0.8 (s4-5), p 0.002; p30: pooled-vs-per-head gradient flips sign 82 vs 93 MB; p32 stopped (off cause path); p39 reproducibility running; shared Slurm lanes left idle (harness not ported; cross-hardware rows not comparable, p36 note).
- (12-16 13:4x digest) kit c7be23f (no file change); p35 reading agrees (corpus, not score); p39: fresh seeds 6-9 running on GPUs 1,2,5; DW82 s0-1 rerun done; DG82 s4-5 rerun launched by PI on GPU 7 (chain had stalled); p33acc next free GPU.
- (12-16 14:4x digest) C72 no headroom (K1 retired); PG33 Eq.8-KV plan −6.5±1.8 vs K3 uniform; p40 corpus follow-up, P41 fresh-seed checks, PJ33r running.
- (12-16 15:4x digest) p46 joint one-score DP: KV units + DP done, accuracy AQJ72/82/93 + baselines on GPUs 1, 4 (eta 17:15); p42 screens only (C=3, N=3 groups) -> full seeds 6-9 for S1/S2 launched on idle GPUs 0, 5; p43 waits for its screens (GPU 4 busy).

## 2026-12-17 10:4x
For an outsider: we tried to choose state bit-widths using only our own damage measurement (no gradients, which is the
competitor's score). Measuring one head at a time is too noisy (84-89 % of heads under 2 SE even from an all-2-bit
starting point), and a plan built from it collapses (-26 to -33 points). Measuring 8-head groups works and gives a joint
KV + state plan that ties the earlier plan at 82 / 93 MB but loses ~3 points at 72 MB. Now testing whether measuring
random 64-head bundles and solving for each head by regression recovers usable per-head costs (p66).
- p64: JSD-only head DP 7 MB -26.2 / -24.2, 9.09 MB -33.1 vs gradient head DP (differs: cost source only).
- p65: stride-16 group JSD joint plan vs p62, 8 seeds: 72 -3.3±1.4, 82 -1.5±1.2, 93 +0.8±1.3 (differs: state cost source only).
- User question 10:4x "why bundle heads?": answered - bundles are for measurement only, the plan stays per head.

## 2026-12-17 15:5x
For an outsider: to decide how many bits each of the model's 768 memory heads gets, we need the damage that rounding
ONE head causes. All our earlier attempts drowned it: measuring from a model where every other head was already heavily
rounded (that model is too damaged to tell heads apart), or comparing against a reference computed a different way
(the reference itself was off by more than one head's effect). The last obstacle turned out to be the model's own 16-bit
arithmetic: changing any single bit of one head re-rounds everything after it, which adds a fixed "floor" independent
of how many bits the head gets. Running the measurement in 32-bit arithmetic removes that floor completely (to 3e-10),
and the damage then grows cleanly as bits shrink for every head tested. The full measurement on all heads is running;
the bit plans built from it are then checked on math accuracy. Scope: measured on WikiText windows, 4 heads in the
smoke; the full grid decides.
- Lesson recorded (process/memory.md): check the reference, a no-op cell, monotonicity and speed before any grid.

## Digest 2026-12-17 20:4x (for a reader outside the project)
Setting: a 4B hybrid model (attention layers plus recurrent "state" layers) with 4-bit weights and 3-bit attention cache;
we choose how many bits each of the 768 recurrent-state heads gets, under a fixed memory budget, and judge by accuracy on
math problems that need long written solutions (up to 16,384 tokens).
- Why our own per-head damage scores lost (37.9% vs 46.7% for a gradient-based plan at 4.45 bits per stored value): the
  failed answers are almost all solutions that never finish (94-96% of wrong answers run to the length cap). Our scores
  were measured on short Wikipedia-style text, looking at 512 tokens; there, every variant we tried (finer re-rounding,
  the deployed state codec with its recent-update queue, attention cache on or off) still ranks the plans in the wrong
  order.
- Measured on long math solutions instead (same plans, solutions written by the unquantized model fed back token by
  token), the damage ranks the three plans exactly as their accuracy does, and our plan only falls behind after about
  2,000 tokens, with the gap still growing at 16,000. Short-window measurements cannot see this.
- The plan that won (53.5%) gave more bits to layers 10-17; copying only those layers into our plan raised it to 55.8%.
  Those layers look cheap when measured with the attention cache unquantized, because the cache's own noise hides the
  damage of early layers but not of later ones.
- Two measurement flaws found and fixed: the state codec's recent-update queue never ran in our measurements, and the
  attention cache was off while deployment runs it at 3 bits. Rule adopted: before any measurement grid, check step by
  step that the measured path matches the deployed one.
- Next: price every head on long reasoning solutions of non-benchmark prompts, build the plan, test on math problems
  never used for any choice. Nearest published idea: allocating bits by how long a head's errors persist (STEPQuant,
  2026). Scope: one model, one budget pair, development items; nothing adopted yet.
