# Findings digests (newest first)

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
