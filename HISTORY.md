# rloop — history

Updated 2026-12-19 13:46 by `scripts/history.py` from the records (no model call). Current state: [RESEARCH.md](RESEARCH.md). Engine-era history (before session mode): [archive/engine/HISTORY.md](archive/engine/HISTORY.md).

Experiments 164 · closed 99 (? 1, abandoned 9, done 43, done (engineering; acceptance as locked NOT met) 1, done (feasibility) 1, failed 5, hold 14, infeasible 6, kill 11, partial 1, pass 1, reject 5, win 1) · running jobs 0 · measured GPU-h 767.7 · claims 180 · graveyard 179 · open decisions 81

## Decisions (newest first)

| Date | Experiment | Outcome | Computed / auditor | Note |
|---|---|---|---|---|
| 2026-12-18T13:55 | [E-0147](experiments/E-0147/) | **reject** | preset br… /  |  |
| 2026-12-18T13:00 | [E-0146](experiments/E-0146/) | **reject** | preset st… /  |  |
| 2026-12-18T11:10 | [E-0144](experiments/E-0144/) | **reject** | First tes… /  |  |
| 2026-12-18T09:25 | [E-0143](experiments/E-0143/) | **reject** | stop rule… /  |  |
| 2026-12-18T03:35 | [E-0141](experiments/E-0141/) | **reject** | REJECT (r… /  | Qwen3.5-4B W4 frozen, fp32 teacher-forced and rollout GDN recurrence, 12/12 split basis; geometric-mean ratio 1.51-1.60 driven by fast heads. |
| 2026-12-12T17:45 | [E-0100](experiments/E-0100/) | **hold** | INCONCLUS… / hold | Qwen3.5-4B W4, 400 MATH L3-5 32K, engine98g: acc R (KV4 fp32 state) .780, K (KV3) .762, Sb (bf16 state, 25.2 MB) .542, S (GGA@44, 42.9 MB) .350 (cap 63.5%). d … |
| 2026-12-12T03:30 | [E-0101](experiments/E-0101/) | **done (feasi…** |  /  | K1 PARK missing fact: eligible long-input reasoning items >=16K that fit a 32K cap: hybrid 89 (LongBench v2), dense 0; KVTuner -2 non-inferiority needs n = 960… |
| 2026-12-12T02:10 | [E-0097](experiments/E-0097/) | **kill** | kill (loc… / kill | Qwen3.5-4B W4 awqclipstd + rotated KIVI + fp32 state, Tc tier, 400 MATH L3-5, 32K thinking: fp 85.2, uniform KV2 66.0, knap(short KL) 71.8, grid 72.2, knap_lon… |
| 2026-12-11T08:55 | [E-0096](experiments/E-0096/) | **hold** | hold / hold | Qwen3.5-4B W4 awqclipstd + rotated KIVI + fp32 state, 200 MATH L3-5, 32K thinking: FP 87.5, KV4 77.0 (+10.5 [5.0,16.0], neither win ub<=5 nor kill lb>=15), KV3… |
| 2026-12-11T03:10 | [E-0094](experiments/E-0094/) | **hold** | kill (mac… / hold (override) | Qwen3-8B MATH-500 n300 think 16K, modeled budget: knap_long - knapsack T1 +5.0 [-0.7,+10.7], T24a -0.7 [-4.0,+2.7] (all arms ~fp16 90.3: non-discriminating), T… |
| 2026-12-10T22:05 | [E-0093](experiments/E-0093/) | **** |  /  | engine93pg progressive KV4->KV2: stored K/V exact vs fake before/after switch (36 layers x 8 prompts), s>=L == engine93sw bitwise, B 1/8/24 bitwise with rows s… |
| 2026-12-10T22:00 | [E-0091](experiments/E-0091/) | **done** | none /  | Hybrid Qwen3.5-4B (engine93hq, KIVI+Hadamard, our AWQ W4) countdown 8k n=80 FP minus arm: W4+KV2+PACE48 +.338, W4+KV3 +.263, W4+KV4 +.287; 69-80% capped vs ~50… |
| 2026-12-10T20:45 | [E-0095](experiments/E-0095/) | **done** | promote (… / hold | Audit: four-model table governs -> HOLD/claim pattern fails (2B HARM only). Blocking D: machine rows check only 2B and dense 4B. Nonblocking V: downstream reca… |
| 2026-12-10T20:35 | [E-0095](experiments/E-0095/) | **done (audit…** | promote /  | Our AWQ (asym clip, q/k unclipped) minus AWQ-only, GSM8K n=300 think 16K: Qwen3.5-4B +0.043 NO HARM; Qwen3.5-2B -0.083 [-0.14,-0.027] HARM; Qwen3-4B 0.000 NO H… |
| 2026-12-10T19:55 | [E-0093](experiments/E-0093/) | **** |  /  | engine93hq W4+KV4: all flags True, step-1 gap median .39, B50 32K 432 tok/s eager / 476 graph (1.4-1.6x hybrid90 HF 306), peak 27.1 vs layout 26.8 GiB. kv3 265… |
| 2026-12-10T19:20 | [E-0093](experiments/E-0093/) | **** |  /  | engine93hq: W4 awqclipstd 0/200 differ; stored KV packed == fake; step-0 exact; bitwise B 1/8/24/50 eager + graph; peak within 0.26-0.63 GiB of layout at B50 3… |
| 2026-12-10T17:55 | [E-0093](experiments/E-0093/) | **** |  /  | engine93sw: new Triton packed W2/W3/W4 GEMM (bit planes for 3-bit), tile / split-K pinned; vs bf16 matmul <= ~2 bf16 steps; bitwise B 1/8/24/128 (knap + W4KV2,… |
| 2026-12-10T17:25 | [E-0093](experiments/E-0093/) | **** |  /  | KV3 unit failure was a real kernel bug (true division by 7 vs PyTorch fp32 reciprocal multiply; flipped one BF16 step occasionally; KV3 error 5e-3 vs KV2/4 1e-… |
| 2026-12-10T16:50 | [E-0091](experiments/E-0091/) | **** |  /  | Dense knap5.155 / grid5.155 rows (engine93sp3; packed == fake, s12 check PASS): cell A .166 / .211 (w4kv4 .401, w4kv2 .167), cell B .000 / .014 (w4kv4 .333, w4… |
| 2026-12-10T16:35 | [E-0091](experiments/E-0091/) | **** |  /  | Hybrid FP arm (Qwen3.5-4B BF16, hyb93b engine, B-invariant): cell A html_to_tsv 2k n=20 F1 .418 (cap 10%; 16-18K prompts .019 n=5 vs 20-22K .649 n=7), cell B c… |
| 2026-12-10T16:20 | [E-0090](experiments/E-0090/) | **partial** | none /  | Phase A finalized (no-rotation hybrid reference, Qwen3.5-4B, 32K, n=200): fp 87.0, kv4 65.5, kv3 62.5, kv2 48.5; kv3 vs kv4 -3.0 [-9.0,+2.5]; accuracy given fi… |
| 2026-12-10T16:20 | [E-0090](experiments/E-0090/) | **** |  /  | Hybrid Qwen3.5-4B no-rotation KIVI (finalize table, n=200): kv4 65.5 (-21.5 vs fp), kv3 62.5 (-24.5), kv2 48.5 (-38.5), cap 32 / 35 / 49.5%; finalize90 rc 4 on… |
| 2026-12-10T16:06 | [E-0093](experiments/E-0093/) | **** |  /  | engine93sp3: deferred ThinK mask at first K-group (prompts <128 re-run 128 tokens at B1 for the mask only), 3-bit bit planes (2-bit + 1-bit planes, codes bitwi… |
| 2026-12-10T15:30 | [E-0093](experiments/E-0093/) | **** |  /  | engine93h: bitwise B 1/8/24/40, 231 tok/s B50 (0.75x hybrid90), 76 GiB. engine93hp: bitwise B 8/24 kv2p/kv4, stored packed = rotated fake exactly, graph ok kv4… |
| 2026-12-10T15:25 | [E-0091](experiments/E-0091/) | **** |  /  | Dense uniform rows (Qwen3-8B, engine93s packed): cell A html_to_tsv 2k n=16 fp16 .417 / W4KV4 .401 / W4KV2 .167 (cap .125/.125/.688); cell B countdown 8k n=72 … |
| 2026-12-10T14:15 | [E-0093](experiments/E-0093/) | **partial** | none /  | Step 9 engine93s (dense packed, batch-invariant bitwise B 1/8/24/128 mixA/mixB): 16K ctx KV2 566 tok/s at B=24 (5.6x engine93x, 2.2x engine85 fake), 667 at B=1… |
| 2026-12-10T13:10 | [E-0093](experiments/E-0093/) | **partial** | none /  | Step 6: engine93x packed dense (KIVI 2/3/4/8 + Hadamard, per-layer K/V bits) bitwise identical logits at B 1/8/24/128 over 1,024 greedy tokens (mixA, mixB incl… |
| 2026-12-10T11:15 | [E-0089](experiments/E-0089/) | **done** | none / unscorable | Stage-2 DENSE table, Qwen3-8B, 200 MATH L3-5, think 16K, batch-1 project memory formula. fp16 93.0 (cap 2.5%). T_hi 6.377 GiB: W4+KV4 91.0 (-2.0 [-5.5,+1.5]). … |
| 2026-12-10T09:35 | [E-0087](experiments/E-0087/) | **done** | none /  | Stage 1, cap 32K. Hybrid 4B FP/KV2: MATH 87.5/55.0 (gap +32.5 [17.5,47.5], FP cap 12%, median tokens 11.3K/22.4K, COSTLY); GPQA 57.5/20.0 CAPPED (FP cap 40%); … |
| 2026-12-10T09:05 | [E-0085](experiments/E-0085/) | **done** | none /  | Dense Qwen3-8B, 100 MATH (not MATH-500) think 16K: fp16 84, W4+KV4 84, W4+KV3 84, W4+KV2 85 (cap 6-7%); knapsack pick @5.155 GiB 74 (-10 [-17,-3], cap 17%), gr… |
| 2026-12-10T07:00 | [E-0084](experiments/E-0084/) | **done** | none /  | Hybrid 4B KV comparator, GSM8K 300 (development), thinking 16K sampled: KV4 .803, KV3 (a2k3) .840, KV2 + KV4 on layers 27,31 (a2mix, 2.5 b) .763, KV2 .690. Cap… |
| 2026-12-10T06:35 | [E-0086](experiments/E-0086/) | **done** | none / unscorable | Hybrid 4B W4, GSM8K 300, thinking 16K sampled: AWQ scale only (no clip, no GPTQ) .820 = W4 AWQ+GPTQ .807 (+.013 [-.030,.053]) = BF16 .827; AWQ + asymmetric cli… |
| 2026-12-10T04:42 | [E-0082](experiments/E-0082/) | **done** | none /  | Feasibility of a KV-exposure term in the state-bit allocation (4B, 64 dev documents): at GGA@44's widths the KV-removable tail is ~0 in all 24 layers; re-alloc… |
| 2026-12-10T03:35 | [E-0081](experiments/E-0081/) | **done** | none /  | User question: W4 with AWQ asymmetric clipping (no GPTQ, clip on every linear) vs the hybrid W4 (AWQ scale + GPTQ), 4B, KV4 + PACE48: short greedy +.023 [-.007… |
| 2026-12-10T03:15 | [E-0080](experiments/E-0080/) | **done** | none /  | Measured packed peak (4B, streaming prefill): KV4->KV2 saves 7.99 of 8.00 projected GiB at 128K x16; peaks 71.3 / 27.3 / 19.3 GiB for KV16 / 4 / 2 with FP32 st… |
| 2026-12-10T03:15 | [E-0079](experiments/E-0079/) | **done** | none /  | Priced-PARK facts for C-0160 (4B, 32 fixed long traces): gate rule fails 4 of 5 conditions. KV2 excess NLL at 8K .0122 [.0094,.0151]; 2-bit reads of clean rows… |
| 2026-12-10T02:26 | [E-0070](experiments/E-0070/) | **hold** | hold / hold | 4B, 345 documents: after a 4-bit layer-0 GDN state error is released, a tail persists at 20-40 half-lives on both sources, and repairing only the historical at… |
| 2026-12-10T02:06 | [E-0076](experiments/E-0076/) | **done** | none / unscorable | Audit of the W2 / W3 menu (supersedes the 02:02 line). W4 alone meets the registered point-estimate rule on these 300 items; W3 AWQ-clip misses by 5 thinking a… |
| 2026-12-10T02:02 | [E-0076](experiments/E-0076/) | **done** | none /  | W2 / W3 on 4B with KV4 + PACE48 (user direction). Use rule: no arm within .05 of W4 -> menu W4 only. Thinking 16K: W4 .807, W3 AWQ-clip .740 (-.067 [-.107,-.02… |
| 2026-12-10T01:08 | [E-0068](experiments/E-0068/) | **done** | none / unscorable | Audit of the T-4 comparator table (supersedes the 12-09 'audit not run' line). Verified: KV2 vs KV4 at fixed W4 + S8EF, 4B thinking 16K: -11.3 pp [-16.6, -6.1]… |
| 2026-12-10T00:50 | [E-0078](experiments/E-0078/) | **done** | none /  (override) | Feasibility, exploratory (run after Q-017 overrode a gate stop on seen data). 4B W4 + PACE48, 120 hard MATH, one seed: progressive KV4->KV2 at 8K .433 vs stati… |
| 2026-12-10T00:35 | [E-0077](experiments/E-0077/) | **done** | none /  | Priced-PARK fact (E-0068 stored 4B thinking-16K outputs): on GSM8K problems unfinished at 8K in both arms, KV4 minus KV2 accuracy = +0.274 [0.161, 0.403] (n=62… |
| 2026-12-09T23:50 | [E-0074](experiments/E-0074/) | **done** | none /  | Feasibility (4B, MATH train dev 100, 8K, 5.78 b): giving the extra state bits to the SLOW-time-constant heads (S) beats giving them to the fast heads (F) by .1… |
| 2026-12-09T23:25 | [E-0075](experiments/E-0075/) | **done** | none /  | Feasibility (4B, E-0067 BF16 dev traces split A/B): the loss-weighted second-order score disputes 45% of heads vs GGA's diagonal cost and changes the 4.75-b pi… |
| 2026-12-09T21:55 | [E-0073](experiments/E-0073/) | **done** | none /  | Feasibility (4B, 78 BF16 closing traces): stop-position score (drop of log p(</think>) at BF16's closing position) has the wrong sign for several codecs (GGA+P… |
| 2026-12-09T21:40 | [E-0068](experiments/E-0068/) | **done** | none /  | T-4 comparator table (Qwen3.5-4B, Q-014; 300 GSM8K, 100/retrieval task): W4 (AWQ+GPTQ) + KIVI KV4 costs little (think 16K -.02 ns; nothink greedy -.03) whateve… |
| 2026-12-09T20:20 | [E-0072](experiments/E-0072/) | **done** | none /  | Feasibility (4B GSM8K train dev 100, 8K): uniform fixed-width state collapses — rtn6 .05, weyl6 .06 (loops .64), rtn7 .09, weyl7 .39 (loops .53); anchored pers… |
| 2026-12-09T17:10 | [E-0067](experiments/E-0067/) | **done** | none /  | Feasibility (4B, GSM8K train dev 100): all 3 conditions met at 8K (fp cap .23; gga+pw-rtn - gga-rtn +.15 (19/4); fp - gga-weyl +.17; 300x6 arms 16 GPU-h at 8K,… |
| 2026-12-09T16:15 | [E-0069](experiments/E-0069/) | **done** | none /  | Feasibility (2B, 64 dev docs): layer-0 4-bit state released at 1024 leaves a tail (+0.0153 nats lo95 +0.008 at 5.8-7.7 effective half-lives); swapping only the… |
| 2026-12-09T13:50 | [E-0066](experiments/E-0066/) | **done** | none /  | Protocol check: no thinking cap gets BF16 caps <= 10% (2B .33 at 32K; 4B .12 at 32K, .18 at 16K). Non-thinking 1K: 2B .79 greedy / .61 sampled, 4B .93 / .87. K… |
| 2026-12-09T13:20 | [E-0064](experiments/E-0064/) | **hold** | hold / hold | 4B (decides): R=0.80 [0.63,1.01] Weyl-8 recovers EF-8's gain over RTN-8 but caps more (0.580 vs 0.513+0.05) -> HOLD; parser item 1001 credited -> R=0.79. 2B: R… |
| 2026-12-09T11:40 | [E-0065](experiments/E-0065/) | **done** | none /  | Feasibility for C-0152 (Qwen3.5-2B, KV only, GSM8K-train dev 100, 4096 cap): (a) FP-KV2 gap +0.12 greedy/sampled (lower bounds 0.04); (b) KIVI K groups share D… |
| 2026-12-09T10:50 | [E-0062](experiments/E-0062/) | **done** | none / unscorable | T-1 ground truth on gs15 (Qwen3-8B, E-0022 pool: 42 configs + fp16, 6 HELMET tasks x 100 items, AWQ table). Reproduces A100 rankings (Kendall 0.80-0.95 per tas… |
| 2026-12-09T10:00 | [E-0061](experiments/E-0061/) | **done** | none / unscorable | Engineering matrix, Qwen3.5-2B, standard W (AWQ+GPTQ g128; GDN a/b gates, conv1d, norms, embed, head BF16) x attention KV {16,4,3,2} x state S8EF. MK-NIAH 16K … |
| 2026-12-09T09:55 | [E-0063](experiments/E-0063/) | **done** | none /  | Feasibility for C-0151 (Qwen3.5-4B, state-only, GSM8K-train dev 40, 4096 cap, capped=wrong): conditions met: E-0054 gap recomputed fp-RTN8 0.235 [0.165,0.31], … |
| 2026-12-09T09:35 | [E-0055](experiments/E-0055/) | **hold** | hold / hold | Qwen3-8B HELMET ICL (trec_coarse 175, trec_fine 152, banking77 200, clinic150 200; 727 q x fp16/knapsack/s0le): knapsack-only minus s0le-only correct = +41 (pr… |
| 2026-12-09T16:45 | [E-0057](experiments/E-0057/) | **kill** | kill / kill | Qwen3.5-2B lookup, 200 prompts x 8K / 32K: recurrent-state writeback during ingestion at 4 / 3 / 2 bits (and 3-bit decode-only) leaves 0-1 correct and 96-100% … |
| 2026-12-09T16:35 | [E-0060](experiments/E-0060/) | **done** | unscorabl… / unscorable | Anchor check (r1, local stored outputs): Qwen3-8B 5.762 knap7 + 3 band draws x {json_kv, kilt_nq, kilt_hotpotqa, icl_banking77} x 100 + FP16 ICL 50, A100 store… |
| 2026-12-09T15:40 | [E-0054](experiments/E-0054/) | **done** | unscorabl… / unscorable | Hybrid baselines on our stack (audit_2 pass after audit_1 fail on labels). HybridQuant reproduces on Qwen3.5-4B: GSM8K fp 0.585 / kv4 0.580 / s8 0.380 / state-… |
| 2026-12-09T14:55 | [E-0058](experiments/E-0058/) | **kill** | kill / kill | Feasibility, Qwen3.5-2B W4 RTN g128 + KIVI K2V4, 200 lookup prompts per length. 8K: excess wrong records +5 [1,10], event-limited (auditor), closes. 32K: +16 [… |
| 2026-12-09T14:20 | [E-0059](experiments/E-0059/) | **done** |  /  | Feasibility of C-0150 (Qwen3.5-2B, W RTN g128, KV/state BF16, 100 items per arm, dev seeds). Base3 gap vs W8: MK-NIAH 16K 21 pp, lookup 8K 64 pp. Pre-attention… |
| 2026-12-09T12:50 | [E-0051](experiments/E-0051/) | **pass** | unscorabl… / unscorable | Packed (E-0048 kernel + HQQ-style 3-bit) vs fake quant, Qwen3-8B 8 allocations + Llama-3.1-8B 12 KIVI settings (2/3/4 bit x g32/g128 x ThinK): J identical on a… |
| 2026-12-09T12:45 | [E-0056](experiments/E-0056/) | **hold** | hold / hold | Qwen3-8B 16K json_kv, 10 E-0022 allocations x 100 fresh prompts: 297 copy divergences. Restoring W_q/W_k of 16 FP16-selected retrieval heads (qkS) 0.485 vs sam… |
| 2026-12-09T10:30 | [E-0044](experiments/E-0044/) | **kill** | kill / kill | Qwen3-8B 16K json_kv, 10 allocations x 100 prompts at 5.155/5.762: 301 eligible first-divergence events (299 excl. smoke-reused prompts); byte-matched targeted… |
| 2026-12-09T10:10 | [E-0038](experiments/E-0038/) | **kill** | kill / kill | Qwen3-8B 5.762 GiB, gs15 tf5 re-measure: the dependency-guided and the matched (permuted-dependency) searches both locked dep6 (complete-window JSD 0.03328); a… |
| 2026-12-09T08:30 | [E-0053](experiments/E-0053/) | **done** |  /  | Feasibility of C-0147 (no predictions). Holds for the pooled 4-task ICL knapsack-vs-s0le contrast at 5.762 (net +35 unique items, R17); vs FP16 only +21 pooled… |
| 2026-12-09T08:25 | [E-0049](experiments/E-0049/) | **kill** | kill / kill | Qwen3.5-4B recurrent state, 200 MATH-500 thinking traces, teacher-forced: at exactly equal stored bytes (4.25 bits/value incl. scales + 32 FP16 pivots) GGA - u… |
| 2026-12-09T07:20 | [E-0052](experiments/E-0052/) | **abandoned** |  /  | engineering (aqrl_main tooling) superseded by D-041: the PI runs inside a gs15 container with local GPUs and no docker; all runs ended abandoned |
| 2026-12-09T07:10 | [E-0050](experiments/E-0050/) | **kill** | kill / kill | Qwen3.5-4B recurrent state at equal bytes, 300 fresh MATH-500 items: DIR4-GGA4 greedy acc -0.140 [-0.182,-0.099] (15 vs 57 correct; of 44 lost items 40 became … |
| 2026-12-09T00:16 | [E-0049](experiments/E-0049/) | **win** | promote / unscorable | Feasibility (redesign): GGA made faithful (STEPQuant dual-axis quantizer g32, 32 FP16 pivots, {4,6,8} menu at 6 bits, 32x2048 calibration); allocation within ~… |
| 2026-12-08T22:50 | [E-0048](experiments/E-0048/) | **done (engin…** |  / unscorabl… (override) | Engineering (D-031/032). Cause of the Qwen2.5 packed-vs-fake gap: raw q.K up to 73k-156k stored unscaled in 16 bit by the old kernel (fp16 max 65,504); the old… |
| 2026-12-08T22:30 | [E-0047](experiments/E-0047/) | **hold** | hold / hold | Feasibility (Qwen3.5-4B, Nemotron-3-Nano-4B; 200 lookup prompts 4K/8K/16K). C-0145: state-4bit writeback wrong-record rate 0.030 (6/200, 5 in excess of FP), on… |
| 2026-12-08T11:17 | [E-0046](experiments/E-0046/) | **done** |  /  (override) | Engineering: gs15 lanes ready. tools/gs15 (free_gpus, push, run, status, pull, clean, build_images), site_status end lines; image actquant:tf5-gs15 built on gs… |
| 2026-12-07T16:55 | [E-0035](experiments/E-0035/) | **hold** | kill / hold (override) | Not decisive. The locked whole-response exact match is 0 on all 2,048 calibration and dense responses (verbose answers), so the registered rows cannot separate… |
| 2026-12-04T18:4… | [E-0028](experiments/E-0028/) | **hold** | hold /  | between win and kill, or a row without data: reversal_S_lower95 key_lean vs key_rich = -25.99 (> 10.0: not met); exposure_ratio key_lean = 1.139 (> 2.0: not me… |
| 2026-12-04T18:1… | [E-0032](experiments/E-0032/) | **hold** | hold /  | between win and kill, or a row without data: pooled_concordance_gain passage_order vs measured_J = -0.02174 (> 0.05: not met); pooled_lower95 passage_order vs … |
| 2026-12-04T17:5… | [E-0043](experiments/E-0043/) | **infeasible** | none /  | the run did not pass its audit |
| 2026-12-04T17:3… | [E-0041](experiments/E-0041/) | **hold** | hold /  | between win and kill, or a row without data: robust_extra_record_on_both_traces cross_cap_repair = 0 (> 0.5: not met); neither_trace_has_positive_record_advant… |
| 2026-12-04T17:3… | [E-0036](experiments/E-0036/) | **hold** | hold /  | between win and kill, or a row without data: joint_gain_mask_on joint_vs_simple = 0.5452 (> 0.1: met); joint_gain_mask_off joint_vs_simple = 0.5384 (< 0.05: no… |
| 2026-12-04T17:1… | [E-0040](experiments/E-0040/) | **hold** | hold /  | between win and kill, or a row without data: both_targets_both_traces_save_one_batch cap_gain = 0 (> 0.5: not met); no_target_cell_has_evaluation_lead cap_gain… |
| 2026-12-04T17:0… | [E-0039](experiments/E-0039/) | **kill** | kill /  | kill condition met: macro_delta_upper_pp compound_vs_repaired = 0 (< 2.0: met) |
| 2026-12-04T16:1… | [E-0042](experiments/E-0042/) | **done** | none /  | no win / kill rows in the prereg |
| 2026-12-04T15:0… | [E-0037](experiments/E-0037/) | **kill** | kill /  | kill condition met: transfer_vs_full_ratio_cont p64_k2 = 0.9976 (< 1.03: met) |
| 2026-12-04T14:3… | [E-0030](experiments/E-0030/) | **done** | none /  | no win / kill rows in the prereg |
| 2026-12-04T14:2… | [E-0027](experiments/E-0027/) | **failed** | none /  | the run did not pass its audit |
| 2026-12-04T13:4… | [E-0034](experiments/E-0034/) | **failed** | none /  | the run did not pass its audit |
| 2026-12-04T13:1… | [E-0033](experiments/E-0033/) | **infeasible** | none /  | not runnable as written (admission check) |
| 2026-12-04T13:0… | [E-0031](experiments/E-0031/) | **infeasible** | none /  | not runnable as written (admission check) |
| 2026-12-04T13:0… | [E-0029](experiments/E-0029/) | **done** | none /  | no win / kill rows in the prereg |
| 2026-12-04T12:0… | [E-0025](experiments/E-0025/) | **kill** | kill /  | kill condition met: kill_flag heldout_5.762 = 1 (> 0.5: met) |
| 2026-12-04T11:4… | [E-0022](experiments/E-0022/) | **kill** | kill /  | kill condition met: c0038_refuted_flag band_uniform = 1 (> 0.5: met) |
| 2026-12-04T09:5… | [E-0026](experiments/E-0026/) | **infeasible** | none /  | the run did not pass its audit |
| 2026-12-04T07:5… | [E-0024](experiments/E-0024/) | **done** | none /  | no win / kill rows in the prereg |
| 2026-12-04T06:4… | [E-0023](experiments/E-0023/) | **done** | none /  | no win / kill rows in the prereg |
| 2026-12-04T03:4… | [E-0021](experiments/E-0021/) | **win** | promote /  | every win condition met: feasible_target_count hard_cap_grid vs archived_grid = 2 (> 1.5: met) |
| 2026-12-04T03:0… | [E-0020](experiments/E-0020/) | **infeasible** | none /  | the run did not pass its audit |
| 2026-12-04T00:0… | [E-0019](experiments/E-0019/) | **abandoned** |  /  | pre-run check: The audited E-0019 run already found higher projected error for the knapsack than for s0le at both target budgets, resolving the registered test… |
| 2026-12-04T00:0… | [E-0017](experiments/E-0017/) | **abandoned** |  /  | E-0017's own preregistered gate cancels it when E-0012 falsifies C-0042, which the audited E-0012 result did, so ranking a uniform pool by shuffle agreement wo… |
| 2026-12-04T00:0… | [E-0014](experiments/E-0014/) | **abandoned** |  /  | pre-run check: E-0014’s 10,000-replicate rerun completed and reproduced the earlier results, leaving no registered support rule met. |
| 2026-12-04T00:0… | [E-0013](experiments/E-0013/) | **failed** |  /  |  |
| 2026-12-04T00:0… | [E-0008](experiments/E-0008/) | **abandoned** |  /  | cancelled by the PI |
| 2026-12-04T00:0… | [E-0007](experiments/E-0007/) | **abandoned** |  /  | never run (engine era); superseded |
| 2026-12-04T00:0… | [E-0006](experiments/E-0006/) | **abandoned** |  /  | cancelled by the PI |
| 2026-12-04T00:0… | [E-0005](experiments/E-0005/) | **abandoned** |  /  | cancelled by the PI |
| 2026-12-04T00:0… | [E-0001](experiments/E-0001/) | **abandoned** |  /  | stopped by the PI 12-03 after one failed audit round; preregistered outcome I (no HELMET-200 grid verdict exists); fresh-cluster counts kept as context (engine… |
| 2026-12-03T18:5… | [E-0018](experiments/E-0018/) | **infeasible** |  /  |  |
| 2026-12-03T06:3… | [E-0015](experiments/E-0015/) | **done** |  /  |  |
| 2026-12-03T06:3… | [E-0002](experiments/E-0002/) | **failed** |  /  |  |
| 2026-12-03T06:2… | [E-0016](experiments/E-0016/) | **done** |  /  |  |
| 2026-12-03T06:0… | [E-0011](experiments/E-0011/) | **done** |  /  |  |
| 2026-12-03T06:0… | [E-0009](experiments/E-0009/) | **failed** |  /  |  |
| 2026-12-03T05:5… | [E-0012](experiments/E-0012/) | **done** |  /  |  |
| 2026-12-03T05:4… | [E-0003](experiments/E-0003/) | **done** |  /  |  |
| 2026-12-03T05:4… | [E-0004](experiments/E-0004/) | **done** |  /  |  |
| 2026-12-03T05:3… | [E-0010](experiments/E-0010/) | **done** |  /  |  |

## Theses (process/theses.md)

- T-1 · What a search metric must measure to reflect each benchmark (benchmark-free dropped 12-09) · active, Transformer priority (user 12-09, CHARTER §2a: score first, search method built on it) · opened 2026-12-07
- T-2 · Why a structured per-layer allocation beats search at equal memory · active · opened 2026-12-07
- T-3 · Do axis couplings and context length change which allocation is best · active · opened 2026-12-07
- T-4 · What has to be kept precise when part of the memory is recurrent state · active (CHARTER §1 main topic, user 12-09) · opened 2026-12-08

## Experiments in flight

| ID | Title | Estimand | Code | Review | Lock | Report | Verdict (computed) | Audit | Jobs |
|---|---|---|---|---|---|---|---|---|---|
| [E-0164](experiments/E-0164/) |  |  |  | – | – | running | – | – | 0 |
| [E-0163](experiments/E-0163/) |  |  |  | – | – | – | – | – | 65 |
| [E-0162](experiments/E-0162/) |  |  |  | – | – | p1 | – | – | 0 |
| [E-0161](experiments/E-0161/) |  |  |  | – | – | p1 | – | – | 27 |
| [E-0160](experiments/E-0160/) |  |  |  | – | – | p1 | – | – | 57 |
| [E-0159](experiments/E-0159/) |  |  |  | – | – | p1 | – | – | 40 |
| [E-0158](experiments/E-0158/) |  |  |  | – | – | – | – | – | 7 |
| [E-0157](experiments/E-0157/) |  |  |  | – | – | – | – | – | 17 |
| [E-0156](experiments/E-0156/) |  |  |  | – | – | – | – | – | 69 |
| [E-0155](experiments/E-0155/) |  |  |  | – | – | – | – | – | 25 |
| [E-0154](experiments/E-0154/) |  |  |  | – | – | done | – | – | 53 |
| [E-0153](experiments/E-0153/) |  |  |  | – | – | – | – | – | 0 |
| [E-0152](experiments/E-0152/) |  |  |  | – | – | done | – | – | 0 |
| [E-0151](experiments/E-0151/) |  |  |  | – | – | ready | – | – | 0 |
| [E-0150](experiments/E-0150/) |  |  |  | – | – | – | – | – | 0 |
| [E-0149](experiments/E-0149/) |  |  |  | – | – | ready | – | – | 0 |
| [E-0148](experiments/E-0148/) |  |  |  | – | – | – | – | – | 0 |
| [E-0145](experiments/E-0145/) |  |  |  | – | – | done | – | – | 8 |
| [E-0142](experiments/E-0142/) |  |  |  | – | – | – | – | – | 1 |
| [E-0140](experiments/E-0140/) |  |  |  | – | – | – | – | – | 56 |
| [E-0139](experiments/E-0139/) |  |  |  | – | – | – | – | – | 5 |
| [E-0138](experiments/E-0138/) |  |  |  | – | – | – | – | – | 25 |
| [E-0137](experiments/E-0137/) | E-0137 — D1 confirmation at 93 MB |  |  | ✓ | ✓ | ready | – | – | 26 |
| [E-0136](experiments/E-0136/) | E-0136 — state-only allocation: OUR DP head-mixed state plan vs GGA+P… |  |  | – | – | – | – | – | 23 |
| [E-0135](experiments/E-0135/) | E-0135 — First test, batch 261215-1152-headroom K3: recurrent-write t… |  |  | – | – | – | – | – | 1 |
| [E-0134](experiments/E-0134/) | E-0134 — First test, batch 261215-1152-headroom K1: response-fitted c… |  |  | – | – | – | – | – | 8 |
| [E-0133](experiments/E-0133/) | E-0133 — PARK feasibility check for C-0166 (batch 261215-0852-jointwi… |  |  | – | – | – | – | – | 0 |
| [E-0132](experiments/E-0132/) | E-0132 — First test, batch 261215-0852-jointwin K2: length-integrated… | (question) does pricing each DP-front plan by the eviction … |  | – | – | – | – | – | 10 |
| [E-0131](experiments/E-0131/) | E-0131 — First test, batch 261215-0400-motivation K2: should the KV d… |  |  | – | – | – | – | – | 0 |
| [E-0130](experiments/E-0130/) | E-0130 — First test, batch 261215-0400-motivation K1: compress the RU… |  |  | – | – | – | – | – | 4 |
| [E-0129](experiments/E-0129/) | E-0129 — motivation study for joint KV x recurrent-state quantization… |  |  | – | – | – | – | – | 0 |
| [E-0128](experiments/E-0128/) | E-0128 — ONE multi-objective search over joint KV x state plans (Pare… |  |  | – | – | – | – | – | 433 |
| [E-0127](experiments/E-0127/) | E-0127 — one cap- and length-agnostic joint downgrade ladder (KV unit… |  |  | – | – | – | – | – | 7 |
| [E-0126](experiments/E-0126/) | E-0126 — packed KV x state engine for JOINT plans, speed to >= 6,000 … |  |  | – | – | – | – | – | 146 |
| [E-0125](experiments/E-0125/) | E-0125 — why the state fake-quant arms run at ~1,000-1,400 tok/s on v… |  |  | – | – | – | – | – | 4 |
| [E-0124](experiments/E-0124/) | E-0124 — joint KV x state plan search per cap (probe container, no ve… |  |  | – | – | – | – | – | 44 |
| [E-0123](experiments/E-0123/) | E-0123 — PARK feasibility check for batch 261214-1800-method K2 (stat… |  |  | – | – | – | – | – | 13 |
| [E-0122](experiments/E-0122/) | E-0122 — does the long-horizon JSD score transfer to non-benchmark tr… |  |  | – | – | – | – | – | 55 |
| [E-0121](experiments/E-0121/) | E-0121 — KV {4,3,2} + mixed-precision KV x state plan surface (probe … |  |  | – | – | – | – | – | 30 |
| [E-0120](experiments/E-0120/) | E-0120 — PARK check (breadth K2): does a KV-read error written into t… |  |  | – | – | – | – | – | 11 |
| [E-0119](experiments/E-0119/) | E-0119 — PARK feasibility pilot (twin K1): can FP32 recurrent state c… |  |  | – | – | – | – | – | 13 |
| [E-0118](experiments/E-0118/) | E-0118 — does the KV-vs-state trade-off reverse across memory caps? (… |  | small (cap per item from the formula into run111b reservation; PK + SnapKV-D fallback = vllm111 PK path + vllm113 eviction hook, copied) | – | – | – | – | – | 251 |
| [E-0117](experiments/E-0117/) | E-0117 — PARK feasibility check (no verdict): does a joint (state hea… |  |  | – | – | – | – | – | 28 |
| [E-0116](experiments/E-0116/) | E-0116 — Breadth or depth on the hybrid at fixed bytes: calibrated ev… | item-clustered paired difference in within-16,384-token cor… | new (E-0113 eviction runner, byte audit) | ✓ | – | – | – | – | 9 |
| [E-0115](experiments/E-0115/) | E-0115 — calibration + precision pilot for the evict+quantize vs PK q… |  |  | – | – | – | – | – | 5 |
| [E-0114](experiments/E-0114/) | E-0114 — Breadth or depth on the hybrid at fixed bytes: calibrated ev… | item-clustered paired difference in within-16,384-token cor… | new (E-0113 eviction runner, byte audit) | ✓ | – | – | – | – | 0 |
| [E-0113](experiments/E-0113/) | E-0113 — engineering readiness (no verdict): decode-time KV eviction … |  |  | – | – | – | – | – | 20 |
| [E-0112](experiments/E-0112/) | E-0112 — PARK check (CPU, zero GPU): admission upper bound of early G… |  |  | – | – | done | – | – | 0 |
| [E-0111](experiments/E-0111/) | E-0111 — method contest: reservation-derived late state switch (fp32 … |  |  | ✓ | ✓ | running | – | pass (kill) | 21 |
| [E-0110](experiments/E-0110/) | E-0110 — PARK check (<= 2 GPU-h per kit 616e7e0): late whole-state sw… |  |  | – | – | ready | – | – | 14 |
| [E-0109](experiments/E-0109/) | E-0109 — GGA+PW state at other bit budgets (quick test; user 12-13 04… | (question) does re-planning GGA at a larger integer budget … |  | – | – | running | – | – | 5 |
| [E-0108](experiments/E-0108/) | E-0108 — joint KV x recurrent-state allocation by length on the vLLM … |  |  | – | – | ready | – | – | 48 |
| [E-0107](experiments/E-0107/) | E-0107 — a fast length-resolved screen: teacher-forced dNLL by positi… |  |  | – | – | running | – | – | 13 |
| [E-0106](experiments/E-0106/) | E-0106 — length-resolved cost of KIVI g128 low-bit KV vs recurrent-st… | per (task, bin), paired mean score difference of each step … |  | – | – | smoke_pending | – | – | 81 |
| [E-0105](experiments/E-0105/) | Preregistration — E-0105: Is recurrent-state compression damage recov… | (question) On items where a GGA+PW-compressed state makes t… | small-to-new (engine98i: per-row state codec switch at generated step t; re-prefill continuation runner) | – | – | running | – | – | 14 |
| [E-0104](experiments/E-0104/) | E-0104 — measurement: how KV quantization (and state compression) tur… |  |  | – | – | done_exec_1 | – | – | 0 |
| [E-0103](experiments/E-0103/) | E-0103 — PoC (PI-21): does a termination-hazard calibration score ran… |  |  | – | – | – | – | – | 0 |
| [E-0102](experiments/E-0102/) | E-0102 — PoC (PI-20): does promoting recent-KV precision at loop onse… |  |  | – | – | – | – | – | 0 |
| [E-0099](experiments/E-0099/) | E-0099 — benchmark suite beyond MATH: long-input and long-output task… |  | small (scorer fixes; the Tmax fix in every engine; RULER scorer import fix; launch glue). | ✓ | – | done | – | – | 54 |
| [E-0098](experiments/E-0098/) | E-0098 — G-31 baseline table at fixed W4: published KV / state method… | per method, accuracy (and cap rate) on 400 MATH L3-5 items … | new (ports of published allocators / codecs into engine97; fake-path fallbacks). | ✓ | ✓ | running | – | – | 205 |

## Idea board: earlier ideas not tested yet (taking one up = a candidate for the value gate)

| Claim | Kind | Status | Gate class | Title |
|---|---|---|---|---|
| | | | | (13 older ones not shown: knowledge/claims.jsonl) |
| C-0179 | solution | parked | not gated | State widths priced by recall information lost against the memory's own interference |
| C-0178 | solution | parked | not gated | State widths priced by loss of history-dependent stopping (balanced miss + false-stop risk) |
| C-0177 | solution | hypothesized | not gated | Finite-width answer-risk selection of a state-width exchange after a replay screen (coupled first-disagreemen… |
| C-0176 | solution | hypothesized | not gated | First-order (TV) state allocation objective vs squared Eq. 8 |
| C-0175 | solution | hypothesized | not gated | State error priced through KV codec group metadata (step/offset) at K3 |
| C-0174 | solution | hypothesized | not gated | Finite attention read-response reranking of state precision at quantized KV (beyond first-order deployed Eq. … |
| C-0173 | solution | hypothesized | not gated | Deployed re-rounding residual with a scale-move term as the GDN state cost (drr1) |
| C-0172 | solution | hypothesized | not gated | State Eq. 8 costs priced at the deployed K3 KV operating point (OP-Eq8) vs clean Eq. 8 |
| C-0171 | solution | hypothesized | not gated | Length-dependent rate-distortion split law for the joint KV x state budget |
| C-0170 | solution | hypothesized | not gated | KV precision cost from signed task margins under exact attention reweighting |
| C-0169 | solution | hypothesized | not gated | GDN state price = gradient sensitivity x replayed (uncentered) codec injection at the per-head layer output, … |
| C-0168 | hypothesis | hypothesized | not gated | At 7 MB DB7, rebuilding the live low-bit GDN state from stored tokens at t0=4096 recovers long-reasoning accu… |
| C-0164 | hypothesis | hypothesized | not gated | At fixed W4 on hybrid Qwen3.5-4B, the best calibration-frozen published KV/state allocator beats uniform KIVI… |
| C-0161 | hypothesis | hypothesized | not gated | Knapsack with a long-trace drift score (whole-trace teacher-forced dNLL on 16K fp16 reasoning traces) beats t… |
| C-0159 | hypothesis | parked | not gated | Progressive KV precision protects long reasoning through the written text, not the cache history |
| C-0158 | hypothesis | parked | not gated | Loss-weighted second-order state-error model (cross-time covariance, erasure bias, scale feedback) beats GGA'… |
| C-0157 | hypothesis | parked | not gated | Low-bit state damage to hybrid reasoning sits in short-time-constant GDN heads |
| C-0156 | hypothesis | parked | not gated | Stopping-decision sensitivity prices hybrid W/KV/state components better than whole-sequence gradients |
| C-0155 | hypothesis | parked | not gated | GDN state failure below 8 b = rounding bias x scale-state feedback; zero-byte fix of both at 6 b |
| C-0154 | hypothesis | parked | not gated | Hybrid upstream state error lives as long as the attention KV it corrupts |
| C-0153 | hypothesis | parked | not gated | Zero-byte Weyl dither vs buffered state codecs (PW-S8 / PACE) at ~4-5 b on GDN |
| C-0141 | hypothesis | parked | not gated | Joint value screen beats independent-head screen |
| C-0140 | solution | hypothesized | not gated | One-edit repair from larger cap |
| C-0139 | solution | hypothesized | not gated | Batch gain at deployment caps |
| C-0137 | problem | open | not gated | Verify simulated and packed operand parity |
| C-0136 | problem | parked | not gated | Shared value errors and allocation ranking |
| C-0123 | hypothesis | parked | incremental | Pruning deletes rotated K-quantization noise |
| C-0121 | hypothesis | hypothesized | not gated | Passage-order evidence predicts allocation rank |
| C-0120 | hypothesis | parked | incremental | Feasible allocation coverage improves batch yield |
| C-0117 | problem | open | not gated | Length-transfer gap: the procedure must hold for every lengt |
| C-0116 | problem | open | not gated | Pruning-axis coupling gap: ThinK channel pruning and K/V qua |
| C-0115 | problem | open | not gated | Search-METRIC gap (decision level): every fidelity-to-FP16 r |
| C-0114 | problem | open | not gated | Search-METHOD gap (efficiency): 162/200 stage-2 batches impr |
| C-0113 | hypothesis | hypothesized | not gated | Key packing reverses allocation order |
| C-0109 | problem | open | not gated | Trace weight-dependent ThinK mask turnover |
| C-0108 | problem | open | not gated | Shared key scales and allocation ranking |
| C-0103 | hypothesis | parked | superficial | Low-bit weight base floors UUID retrieval |
| C-0101 | hypothesis | parked | not gated | Apparent redundancy gain is nearest-copy recency |
| C-0100 | hypothesis | parked | not gated | Redundancy rescues all allocations equally |
| C-0099 | hypothesis | parked | not gated | Second copy reverses allocation ranking |
| C-0098 | problem | parked | not gated | Redundant evidence and allocation ranking |
| C-0093 | problem | open | not gated | Reconcile shuffle experiment audit status |
| C-0091 | problem | open | not gated | Verify verdict cache commit boundary |
| C-0090 | problem | open | not gated | Classify stored answer failures |
| C-0089 | problem | open | not gated | Inventory upgrade-compatible allocation pairs |
| C-0076 | question | open | not gated | Lookup answers lack identifiable records |
| C-0072 | hypothesis | parked | not gated | Energy orderings disagree across spaces |
| C-0071 | hypothesis | parked | incremental | Competitor projection merely tracks total error |
| C-0063 | hypothesis | parked | not gated | Knapsack error grows more slowly with context |
| C-0062 | hypothesis | parked | not gated | Extreme observations determine total error |
| C-0061 | hypothesis | parked | not gated | Document sampling obscures energy orderings |
| C-0060 | hypothesis | parked | not gated | Confidence strata explain pooled projection |
| C-0059 | hypothesis | parked | not gated | Protection spans shared plausible tokens |
| C-0058 | hypothesis | parked | not gated | Protection follows the leading token |
| C-0057 | hypothesis | parked | not gated | Current competitors receive extra protection |
| C-0056 | hypothesis | parked | superficial | Retrieval contributes little at target budgets |
| C-0055 | hypothesis | parked | incremental | Payload copy corrupted after correct record |
| C-0054 | hypothesis | parked | incremental | Position-dependent access captures retrieval queries |
| C-0053 | hypothesis | parked | not gated | Archived winner more shuffle-stable on same items |
| C-0052 | hypothesis | parked | not gated | Shuffle agreement ranks a uniform configuration pool |
| C-0049 | hypothesis | parked | not gated | Shuffle agreement gap re-reads FP16 fidelity |
| C-0048 | hypothesis | parked | not gated | Compression flips close FP16 decisions symmetrically |
| C-0047 | hypothesis | parked | not gated | Knapsack wins by preserving FP16-correct answers |
| C-0046 | hypothesis | parked | not gated | Knapsack sits in the far tail |
| C-0045 | hypothesis | parked | not gated | Early stopping after a correct prefix |
| C-0044 | hypothesis | parked | not gated | Compressed model returns obsolete value |
| C-0043 | hypothesis | parked | incremental | Compressed keys collide in retrieval |
| C-0041 | hypothesis | parked | not gated | Compression corrects FP16 reference errors |
| C-0040 | hypothesis | parked | incremental | Module precision thresholds cause benchmark damage |
| C-0037 | hypothesis | parked | superficial | Memory miscounting inflates knapsack advantage |
| C-0036 | question | open | not gated | Six-task subset reproduces eight-family contrasts |
| C-0035 | question | open | not gated | Opposing key/weight precision rankings exist |
| C-0034 | hypothesis | parked | incremental | Key precision predicts retrieval loss |
| C-0032 | hypothesis | parked | incremental | Calibration draw changes paired advantage |
| C-0030 | hypothesis | parked | incremental | Independent candidates share item failures |
| C-0029 | hypothesis | parked | superficial | Inferred demonstrations hide fresh clusters |
| C-0028 | hypothesis | parked | superficial | Alias handling or incidental substring matches produced the archived knapsack RAG advantage. |
| C-0027 | hypothesis | parked | incremental | At a given target budget, more knapsack generations than s0le generations assert the correct RAG entity under… |
| C-0026 | hypothesis | parked | incremental | The TREC coarse gain arises from question-dependent log-odds changes that preserve within-pair ordering (neit… |
| C-0025 | hypothesis | parked | incremental | Compression allocation improves within-pair question ordering (class discrimination) on TREC coarse relative … |

Graveyard entries with a revive condition (check whether it is now met): G-0150 (The E-0014 audit passes (then mark C-0047 refuted per the locked rule), or an A…); G-0151 (A measurement at the benchmark context length (16K tokens) or at scored benchma…); G-0153 (A different, fully specified knapsack-independent generator (not the uniform pe…); G-0155 (Reopen the conclusion about the original locked choices only if an audited corr…); G-0157 (A different frozen boundary set, or a new run with longer response caps, gives …); G-0158 (A measurement at long decode horizons (queries at least 1,000 tokens past the p…); G-0160 (A prospective equal-cost selection trial design exists in which the co-attentio…); G-0161 (A design that fixes per-head output-projection alignment and varies only attent…); G-0162 (A new or planned search method adds per-head value-cache options (for example t…); G-0163 (the analysis shows the kill row misread the result); G-0164 (>= 10% excess wrong-record rate in some state-bit / length / record-count regim…); G-0165 (a direction-preserving allocation that matches GGA's byte budget AND its per-he…); G-0166 (a dependency score that changes the locked pick (different arch hash) at a cap …); G-0167 (a targeted key component (any subspace) that alone recovers >=0.5 of copy diver…); G-0168 (a regime (allocation / layer class, e.g. layer-23-like groups where weights 0.6…); G-0169 (a state codec that keeps answers well-formed (>= 90% parsable) at <= 4 bits and…); G-0170 (a free-running (not fixed-text) effect of early KV writes isolated from text at…); G-0171 (a score that predicts termination (capped vs finished) per allocation, or a tie…); G-0172 (a ring restricted to fast-decay heads (a < 0.9) with bytes moved from slow head…); G-0179 (a frozen per-head forecast that disagrees with both Eq. 8 and C_w on a feasible…)

## Claims

**supported** (2): C-0073 Grid comparator exceeds memory cap; C-0142 Current search has no per-head value screen

**refuted** (8): C-0031 Repeated queries narrow archived intervals; C-0134 Dependency-guided placement at fixed precision counts; C-0144 High-frequency positional key pairs carry the copy pointer; C-0145 Recurrent query blocks cause wrong-record retrieval; C-0146 Update-direction score for state-bit allocation; C-0148 Copy failures enter through retrieval heads' W_q/W_k, not their cache…; C-0162 On the tested Qwen panel, our AWQ clipping harm on long thinking recu…; C-0163 On a hybrid (Qwen3.5-4B), knapsack over per-attention-layer KV widths…

**hypothesized** (21): C-0042 Answer stability under shuffling explains wins; C-0113 Key packing reverses allocation order; C-0121 Passage-order evidence predicts allocation rank; C-0122 Skipped positions improve length-transfer ranking; C-0125 No pruning-quantization coupling at tested settings; C-0126 Pooled allocation coverage improves gain recovery; C-0139 Batch gain at deployment caps; C-0140 One-edit repair from larger cap; C-0151 Zero-byte unbiased state rounding vs error feedback on GDN; C-0161 Knapsack with a long-trace drift score (whole-trace teacher-forced dN…; C-0164 At fixed W4 on hybrid Qwen3.5-4B, the best calibration-frozen publish…; C-0168 At 7 MB DB7, rebuilding the live low-bit GDN state from stored tokens…; C-0169 GDN state price = gradient sensitivity x replayed (uncentered) codec …; C-0170 KV precision cost from signed task margins under exact attention rewe…; C-0171 Length-dependent rate-distortion split law for the joint KV x state b…; C-0172 State Eq. 8 costs priced at the deployed K3 KV operating point (OP-Eq…; C-0173 Deployed re-rounding residual with a scale-move term as the GDN state…; C-0174 Finite attention read-response reranking of state precision at quanti…; C-0175 State error priced through KV codec group metadata (step/offset) at K3; C-0176 First-order (TV) state allocation objective vs squared Eq. 8; C-0177 Finite-width answer-risk selection of a state-width exchange after a …

**observed** (50): C-0083 Archived advantage sits in graded partial-credit items; C-0084 Knapsack worse on every prose error reading; C-0085 Knapsack concentrates more error on competitor directions; C-0086 Primary grid feasibility depends on recount; C-0087 Hard-cap grid scores improve at two labels; C-0088 Hard-cap baselines have unresolved ordering; C-0092 Lookup first-token discordance is preamble-heavy; C-0095 Archived variance sets conditional trial size; C-0097 Qasper abstention by reference stratum; C-0102 3-bit weight base exceeds 5.155 GiB cap; C-0104 Band-uniform draws lose broadly to knapsack; C-0105 Per-task oracle over random pool still loses; C-0106 Random-draw json_kv failures are mostly near-miss copies; C-0107 Random draws ramble to token limit on KILT; C-0112 Selection gains shrink on held-out questions; C-0118 Splices make up 9% of lookup failures; C-0119 No correct answers before cap hits; C-0127 UUID exact-match scorer rejects fp16; C-0128 Uniform placements seldom reach incumbent profiles; C-0129 Full-prompt and transferred ThinK masks equally accurate; C-0130 2-bit keys never chosen under 3-bit cap; C-0131 Window ThinK mask worse at shallow depths; C-0132 Historical score rank beats allocation coverage; C-0133 Cap proximity recovers all archived gain; C-0143 Per-head value bits exist but unused

**open** (25): C-0011 Does a knapsack-independent candidate pool contain a feasible config …; C-0014 What effects can the prospective joint verdict resolve against both b…; C-0015 At fixed target-budget allocations, how much does the AWQ calibration…; C-0016 How do paired wins and losses against FP16 vary across tasks and budg…; C-0019 How does the mix of placeholders, repeats, empty outputs and other fa…; C-0020 Does the TREC coarse accuracy gain include improved within-map class-…; C-0021 Does blinded entity-level adjudication preserve a paired RAG advantag…; C-0035 Opposing key/weight precision rankings exist; C-0036 Six-task subset reproduces eight-family contrasts; C-0074 Complete-answer readout of lookup edge; C-0076 Lookup answers lack identifiable records; C-0089 Inventory upgrade-compatible allocation pairs; C-0090 Classify stored answer failures; C-0091 Verify verdict cache commit boundary; C-0093 Reconcile shuffle experiment audit status; C-0094 What limits fixed-cost joint compression search; C-0108 Shared key scales and allocation ranking; C-0109 Trace weight-dependent ThinK mask turnover; C-0110 Trace wrong-record suffixes in lookup outputs; C-0114 Search-METHOD gap (efficiency): 162/200 stage-2 batches impr; C-0115 Search-METRIC gap (decision level): every fidelity-to-FP16 r; C-0116 Pruning-axis coupling gap: ThinK channel pruning and K/V qua; C-0117 Length-transfer gap: the procedure must hold for every lengt; C-0137 Verify simulated and packed operand parity; C-0138 Trace decisive value-cache migration

**parked** (64): C-0071 Competitor projection merely tracks total error; C-0072 Energy orderings disagree across spaces; C-0098 Redundant evidence and allocation ranking; C-0099 Second copy reverses allocation ranking; C-0100 Redundancy rescues all allocations equally; C-0101 Apparent redundancy gain is nearest-copy recency; C-0103 Low-bit weight base floors UUID retrieval; C-0111 Check answer completion before cap hits; C-0120 Feasible allocation coverage improves batch yield; C-0123 Pruning deletes rotated K-quantization noise; C-0136 Shared value errors and allocation ranking; C-0141 Joint value screen beats independent-head screen; C-0147 Quantization as accidental contextual calibration on class-decision t…; C-0149 Hybrid wrong records come from GDN key producers, not stored K; C-0150 Hybrid retrieval under weight rounding is bought by the pre-attention…; C-0152 KV2 reasoning collapse is a softmax Jensen bias, removable at zero by…; C-0153 Zero-byte Weyl dither vs buffered state codecs (PW-S8 / PACE) at ~4-5…; C-0154 Hybrid upstream state error lives as long as the attention KV it corr…; C-0155 GDN state failure below 8 b = rounding bias x scale-state feedback; z…; C-0156 Stopping-decision sensitivity prices hybrid W/KV/state components bet…; C-0157 Low-bit state damage to hybrid reasoning sits in short-time-constant …; C-0158 Loss-weighted second-order state-error model (cross-time covariance, …; C-0159 Progressive KV precision protects long reasoning through the written …; C-0178 State widths priced by loss of history-dependent stopping (balanced m…; C-0179 State widths priced by recall information lost against the memory's o…

**killed** (9): C-0038 Small pool plus noise hides winners; C-0039 Error projected onto answer-discriminating directions; C-0096 Task-specific allocation gains transfer; C-0124 Transferred query moments beat prompt-tail mask; C-0135 Compound byte-balanced compression exchanges; C-0160 KV2 damage in a hybrid is inherited through written history, relayed …; C-0166 Post-conversion write-vs-refinement exchange at 96 MB: a shared alloc…; C-0167 At 7 MB GDN state, a fixed key basis plus a short ring of recent off-…; C-0180 Coherent rounding loss on the deployed write path orders equal-byte s…

**provisional** (1): C-0165 On hybrid Qwen3.5-4B W4 at 144.83 MB with fp32 state, a calibrated ev…

## Scout batches and the value gate

| Batch (seats) | Codex | Claude | Gate (PASS / MERGE / PARK / REJECT) | Classes | Adopted |
|---|---|---|---|---|---|
| lit-261213-0612-dynalloc | – | – | – | – | 0 |
| 261219-0501-req-YPuy | [1 gaps](scouts/261219-0501-req-YPuy/codex.md) (bridge 1) | – | – | – | 0 |
| 261219-0458-IP4E (claude=literature codex=observations | areas: recurrent state;quantizer scale;limit cycle;switching system;normalization;error propagation
- Plan step: 1219-0445-G_80 S1
- Areas (slice keys): recurrent state; quantizer scale; limit cycle; switching system; normalization; error propagation
- Why now: a new agreed plan names two mechanisms the last batch did not cover, and the last batch closed (tbr1 known; K1 rejected with a reopen condition).
- New fact: the readout norm cancels state-aligned error (first observation lines), one 2-bit head grows to thousands of times its fp32 norm in 7 MB generation (E-0142 p1), and token-branch scoring gives no per-head price (tbr1).
- Question of the plan, verbatim: "Can a benchmark-free model of finite state quantization error change per-head precision decisions and improve capped reasoning accuracy over the strongest applicable published state methods at equal measured runtime memory?"
- What the plan asks of this batch, verbatim: "Cover finite scale feedback and the later-write conversion repair. Use the actual PW-S8 map, drr1 and the prior radial-error rejection. Require a named law, benchmark-free observable, feasible per-head equal-byte exchange distinct from Eq. 8, PACE and C_w, and an upper bound on decision resolution."
- The PW-S8 map (arXiv:2610.39931 section 4.3.2): read; merge the write that leaves the eight-pair queue into the decayed old state; re-encode the old state once with a group scale taken from its current values; store the eight newest pairs.
- Reopen condition of the radial-error rejection, verbatim (Codex gate): "Derive a price for radial error converted by subsequent writes into post-normalization readout error, demonstrate a distinct exchange against both Eq. 8 and C_w as G-0179 requires, and make the deployment decision exclusive against faithful PACE and frozen competitors."
- drr1 (proof review): exact re-rounding bounds hold, and "The new results (Theorem 2's code-reuse bound and step 16's sufficient margins) move no width."
- stb1 / csx1 (records): no norm-type bound certifies any head and width; an energy-growth decomposition is valid but its numbers from captured inputs were not obtained.
- User, verbatim (G-90): "좀 다양한 분야를 고려해서 모델링을 제안해보면 안되나?" / "그니까 양자화 뿐만 아니라 적용할수 있는 모든 분야의 연구 같은데서 가져와볼만한 모델링을 제안하면안되나? quant 쪽만 보지말고" = import modelling from every research field that could apply, not only quantization.
- Goal and row: G-80, state model only (frontier state rows 1-3). KV is out of scope in this batch.
- Fields are open: each scout searches at least four source fields outside machine-learning quantization, reads the primary source of the law it imports, and names field, law, its mapping to state / write / erase / read / width / bytes / generation, the assumption that breaks here, and the nearest existing work in our own area.
- A candidate must contain: an equation in our variables with width inside it, per head; every term obtainable without benchmark items; how it is computed for 768 heads and what that costs; one equal-byte exchange it orders opposite to Eq. 8; the smallest difference its measurement can resolve against the difference that exchange needs; the cheapest check on stored data or a short run.
- Measured, cause open: keeping more state precision only after token 4,096 of unfinished reasoning recovered 29.9 points; reconstruction and later precision changed together (E-0142 p1).
- Families: (a) gradient-weighted allocation (GGA+PW arXiv:2610.39931 Eq. 8); (b) lifetime / observability readout error (STEPQuant 2609.38169, Gramian 2609.30950, window-corrected 2612.12939); (c) decay-based retention (PACE 2610.29545). Excluded: cache eviction and rollout-based selection (user rule; vsp1).
- Constraints (user): no stride 1; no 2-bit-base costs; no head groups in state costs; no eviction; benchmark-free cost, accuracy the verdict; not a gradient cost under a new name; codec and bytes fixed.
- Failures to avoid (measured or proved here): reduces to clamped replay or a weighted readout MSE (rwe1, irl1, lup1); Eq. 8 at another operating point (ops1, E-0144); a generic first-passage or stopping identity that needs a transition kernel nobody can estimate per head (vsp1, cst1, fpt1); rollout values too noisy within 64 GPU-hours (vsp1); a spectral threshold on forced text (layer epidemic); independent-injection error (exact replay is 130-270x smaller); local additive prices that keep Eq. 8's choice (srp1, drr1, tvs1); horizon corrections and 16K traces in Eq. 8 (E-0138, -8.75 and -18.75 points); a price of the state-aligned error before the readout norm cancels it (qphJ K1); a token-branch score, which has no per-head table (tbr1); exact codec bounds that change no width (drr1).
- Measured baseline: DP over GGA 2K Eq. 8 head widths at 7 MB (4.45 bits/value), MATH development 46.7 % (E-0138); Spearman 0.638 on 210 locked pairs, where a perfect score would reach about 0.95 (E-0153 p4). Damage left: about 80 % or more of the accuracy gap between plans is answers that reach the 16,384-token cap (E-0153 p1). The best stored equal-byte plan, P69HG7, scored 53.5 %; its width file is on record (E-0154 plans_resolved.json, gs15). Published methods: the GGA+PW two-stage pivot rule scored 24.2 % against 40.4 % for head DP near 4.45 bits/value (E-0136); PACE is published at 5.03 and 6.44 bits/value and STEPQuant at 4 and 6, neither has a matched-peak run at 4.45 here.) | [1 gaps](scouts/261219-0458-IP4E/codex.md) (bridge 1) | [1 gaps](scouts/261219-0458-IP4E/claude.md) (bridge 1) | [claude](scouts/261219-0458-IP4E/gate_claude.md): 0 / 0 / 1 / 1<br>[codex](scouts/261219-0458-IP4E/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | 0 |
| 261219-0301-qphJ (codex=literature claude=observations | areas: recurrent state; gated deltanet; error propagation; dynamical systems; long generation; reasoning failure
- Plan step: 1219-0246-G_80 S1
- Areas (slice keys): recurrent state; gated deltanet; error propagation; dynamical systems; long generation; reasoning failure
- Why now: new inputs the last batch lacked: E-0155 p2 (replay of whole plans on forced tokens does not settle the order: 0.715 vs 0.638, undecided), an equal-byte pair where forced-token distance and accuracy disagree by 25.6 points, and three more imports closed as known (lup1, fpt1, ops1).
- New fact: E-0155 p2 and E-0144 p2 (observations.md, first lines).
- User, verbatim (G-90): "좀 다양한 분야를 고려해서 모델링을 제안해보면 안되나?" / "그니까 양자화 뿐만 아니라 적용할수 있는 모든 분야의 연구 같은데서 가져와볼만한 모델링을 제안하면안되나? quant 쪽만 보지말고" = import modelling from every research field that could apply, not only quantization.
- Goal and row: G-80, state model only (frontier state rows 1-3). KV is out of scope in this batch.
- Question of the plan, verbatim: "Can a benchmark-free mathematical model of per-head state precision predict and choose allocations that beat the strongest published state allocation methods at equal measured runtime memory?"
- What the plan asks of this batch, verbatim: "Cover closed-loop sensitivity and stochastic error entry/recovery, allowing a stronger distinct mechanism. Require a named law, nearest published competitor, benchmark-free observable, actual per-head width dependence, a feasible equal-byte exchange distinct from Eq. 8, and an upper bound on attainable decision resolution. Reject generic stopping identities, replay reweighting without a new mechanism and direct rollout selectors already covered by vsp1."
- Fields are open: each scout searches at least four source fields outside machine-learning quantization, reads the primary source of the law it imports, and names field, law, its mapping to state / write / erase / read / width / bytes / generation, the assumption that breaks here, and the nearest existing work in our own area.
- A candidate must contain: an equation in our variables with width inside it, per head; every term obtainable without benchmark items; how it is computed for 768 heads and what that costs; one equal-byte exchange it orders opposite to Eq. 8; the smallest difference its measurement can resolve against the difference that exchange needs; the cheapest check on stored data or a short run.
- Failures to avoid (measured or proved here): reduces to clamped replay or a weighted readout MSE (rwe1, irl1, lup1); Eq. 8 at another operating point (ops1, E-0144); a generic first-passage or stopping identity that needs a transition kernel nobody can estimate per head (vsp1, cst1, fpt1); rollout values too noisy within 64 GPU-hours (vsp1); a spectral threshold on forced text (layer epidemic); independent-injection error (exact replay is 130-270x smaller); local additive prices that keep Eq. 8's choice (srp1, drr1, tvs1); horizon corrections and 16K traces in Eq. 8 (E-0138, -8.75 and -18.75 points).
- Measured baseline: DP over GGA 2K Eq. 8 head widths at 7 MB (4.45 bits/value), MATH development 46.7 % (E-0138); Spearman 0.638 on 210 locked pairs, where a perfect score would reach about 0.95 (E-0153 p4). Damage left: about 80 % or more of the accuracy gap between plans is answers that reach the 16,384-token cap (E-0153 p1).
- Measured, cause open: keeping more state precision only after token 4,096 of unfinished reasoning recovered 29.9 points; reconstruction and later precision changed together (E-0142 p1).
- Families: (a) gradient-weighted allocation (GGA+PW arXiv:2610.39931 Eq. 8); (b) lifetime / observability readout error (STEPQuant 2609.38169, Gramian 2609.30950, window-corrected 2612.12939); (c) decay-based retention (PACE 2610.29545). Excluded: cache eviction and rollout-based selection (user rule; vsp1).
- Constraints (user): no stride 1; no 2-bit-base costs; no head groups in state costs; no eviction; benchmark-free cost, accuracy the verdict; not a gradient cost under a new name; codec and bytes fixed.) | [1 gaps](scouts/261219-0301-qphJ/codex.md) (bridge 1) | [1 gaps](scouts/261219-0301-qphJ/claude.md) (bridge 1) | [claude](scouts/261219-0301-qphJ/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261219-0301-qphJ/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2; codex: ; split 0 | 0 |
| 261218-2353-xr3j (claude=literature codex=observations | areas: recurrent state; gated deltanet; kv cache quantization; error propagation; causal mediation; dynamical systems
- Direction: process/decisions_calls/1218-g90-batch
- Areas (slice keys): recurrent state; gated deltanet; kv cache quantization; error propagation; causal mediation; dynamical systems
- Why now: new inputs the last batches lacked: the user's G-90 (every applicable research field, not only quantization); E-0154 (local readout error does not order 7 MB plans better than Eq. 8), E-0153 p5, three imports closed by derivation (irl1, layer epidemic, cst1).
- New fact: E-0154 p1/p2 and E-0153 p5 (observations.md, first lines).
- User, verbatim (G-90): "좀 다양한 분야를 고려해서 모델링을 제안해보면 안되나?" / "그니까 양자화 뿐만 아니라 적용할수 있는 모든 분야의 연구 같은데서 가져와볼만한 모델링을 제안하면안되나? quant 쪽만 보지말고" = import modelling from every research field that could apply, not only quantization.
- Open point 1, STATE first (frontier state rows 1-3, joint row 1; Codex's own choice): whether recurrent-state width changes persist through later KV writes during free-running decoding, and which mathematical model of it orders equal-byte width plans differently from GGA Eq. 8. Codex names causal mediation and nonlinear system identification as source fields.
- Open point 2, KV second (frontier KV rows 1, 4, 7; codec bar row 2): whether late queries reverse the equal-byte K / V width trade during long decoding. Codex names finite-rate vector quantization and nonlinear perturbation theory.
- Fields are open: each scout searches at least four source fields outside machine-learning quantization, far from each other, beyond the ones named, reads the primary source of the law it imports, and names field, law, mapping to state / key / write / erase / read / width / bytes / generation, which assumption breaks here, and the nearest existing work in our own area.
- A candidate must contain: an equation in our variables; every term obtainable without benchmark items; the plan score or price table; a kind of equal-byte exchange it orders opposite to Eq. 8 (state) or to the strongest full K/V rival (KV); the margin against replay noise; the cheapest check on stored data or a short run.
- Failures to avoid (measured or proved here): reduces to clamped replay or a weighted readout MSE (rwe1, irl1); a target that is a convention (irl1); a spectral threshold on forced text, where transmission between layers is triangular; needs occupancy or branch values only answers can give (cst1, vsp1); independent-injection error (exact replay is 130-270x smaller); local additive prices that keep Eq. 8's choice (srp1, drr1, tvs1).
- Measured baseline: DP over GGA 2K Eq. 8, Spearman 0.638 on 210 locked 7 MB pairs (E-0153 p4), 0.90 over a broad plan range; KV: K3V3 uniform beats K4V2 odd layers on one document (E-0151 p1).
- Families: (a) gradient-weighted allocation (GGA+PW arXiv:2610.39931 Eq. 8; KV: MultiAlloc 2610.18642, PM-KVQ 2505.18610); (b) lifetime / observability readout error (STEPQuant 2609.38169, Gramian 2609.30950, window-corrected 2612.12939); (c) query-weighted KV error (DEFECT 2612.22714, AATC 2608.14191).
- Constraints (user): no stride 1; no 2-bit-base costs; no head groups in state costs; no eviction; benchmark-free cost, accuracy the verdict; not a gradient cost under a new name; codec and bytes fixed.) | [1 gaps](scouts/261218-2353-xr3j/codex.md) (bridge 1) | [2 gaps](scouts/261218-2353-xr3j/claude.md) (bridge 2) | [claude](scouts/261218-2353-xr3j/gate_claude.md): 0 / 0 / 0 / 3<br>[codex](scouts/261218-2353-xr3j/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 2; codex: ; split 0 | 0 |
| 261218-2325-req-GKfT | [1 gaps](scouts/261218-2325-req-GKfT/codex.md) (bridge 1) | – | [claude](scouts/261218-2325-req-GKfT/gate_claude.md): 0 / 0 / 2 / 1<br>[codex](scouts/261218-2325-req-GKfT/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2, incremental 1; codex: ; split 0 | 0 |
| 261218-0218-V35K (codex=literature claude=observations | areas: - Areas (slice keys): recurrent state; gated deltanet; linear attention; kv cache quantization; error propagation
- Topics (Codex own choice, 1218-next-axis): resume the STATE model first from the K3 code-flip fact: derive the conditions under which
- Direction: process/decisions_calls/1218-next-axis
- Areas (slice keys): recurrent state; gated deltanet; linear attention; kv cache quantization; error propagation
- Topics (Codex own choice, 1218-next-axis): resume the STATE model first from the K3 code-flip fact: derive the conditions under which
  low-bit repeated quantization of the recurrent state and scale feedback (state error -> attention/KV codes -> later reads) change the
  state allocation order. Frontier state rows (GGA+PW, PACE, STEPQuant, LoReS, Gramian, window-corrected Fisher) all price state error
  first-order and independently of the KV codec.
- Scope: STATE side of D1 (G-81 first); candidates are mathematical models grounded in the newest papers' limits (G-76, G-77); KV only as
  the channel that carries state error; experiments only where the model needs them (D-138).
- New fact: E-0145 p1 (12-18): with real K3 KV writes open, any state injection on L1 h25 / L12 h6 (even 1e-3 of the residual) flips KV codes
  and gives a finite output response ~100x the linear Eq. 8 price, heavy-tailed (top-3 of 32 windows carry 56% / 83%); with K3 off the
  response is linear (ratio 1.03). E-0144: pricing Eq. 8 at the K3 operating point (straight-through) changes only 3-4% of 7 MB widths.
- Closed (do not re-propose): norm / feature-region stability bounds (stb1, G-0173); OP-Eq8 (G-0174); replay re-injection price (srp1);
  per-step re-rounding residual with scale move (drr1, known); write-cancellation vs read factorial on one exchange (C-0174 PARK, SE too large).
WARN: no '- Families:' line in scouts/261218-0218-V35K/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')) | [1 gaps](scouts/261218-0218-V35K/codex.md) (bridge 1) | [2 gaps](scouts/261218-0218-V35K/claude.md) (bridge 2) | [claude](scouts/261218-0218-V35K/gate_claude.md): 0 / 0 / 1 / 2<br>[codex](scouts/261218-0218-V35K/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2, incremental 1; codex: ; split 0 | 0 |
| 261218-0115-req-yYwk | [1 gaps](scouts/261218-0115-req-yYwk/codex.md) (bridge 1) | – | [claude](scouts/261218-0115-req-yYwk/gate_claude.md): 0 / 0 / 1 / 1<br>[codex](scouts/261218-0115-req-yYwk/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2; codex: ; split 0 | 0 |
| 261218-0109-ChTN (claude=literature codex=observations | areas: recurrent state; gated deltanet; linear attention; low-rank; repetition
- Direction: process/decisions_calls/1218-areas
- Areas (slice keys): recurrent state; gated deltanet; linear attention; low-rank; repetition
- Topics (Codex areas + user G-77 "quant 만 보지말고 좀 넓게봐라"): (1) shared value bases / state basis compression (Plane
  2612.02307); (2) periodic rounding and buffered updates (PACE 2610.29545, GGA+PW control); (3) paired-world revision damage
  (2612.13272, 2612.11997); (4) beyond quantization: state compression / pruning / low-rank / eviction, associative-memory and
  dynamical-systems theory of gated delta recurrences, mechanisms of long-CoT repetition and non-termination.
- Scope: STATE side of D1 only (G-65); candidates must be mathematical models or methods grounded in the newest papers' limits
  (G-76); not limited to quantization (G-77).
- New fact: E-0139 p1 (12-18): exact GGA+PW codec replay prices are 0.4-0.7% of one-step rounding prices (130-270x smaller), top-20%
  head sets change 28-33% in layers 6-11; low-movement cells correlate -0.77/-0.82 with the gap. E-0138 C (16K-trace adjoint) priced.
- Families: (a) gradient-weighted mixed-precision state allocation (GGA+PW 2610.39931: GGA@4+PW 69.83 vs STEP@4+PW 63.67 reasoning
  macro, 4B); (b) memory-length / lifetime-corrected importance (2612.12939 corrected 2K Fisher; STEPQuant 2609.38169); (c) forward
  observability-Gramian weights (2609.30950). Excluded: KV-only methods (KIVI, PM-KVQ) for this state-only batch.) | [1 gaps](scouts/261218-0109-ChTN/codex.md) (bridge 1) | [1 gaps](scouts/261218-0109-ChTN/claude.md) (bridge 1) | [claude](scouts/261218-0109-ChTN/gate_claude.md): 0 / 0 / 2 / 0<br>[codex](scouts/261218-0109-ChTN/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2; codex: ; split 0 | 0 |
| 261218-0011-req-Hmqn | [1 gaps](scouts/261218-0011-req-Hmqn/codex.md) (bridge 1) | – | [claude](scouts/261218-0011-req-Hmqn/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261218-0011-req-Hmqn/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | 0 |
| 261217-2354-req-KSlo | [1 gaps](scouts/261217-2354-req-KSlo/codex.md) (bridge 1) | – | [claude](scouts/261217-2354-req-KSlo/gate_claude.md): 0 / 1 / 0 / 1<br>[codex](scouts/261217-2354-req-KSlo/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2; codex: ; split 0 | 0 |
| 261217-2320-oMK7 (codex=literature claude=observations | areas: - Topics (Codex areas, 1218-areas3): (1) how state error reaches the output: observability-Gramian allocation (2609.30950) and
 window-corrected Fisher (2612.12939), frontier state rows 7-8; (2) precision cost under a write policy: periodic writes and buffers
- Direction: process/decisions_calls/1218-areas3
- Areas (slice keys): recurrent state; gated deltanet; linear attention; observability; write policy; low-rank
- Topics (Codex areas, 1218-areas3): (1) how state error reaches the output: observability-Gramian allocation (2609.30950) and
  window-corrected Fisher (2612.12939), frontier state rows 7-8; (2) precision cost under a write policy: periodic writes and buffers
  (PACE 2610.29545), error injection / propagation recursion (STEPQuant 2609.38169), with state-dependent scales and several write paths,
  frontier rows 2-3; (3) structural state compression and residual bit allocation: shared value basis + adaptive residual (Plane
  2612.02307), which later reads see the off-basis error, frontier row 9.
- Scope: STATE side of D1 only (G-81: a state mixed-precision cost model that beats GGA+PW, PACE, STEPQuant, LoReS modeling); candidates
  are mathematical models grounded in the newest papers' limits (G-76, G-77); experiments only where the model needs them (D-138).
- New fact: stb1 (ex-ante low-width blow-up criterion) closed negative 12-18: feature-region intervals 2.8x too wide (E-0143 p1); windowed
  transition-norm bound K_T >= 111 > sqrt(99) on all cells (E-0143 p2); cause note: a 4-bit implementable branch with exact prefill and
  constant decay reaches relative radius a^-t (2.12 at 4,096, 20.1 at 16,384), so the admissible input set cannot exclude repeated
  same-direction injection. srp1 replay price: same choice as Eq. 8 (E-0139 p4). E-0142: fp32 state from 4K +29.9 points over the 7 MB plan.
- Families: (a) gradient-weighted allocation (GGA+PW 2610.39931); (b) lifetime / window-corrected importance (2612.12939, STEPQuant);
  (c) forward observability weights (2609.30950); (d) structural bases (Plane). Excluded: KV-only methods; norm-bound stability criteria (stb1 closed).) | [1 gaps](scouts/261217-2320-oMK7/codex.md) (bridge 1) | [2 gaps](scouts/261217-2320-oMK7/claude.md) (bridge 2) | [claude](scouts/261217-2320-oMK7/gate_claude.md): 0 / 0 / 1 / 2<br>[codex](scouts/261217-2320-oMK7/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2, incremental 1; codex: ; split 0 | 0 |
| 261217-2304-req-h15F | [1 gaps](scouts/261217-2304-req-h15F/codex.md) (bridge 1) | – | [claude](scouts/261217-2304-req-h15F/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261217-2304-req-h15F/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2; codex: ; split 0 | 0 |
| 261217-1904-frontier | [0 gaps](scouts/261217-1904-frontier/codex.md) | [0 gaps](scouts/261217-1904-frontier/claude.md) | – | – | 0 |
| 261217-1851-req-pOCl | [2 gaps](scouts/261217-1851-req-pOCl/codex.md) (bridge 1, lit-open 1) | – | [claude](scouts/261217-1851-req-pOCl/gate_claude.md): 0 / 0 / 1 / 4<br>[codex](scouts/261217-1851-req-pOCl/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 3, incremental 2; codex: ; split 0 | 0 |
| 261216-1044-ABl1 (codex=literature claude=observations | areas: state quantization;sensitivity;linear attention
WARN: no scouts/261216-1044-ABl1/areas.md (frontier row behind each area)
WARN: no '- Families:' line in scouts/261216-1044-ABl1/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')
WARN: observations.md copied unordered (the PI did not prepare scouts/261216-1044-ABl1/observations.md)) | [0 gaps](scouts/261216-1044-ABl1/codex.md) (bridge 1) | [0 gaps](scouts/261216-1044-ABl1/claude.md) | [claude](scouts/261216-1044-ABl1/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261216-1044-ABl1/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2; codex: ; split 0 | 0 |
| 261216-1039-V2Kb (claude=literature codex=observations | areas: cause of gradient-cost vs teacher-forced-JSD state allocation gap in hybrid GDN models (exposure, persistence, precision range, calibration domain)
WARN: no scouts/261216-1039-V2Kb/areas.md (frontier row behind each area)
WARN: no '- Families:' line in scouts/261216-1039-V2Kb/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')) | – | – | – | – | 0 |
| 261216-1019-SkeA (codex=literature claude=observations | areas: hybrid KV x recurrent-state mixed-precision cost models (second-order loss, per-token re-rounding of the state, error accumulation, KV vs state commensurable costs)
WARN: no scouts/261216-1019-SkeA/areas.md (frontier row behind each area)
WARN: no '- Families:' line in scouts/261216-1019-SkeA/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')
WARN: observations.md copied unordered (the PI did not prepare scouts/261216-1019-SkeA/observations.md)) | [1 gaps](scouts/261216-1019-SkeA/codex.md) (bridge 1) | [0 gaps](scouts/261216-1019-SkeA/claude.md) | [claude](scouts/261216-1019-SkeA/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261216-1019-SkeA/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | 0 |
| 261215-1152-headroom-cyp8 (claude=literature codex=observations | areas: Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed; 24 Gated-DeltaNet + 8 full-attention layers); beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input. User D-104/D-106: ONE multi-objective search (no lambda sweep), D-108: no decode replay for scoring.
Question of this batch: every joint / time-varying KV x state plan tried ties the best static (KV width, state plan) cell at equal memory. Where is real headroom left, how large is it (an upper bound measurable from existing rows or a cheap probe), and which method family could capture >= 3 pt at 96-128 MB — or what shows D1 cannot be won by allocation alone (then: what changes the cell itself: codec, eviction policy, token selection, state compression form).
New fact: E-0132 p3 (fresh 120 items x 2 seeds + dev 120 x 3, pooled 240): late switch K3-LS20 (fp32 state until the cap binds, then S20) vs best static: 96 MB +0.8+-1.6 vs K3-S30, 128 MB +0.2+-1.0 vs K3-fp32; the dev +3 pt lead did not replicate. fp32 state is the worst static cell at 96 MB (+6.2+-2.3 for LS20).
New fact: E-0128 p3h DP one-search pick ties best static (96..192 MB: -2.5..+3.3, none at 2 SE); p4 front length ladder loses to K3-LS20 (-8.9 @96, -3.6 @128) because its stage-0 plan quantizes the state; E-0124 lambda picks lose 2.5-7.5 pt. E-0128 p3g: KV x state interaction ~0; additive unit costs rank plan JSD (rho 0.998).
New fact: E-0132 p2: accuracy loss per 1K evicted tokens c = -2.79+-0.28 pt (-5.5 at 96/128 MB); hit-cap rows 17-21 %.
New fact: E-0130 p1: S20 beats fp32 state at 96 MB only through freed pool bytes; E-0129: KV overtakes fp32 state at 4.9-9.3K tokens; per-position JSD of progressive KV grows x103 from 0-2K to 8-16K.
Bytes: KV bytes/token = 2,048 b + 512 (g128); fp32 GDN state 50.33 MB per request, conv 1.18 MB. Noise: per-item SE ~2.4 pt with 2 seeds; 240 pooled items give ~1.0-1.6 pt SE.
Running already (not to propose again): E-0126 p10 packed engine K3-LS20 + state codec kernel.
Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed; 24 Gated-DeltaNet + 8 full-attention layers); beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input. User D-104/D-106: ONE multi-objective search (no lambda sweep), D-108: no decode replay for scoring.
Question of this batch: every joint / time-varying KV x state plan tried ties the best static (KV width, state plan) cell at equal memory. Where is real headroom left, how large is it (an upper bound measurable from existing rows or a cheap probe), and which method family could capture >= 3 pt at 96-128 MB — or what shows D1 cannot be won by allocation alone (then: what changes the cell itself: codec, eviction policy, token selection, state compression form).
New fact: E-0132 p3 (fresh 120 items x 2 seeds + dev 120 x 3, pooled 240): late switch K3-LS20 (fp32 state until the cap binds, then S20) vs best static: 96 MB +0.8+-1.6 vs K3-S30, 128 MB +0.2+-1.0 vs K3-fp32; the dev +3 pt lead did not replicate. fp32 state is the worst static cell at 96 MB (+6.2+-2.3 for LS20).
New fact: E-0128 p3h DP one-search pick ties best static (96..192 MB: -2.5..+3.3, none at 2 SE); p4 front length ladder loses to K3-LS20 (-8.9 @96, -3.6 @128) because its stage-0 plan quantizes the state; E-0124 lambda picks lose 2.5-7.5 pt. E-0128 p3g: KV x state interaction ~0; additive unit costs rank plan JSD (rho 0.998).
New fact: E-0132 p2: accuracy loss per 1K evicted tokens c = -2.79+-0.28 pt (-5.5 at 96/128 MB); hit-cap rows 17-21 %.
New fact: E-0130 p1: S20 beats fp32 state at 96 MB only through freed pool bytes; E-0129: KV overtakes fp32 state at 4.9-9.3K tokens; per-position JSD of progressive KV grows x103 from 0-2K to 8-16K.
Bytes: KV bytes/token = 2,048 b + 512 (g128); fp32 GDN state 50.33 MB per request, conv 1.18 MB. Noise: per-item SE ~2.4 pt with 2 seeds; 240 pooled items give ~1.0-1.6 pt SE.
Running already (not to propose again): E-0126 p10 packed engine K3-LS20 + state codec kernel.
WARN: no '- Families:' line in scouts/261215-1152-headroom-cyp8/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')
WARN: observations.md copied unordered (the PI did not prepare scouts/261215-1152-headroom-cyp8/observations.md)) | [1 gaps](scouts/261215-1152-headroom-cyp8/codex.md) (bridge 1) | [1 gaps](scouts/261215-1152-headroom-cyp8/claude.md) (bridge 1) | [claude](scouts/261215-1152-headroom-cyp8/gate_claude.md): 0 / 0 / 0 / 3<br>[codex](scouts/261215-1152-headroom-cyp8/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 2, incremental 1; codex: ; split 0 | 0 |
| 261215-0852-jointwin (codex=literature claude=observations | areas: joint KV x recurrent-state memory allocation on hybrid linear-attention models: length-adaptive / online / per-request allocation, when joint beats static
# Areas (batch jointwin; facts only)
- Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed; 24 Gated-DeltaNet + 8 full-attention layers); beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input. User D-104/D-106: ONE multi-objective search (no lambda sweep, no per-cap search), DP PoC first. D-108: no decode replay for scoring.
- Question of this batch: where (cap, output length, request mix, time within a generation, per-request adaptivity) can a JOINT KV x state allocation beat the best static (KV width, state plan) cell — and what would show it cannot.
- New fact: E-0128 p3h (dev 120 x 3 seeds, same fast path, exploratory): the one-search DP pick (measured additive unit costs -> one Pareto front, caps = lookups) ties the best static cell: 96 MB @8K 75.6 vs K3-S30 78.1 (-2.5 +- 2.2), 128 80.0 vs K3-fp32 81.4 (-1.4 +- 2.5), 160 83.1 vs 82.8 (+0.3 +- 1.7), 192 85.0 vs 81.7 (+3.3 +- 2.2). No cap separates at 2 SE. At 16K the 96 MB cap has no feasible static plan of the search space.
- New fact: E-0128 p3b/p3g: additive measured unit costs predict plan JSD rank (Spearman 0.998); KV x state pair interaction ~0 (within 4%); same-layer state x state +7..+30%, same-layer KV x KV +9..+18%; a fitted cross-term DP picks plans that measure worse; closed-form propagation costs fail for KV units.
- New fact: E-0130 p1: at 96 MB, head-mixed state S20 beats fp32 state by +6.7 (K3 KV) only through freed pool bytes; K3 fixed beats progressive KV demotion (PK) at every state precision; S20 state kernel at 0.39 of roofline.
- New fact: E-0122 p2: long-horizon JSD on non-benchmark traces ranks cells like accuracy (-0.945); window 8-16K argmin = accuracy argmax in 6/7 caps.
- New fact: E-0129 p1: KV overtakes fp32 state at 4.9K-9.3K tokens; per-position JSD of progressive KV grows x103 from 0-2K to 8-16K, state quantization x1.6; best cell changes across 15 (cap, length) slots (8 winners); separable scores lose only 1.5e-5..4.4e-5 nats/token.
- Bytes: KV bytes/token = 2,048 b + 512 (g128); fp32 GDN state 50.33 MB per request, conv 1.18 MB.
- Running already (not to propose again): E-0128 p2u strided-JSD fidelity; E-0126 p8 engine kernels (state codec, attention).
WARN: no '- Families:' line in scouts/261215-0852-jointwin/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')
WARN: only 7 papers in the slice (< 10): consider a literature reader first) | [1 gaps](scouts/261215-0852-jointwin/codex.md) (bridge 1) | [1 gaps](scouts/261215-0852-jointwin/claude.md) (bridge 1) | [claude](scouts/261215-0852-jointwin/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261215-0852-jointwin/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | C-0166 |
| 261215-0400-motivation (claude=literature codex=observations | areas: recurrent state; kv cache; quantization sensitivity; long generation; motivation analysis
# Areas (batch 261215-0400-motivation; facts only)
- Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed; 24 Gated-DeltaNet + 8 full-attention layers); beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input.
- User D-110 (12-15 03:5x, verbatim): "그리고 뭐가 필요하면 KV state joint optimization 에 대한 근거나 motivation 같은게 필요함 길이별 분석이나 구성요소별 양자화 민감도 같은거 갑자기 우리 method 를 써야한다고 들이대는 건 이상하잖아".
- User 12-15 04:0x (verbatim): "내가 제안한거 말고도 프로세스 밟아서 니들도 제안해". Form of answer asked: further evidence / analyses / measurements (beyond the user's length analysis and component-wise sensitivity, which E-0129 already runs) that would motivate and justify a joint KV x recurrent-state quantization method — each a measurable question whose answer could also argue AGAINST a joint method.
- User D-108: no token-by-token decode replay for any scoring; prefill / strided teacher forcing only. Accuracy still needs generation.
- New fact: E-0121 p1d (120 dev x 3 seeds): best cell per cap — 96 MB K3-S20 78.1 (K3-fp32 71.4, PK 53.1); 128 MB PK432-S20 80.3 / K3-S20 79.7 / K3-fp32 78.6 (within ~1 SE 2.2); 160 MB PK432-S30 81.4 / K3-fp32 80.8. Joint KV x head-mixed state beats KV-only + fp32 state only at the tightest cap.
- New fact: E-0118 p6: last-512 JSD of 16K traces ranks cells like accuracy (Spearman -0.947); short windows do not (pre512 +0.07, 0-2K -0.16); per-position rank agreement grows with position.
- New fact: E-0128 p3d: GDN per-head decay a-bar from weights: median 0.965, 9% of heads > 0.999.
- New fact: E-0121 p1: short-calibration additive knapsacks (Kmix, JNT) did not beat uniform K3-fp32; JNT@96 9.4%.
- Bytes: KV bytes/token = 2,048 b + 512 (g128); fp32 GDN state 50.33 MB per request, conv 1.18 MB.
- Running already (not to propose again): E-0129 (A) memory share / error vs position / accuracy vs length; (B) per-layer KV K/V and per-head state sensitivity, decay vs sensitivity, bytes-normalized cost; (C) best cell per cap/length, separate vs joint optimum.
WARN: no '- Families:' line in scouts/261215-0400-motivation/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')) | [1 gaps](scouts/261215-0400-motivation/codex.md) (bridge 1) | [1 gaps](scouts/261215-0400-motivation/claude.md) (bridge 1) | [claude](scouts/261215-0400-motivation/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261215-0400-motivation/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | 0 |
| 261215-0145-jointmodel (codex=literature claude=observations | areas: recurrent state; kv cache; quantization error model; error propagation; bit allocation
# Areas (batch 261215-0145-jointmodel; facts only)
- Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed; 24 Gated-DeltaNet layers + 8 full-attention layers); beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input.
- User D-105 (12-15 01:4x, verbatim): "그리고 state kv joint quantization 에 대한 수학적인 모델링이 필요함 관련 연구를 찾아서 프로세스 밟아봐". Form of answer asked: a mathematical model of joint state + KV quantization (how the two errors arise, propagate through the GDN recurrence and attention over long generation, and combine), grounded in related work.
- User D-104 (12-15 00:4x, verbatim): "lambda 탐색도 별로임 multi obj opt처럼 한번의 탐색만 해야함". D-103: "탐색 자체는 메모리나 길이를 고려안하는게 낫지 않나? 메모리 길이마다 탐색을 할순 없잖아". D-099: mix KV and state in one plan.
- Areas: recurrent state; kv cache; quantization error model; error propagation; bit allocation.
- New fact: E-0121 p1 (observations): additive knapsacks with short-calibration unit costs (Kmix over KV units; JNT joint KV+state with one fitted alpha/beta exchange rate) did not beat static uniform KIVI 3-bit g128 + fp32 state (K3-fp32: +18.3 / +9.2 / +1.7 pt vs PK at 96 / 128 / 160 MB; JNT 76.4 / 77.5 at 128 / 160).
- New fact: E-0128 p3: a 2-D multiple-choice-knapsack DP over (KV bytes/token, state bytes) with those short-calibration costs gives the whole front in 0.08 s CPU and reproduces the E-0124 / JNT byte splits (e.g. 128 MB / 16K: KV 109.05 MB, state 15.80 MB).
- New fact: E-0118 p6: long-horizon trace-replay JSD (last 512 tokens of 16K generations) ranks 41 measured cells with Spearman -0.95 vs accuracy; short windows (first 512, 0-2K) do not (+0.07 / -0.16); rank agreement grows with position (2-4K -0.24, 4-8K -0.52, 8-12K -0.94).
- New fact: E-0118 p5: best head-mixed state plan per cap beats PK at every cap 80-160 MB; accuracy is non-monotone in state bytes at a cap.
- Bytes: KV bytes/token = 2,048 b + 512 (b = mean bits, g128); fp32 GDN state 50.33 MB per request, conv 1.18 MB.
WARN: no '- Families:' line in scouts/261215-0145-jointmodel/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')) | [1 gaps](scouts/261215-0145-jointmodel/codex.md) (bridge 1) | [2 gaps](scouts/261215-0145-jointmodel/claude.md) (bridge 2) | [claude](scouts/261215-0145-jointmodel/gate_claude.md): 0 / 0 / 0 / 3<br>[codex](scouts/261215-0145-jointmodel/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 2; codex: ; split 0 | 0 |
| 261214-1800-method (claude=literature codex=observations | areas: recurrent state; mixed precision; kv cache; memory budget; allocation search
# Areas (batch 261214-1800-method; facts only)
- Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed); beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input. User D-094 / D-095 / D-096 / D-097 (process/directives.md).
- Areas: recurrent state; mixed precision; kv cache; memory budget; allocation search.
- New fact: E-0118 p5 (observations): the best state plan per cap beats PK at every cap 80-160 MB (+29 ... +7.2), +1.4 at 192 MB; accuracy is non-monotone in state bytes at a cap.
- New fact: E-0118 p6: long-horizon trace-replay JSD (last512 / pos8-16K) ranks 41 measured cells with Spearman -0.95 vs accuracy; short windows (pre512, pos0-2K) do not (+0.07 / -0.16).
- New fact: E-0118 p7: no long-input loss of the state plans vs PK at equal cap at 64K and 128K.
- Byte facts and frontier rows as in scouts/261214-0750-statemix/areas.md.) | [1 gaps](scouts/261214-1800-method/codex.md) (bridge 1) | [0 gaps](scouts/261214-1800-method/claude.md) | [codex](scouts/261214-1800-method/gate_codex.md): 0 / 0 / 0 / 0 | codex:  | 0 |
| 261214-0750-statemix (codex=literature claude=observations | areas: recurrent state; mixed precision; kv cache; memory budget; allocation search
# Areas (batch 261214-0750-statemix; facts only)
- Goal: CHARTER D1 (G-31 b) joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed; 24 GDN + 8 attention layers); win = beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input.
- User words D-094: a family of per-sequence memory caps; KV and state re-optimized jointly as output grows. D-095: "kv state 세팅과 별개로 어떻게 특정 메모리 및 늘어나는 토큰 수에 맞춘 최적의 KV state 최적화 세팅을 탐색할건지에 대한 방법도 필요함".
- Areas: recurrent state; mixed precision; kv cache; memory budget; allocation search.
- Frontier rows: PM-KVQ (dense row 5), HqeKV, MultiAlloc (dense 1 / 2); GGA+PW (hybrid row 2), arXiv:2611.38968 HybridQuant (hybrid row 1); StateTier arXiv:2612.07603; Lost in Rounding arXiv:2611.12127; BreadthKV, R-KV.
- Byte facts: KV bytes/token (8 attention layers) = 2,048*b + 512; fp32 GDN state 50,331,648 B (768 heads, 65,536 B each); conv 1,179,648 B; GGA@4+PW 9.09 MB; all-fp16 heads + PW queue 26.79 MB.
- Measured records: see observations.md (E-0118 probes p1-p3 at caps 64-160 MB, E-0111, E-0100, E-0109, E-0117, E-0119, E-0120).) | [1 gaps](scouts/261214-0750-statemix/codex.md) (bridge 1) | [1 gaps](scouts/261214-0750-statemix/claude.md) (bridge 1) | [codex](scouts/261214-0750-statemix/gate_codex.md): 0 / 0 / 0 / 0 | codex:  | 0 |
| 261214-0300-search (claude=literature codex=observations | areas: allocation search; memory budget; kv cache; recurrent state; mixed precision
# Batch 261214-0300-search — areas (facts only)

Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 awqclipstd fixed; 24 Gated DeltaNet + 8 attention layers), accuracy at equal measured runtime memory on long output (MATH / ZebraLogic, output cap 16,384) with no loss on long input.
User words (verbatim): D-094 "여러 메모리 상한에 맞춰 출력 토큰수가 늘어날때마다 kv, state 를 공동으로 최적화 하는 거에 대해 필요한 거나 gap hypothesis 를 세워서 프로세스를 진행하라니까?"; D-095 "kv state 세팅과 별개로 어떻게 특정 메모리 및 늘어나는 토큰 수에 맞춘 최적의 KV state 최적화 세팅을 탐색할건지에 대한 방법도 필요함 이에 대해서도 관련 최신 연구 반영해서 프로세스 밟아봐".
Scope: the SEARCH / OPTIMIZATION METHOD that chooses, for a per-sequence memory cap M and a growing output length t, the KV setting (per-layer / per-head / per-token width, group, retention, eviction) and the recurrent-state setting (per-head / per-layer codec or precision) over decode time. Not a new codec.

Areas and frontier rows:
1. Long-decode KV allocation search — frontier "W/KV dense" row 5 PM-KVQ (arXiv:2505.18610: integer programming of per-block bit widths + progressive 16->8->4->2 schedule), row 1 HqeKV (search with pruning), row 2 MultiAlloc (budget split across KV strategies). Open point: allocation chosen offline for one budget; no joint state term.
2. Recurrent-state precision allocation — frontier "hybrid" row 2 GGA + pure-write window (arXiv:2610.39931: gradient-guided per-head bit allocation at a fixed average bit, Qwen3.5-4B), row 1 joint KV + state quantization (arXiv:2611.38968: KV4 + state6 + error feedback; budget split per memory type stated, not searched). Open point: state allocation calibrated for one budget and short horizon.
3. Memory-budgeted decode with eviction + quantization — BreadthKV (arXiv:2610.05685: per-model, per-budget width calibration b, retained entries B_b = 160 + (B - 160) * 16 / (b + 0.5)), R-KV (arXiv:2505.24133). Open point: calibration per budget, no recurrent state.

Measured baseline record (ours; status in brackets):
- Strongest eligible recipe at one cap 144.83 MB / 16K output: PK (fp32 state + progressive KV 16->8->4->2, per-layer thresholds from the per-sequence reservation) and LS (KV3, fp32 state until the reservation binds, then GGA+PW): .603 / .607 on 1,086 MATH items x 3 seeds; static K3S5 .527, KV2 .430; unbudgeted A0 .963 on the same items [E-0111; locked over open reviews, treated as unreviewed, decisions Q-048].
- Cross-fit per-item oracle over {PK, LS, LSP, K3S5, K2}: -0.002 [-0.012, +0.010] vs PK; A0-length-quartile oracle -0.005 [-0.015, +0.017] [offline on E-0111 rows, 12-13].
- Residual damage: A0 vs PK by A0 output length <8K .972 / .876, 8-12K .961 / .691, 12-16K .946 / .471; losses are mostly unfinished traces at the 16K cap [E-0111].
- Static cells by cap (scored as if capped at L(M)): MATH best cell K2S5 <= 50 MB, K3S5 60-150 MB, KV4+fp32 >= 200 MB [E-0108, re-read 12-13]; static cells stop generating at L(M).
- Per-MB cost (state minus KV, points per MB): +0.84 at 4-8K, +1.64 at 8-16K, +1.12 at 16-32K (resolved), <4K +0.07 [-0.51, +0.46] [E-0100, audited hold].
- Byte facts: KV 2,048 b + 512 B per token over 8 attention layers (bf16 32,768); fp32 GDN state 50,331,648 B; conv 1,179,648 B; GGA+PW 9.09 MB (5.78 b), 10.5 MB (6.70 b), 12.0 MB (7.60 b) [E-0116 ledger, E-0109].
- Runner: vLLM 0.35 with KV / state fake quant, ~3.5K generated tok/s per arm per RTX PRO 6000 [E-0111].) | [1 gaps](scouts/261214-0300-search/codex.md) (bridge 1) | [1 gaps](scouts/261214-0300-search/claude.md) (bridge 1) | [claude](scouts/261214-0300-search/gate_claude.md): 0 / 0 / 0 / 1<br>[codex](scouts/261214-0300-search/gate_codex.md): 0 / 0 / 0 / 0 | claude: incremental 1; codex: ; split 0 | 0 |
| 261213-2340-jointbudget (codex=literature claude=observations | areas: kv cache; recurrent state; hybrid; mixed precision; memory budget
WARN: no scouts/261213-2340-jointbudget/areas.md (frontier row behind each area)) | [1 gaps](scouts/261213-2340-jointbudget/codex.md) (bridge 1) | [1 gaps](scouts/261213-2340-jointbudget/claude.md) (bridge 1) | [claude](scouts/261213-2340-jointbudget/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261213-2340-jointbudget/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | 0 |
| 261213-2330-twin (claude=literature codex=observations | areas: kv cache; eviction; hybrid; dense; reasoning
WARN: no scouts/261213-2330-twin/areas.md (frontier row behind each area)) | [1 gaps](scouts/261213-2330-twin/codex.md) (bridge 1) | [0 gaps](scouts/261213-2330-twin/claude.md) | [claude](scouts/261213-2330-twin/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261213-2330-twin/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | 0 |
| 261213-2215-breadth (codex=literature claude=observations | areas: kv cache; eviction; mixed precision; hybrid; reasoning
WARN: no scouts/261213-2215-breadth/areas.md (frontier row behind each area)) | [1 gaps](scouts/261213-2215-breadth/codex.md) (bridge 1) | [0 gaps](scouts/261213-2215-breadth/claude.md) | [claude](scouts/261213-2215-breadth/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261213-2215-breadth/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | 0 |
| 261213-2030-budget (claude=literature codex=observations | areas: kv cache; recurrent state; eviction; mixed precision; hybrid
WARN: no scouts/261213-2030-budget/areas.md (frontier row behind each area)) | [1 gaps](scouts/261213-2030-budget/codex.md) (bridge 1) | [1 gaps](scouts/261213-2030-budget/claude.md) (lit-lit 1) | [claude](scouts/261213-2030-budget/gate_claude.md): 0 / 0 / 0 / 2<br>[codex](scouts/261213-2030-budget/gate_codex.md): 0 / 0 / 0 / 0 | claude: moderate 1, incremental 1; codex: ; split 0 | 0 |
| 261213-19xx-budget-considerations | [0 gaps](scouts/261213-19xx-budget-considerations/codex.md) | – | – | – | 0 |

Last 30 batches: 54 gate verdicts, 0 PASS, 0 candidates the two gates split on, 1 adopted.

Adopted claims by gate class: moderate 8, incremental 15, superficial 6

## All experiments

| ID | Title | Outcome | Verdict | Audit | GPU-h |
|---|---|---|---|---|---|
| [E-0164](experiments/E-0164/) |  | – | – | – | 0.00 |
| [E-0163](experiments/E-0163/) |  | – | – | – | 0.00 |
| [E-0162](experiments/E-0162/) |  | – | – | – | 0.00 |
| [E-0161](experiments/E-0161/) |  | – | – | – | 0.00 |
| [E-0160](experiments/E-0160/) |  | – | – | – | 0.00 |
| [E-0159](experiments/E-0159/) |  | – | – | – | 0.00 |
| [E-0158](experiments/E-0158/) |  | – | – | – | 0.00 |
| [E-0157](experiments/E-0157/) |  | – | – | – | 0.00 |
| [E-0156](experiments/E-0156/) |  | – | – | – | 0.00 |
| [E-0155](experiments/E-0155/) |  | – | – | – | 0.00 |
| [E-0154](experiments/E-0154/) |  | – | – | – | 5.08 |
| [E-0153](experiments/E-0153/) |  | – | – | – | 0.00 |
| [E-0152](experiments/E-0152/) |  | – | – | – | 0.00 |
| [E-0151](experiments/E-0151/) |  | – | – | – | 0.00 |
| [E-0150](experiments/E-0150/) |  | – | – | – | 0.00 |
| [E-0149](experiments/E-0149/) |  | – | – | – | 0.00 |
| [E-0148](experiments/E-0148/) |  | – | – | – | 0.00 |
| [E-0147](experiments/E-0147/) |  | reject | – | – | 0.00 |
| [E-0146](experiments/E-0146/) |  | reject | – | – | 0.00 |
| [E-0145](experiments/E-0145/) |  | – | – | – | 0.00 |
| [E-0144](experiments/E-0144/) |  | reject | – | – | 0.63 |
| [E-0143](experiments/E-0143/) |  | reject | – | – | 0.00 |
| [E-0142](experiments/E-0142/) |  | – | – | – | 0.00 |
| [E-0141](experiments/E-0141/) |  | reject | – | – | 0.00 |
| [E-0140](experiments/E-0140/) |  | – | – | – | 5.72 |
| [E-0139](experiments/E-0139/) |  | – | – | – | 0.00 |
| [E-0138](experiments/E-0138/) |  | – | – | – | 3.25 |
| [E-0137](experiments/E-0137/) | E-0137 — D1 confirmation at 93 MB | – | – | – | 0.53 |
| [E-0136](experiments/E-0136/) | E-0136 — state-only allocation: OUR DP head-mixed state plan vs GGA+PW's own mi… | – | – | – | 0.00 |
| [E-0135](experiments/E-0135/) | E-0135 — First test, batch 261215-1152-headroom K3: recurrent-write term added … | – | – | – | 0.00 |
| [E-0134](experiments/E-0134/) | E-0134 — First test, batch 261215-1152-headroom K1: response-fitted compact GDN… | – | – | – | 0.00 |
| [E-0133](experiments/E-0133/) | E-0133 — PARK feasibility check for C-0166 (batch 261215-0852-jointwin K1): doe… | – | – | – | 0.00 |
| [E-0132](experiments/E-0132/) | E-0132 — First test, batch 261215-0852-jointwin K2: length-integrated (eviction… | – | – | – | 0.00 |
| [E-0131](experiments/E-0131/) | E-0131 — First test, batch 261215-0400-motivation K2: should the KV demotion ch… | – | – | – | 0.00 |
| [E-0130](experiments/E-0130/) | E-0130 — First test, batch 261215-0400-motivation K1: compress the RUNNING stat… | – | – | – | 0.00 |
| [E-0129](experiments/E-0129/) | E-0129 — motivation study for joint KV x recurrent-state quantization on the hy… | – | – | – | 0.00 |
| [E-0128](experiments/E-0128/) | E-0128 — ONE multi-objective search over joint KV x state plans (Pareto archive… | – | – | – | 1.09 |
| [E-0127](experiments/E-0127/) | E-0127 — one cap- and length-agnostic joint downgrade ladder (KV units + state … | – | – | – | 0.00 |
| [E-0126](experiments/E-0126/) | E-0126 — packed KV x state engine for JOINT plans, speed to >= 6,000 tok/s (D3 … | – | – | – | 13.50 |
| [E-0125](experiments/E-0125/) | E-0125 — why the state fake-quant arms run at ~1,000-1,400 tok/s on vLLM, and t… | – | – | – | 0.00 |
| [E-0124](experiments/E-0124/) | E-0124 — joint KV x state plan search per cap (probe container, no verdict) | – | – | – | 6.89 |
| [E-0123](experiments/E-0123/) | E-0123 — PARK feasibility check for batch 261214-1800-method K2 (state rebuild … | – | – | – | 0.00 |
| [E-0122](experiments/E-0122/) | E-0122 — does the long-horizon JSD score transfer to non-benchmark traces? (pro… | – | – | – | 0.00 |
| [E-0121](experiments/E-0121/) | E-0121 — KV {4,3,2} + mixed-precision KV x state plan surface (probe container,… | – | – | – | 0.00 |
| [E-0120](experiments/E-0120/) | E-0120 — PARK check (breadth K2): does a KV-read error written into the fp32 GD… | – | – | – | 0.00 |
| [E-0119](experiments/E-0119/) | E-0119 — PARK feasibility pilot (twin K1): can FP32 recurrent state carry a gen… | – | – | – | 0.00 |
| [E-0118](experiments/E-0118/) | E-0118 — does the KV-vs-state trade-off reverse across memory caps? (PK vs stat… | – | – | – | 9.54 |
| [E-0117](experiments/E-0117/) | E-0117 — PARK feasibility check (no verdict): does a joint (state head + K bloc… | – | – | – | 0.00 |
| [E-0116](experiments/E-0116/) | E-0116 — Breadth or depth on the hybrid at fixed bytes: calibrated evict+quanti… | – | – | – | 0.00 |
| [E-0115](experiments/E-0115/) | E-0115 — calibration + precision pilot for the evict+quantize vs PK question (d… | – | – | – | 0.00 |
| [E-0114](experiments/E-0114/) | E-0114 — Breadth or depth on the hybrid at fixed bytes: calibrated evict+quanti… | – | – | – | 0.00 |
| [E-0113](experiments/E-0113/) | E-0113 — engineering readiness (no verdict): decode-time KV eviction (SnapKV-D,… | – | – | – | 0.00 |
| [E-0112](experiments/E-0112/) | E-0112 — PARK check (CPU, zero GPU): admission upper bound of early GGA+PW runn… | – | – | – | 0.00 |
| [E-0111](experiments/E-0111/) | E-0111 — method contest: reservation-derived late state switch (fp32 -> GGA+PW)… | – | – | pass (kill) | 0.00 |
| [E-0110](experiments/E-0110/) | E-0110 — PARK check (<= 2 GPU-h per kit 616e7e0): late whole-state switch fp32 … | – | – | – | 0.00 |
| [E-0109](experiments/E-0109/) | E-0109 — GGA+PW state at other bit budgets (quick test; user 12-13 04:1x "간단히 테… | – | – | – | 0.00 |
| [E-0108](experiments/E-0108/) | E-0108 — joint KV x recurrent-state allocation by length on the vLLM fake-quant… | – | – | – | 1.11 |
| [E-0107](experiments/E-0107/) | E-0107 — a fast length-resolved screen: teacher-forced dNLL by position on fixe… | – | – | – | 0.00 |
| [E-0106](experiments/E-0106/) | E-0106 — length-resolved cost of KIVI g128 low-bit KV vs recurrent-state quanti… | – | – | – | 0.64 |
| [E-0105](experiments/E-0105/) | Preregistration — E-0105: Is recurrent-state compression damage recoverable by … | – | – | – | 0.00 |
| [E-0104](experiments/E-0104/) | E-0104 — measurement: how KV quantization (and state compression) turns long-th… | – | – | – | 0.00 |
| [E-0103](experiments/E-0103/) | E-0103 — PoC (PI-21): does a termination-hazard calibration score rank KV alloc… | – | – | – | 0.00 |
| [E-0102](experiments/E-0102/) | E-0102 — PoC (PI-20): does promoting recent-KV precision at loop onset break KV… | – | – | – | 0.00 |
| [E-0101](experiments/E-0101/) | E-0101 — feasibility (PARK missing fact) for K1 of batch 261212-0303-R-G29-2553… | done (fea… | – | – | 0.00 |
| [E-0100](experiments/E-0100/) | E-0100 — on a hybrid, is the accuracy cost per byte of compressing the recurren… | hold | kill | pass (hold) | 42.35 |
| [E-0099](experiments/E-0099/) | E-0099 — benchmark suite beyond MATH: long-input and long-output tasks where th… | – | – | – | 7.32 |
| [E-0098](experiments/E-0098/) | E-0098 — G-31 baseline table at fixed W4: published KV / state methods on Qwen3… | – | – | – | 55.51 |
| [E-0097](experiments/E-0097/) | E-0097 — Q-019 stage 3 (hybrid): long-trace drift score inside knapsack vs knap… | kill | hold | pass (kill) | 55.85 |
| [E-0096](experiments/E-0096/) | Hybrid stage-2 baseline table on the settled stack: Qwen3.5-4B long thinking wi… | hold | hold | pass (hold) | 28.32 |
| [E-0095](experiments/E-0095/) | E-0095 — is the long-thinking harm of our AWQ clipping a hybrid property or a Q… | done | promote | fail (hold) | 9.65 |
| [E-0094](experiments/E-0094/) | E-0094 — Q-019 stage 3 (dense): long-trace drift score inside knapsack vs knaps… | hold | kill | pass (hold) | 36.48 |
| [E-0093](experiments/E-0093/) | E-0093 — do quantized results change with batch size, and why? (validity probe;… | – | – | – | 24.59 |
| [E-0092](experiments/E-0092/) | E-0092 — fast real generation for quantized evaluation: a vLLM fake-quant KV pa… | – | – | – | 0.00 |
| [E-0091](experiments/E-0091/) | E-0091 — at long input (>= 16K), does the quantization damage grow with output … | done | none | – | 7.11 |
| [E-0090](experiments/E-0090/) | E-0090 — Q-019 stage 2 (hybrid): KV allocation table for long reasoning at equa… | partial | – | – | 18.30 |
| [E-0089](experiments/E-0089/) | E-0089 — Q-019 stage 2 (dense): baseline table for long reasoning at equal memo… | done | none | fail (unscorable) | 8.01 |
| [E-0088](experiments/E-0088/) | E-0088 — dense Qwen3-8B W4 recipe for long reasoning: does the project AWQ clip… | – | – | – | 0.00 |
| [E-0087](experiments/E-0087/) | E-0087 — which long-reasoning benchmarks to use (Q-019 stage 1, measurement) | done | – | – | 7.58 |
| [E-0086](experiments/E-0086/) | E-0086 — is it the clipping or the missing GPTQ that hurts W4 on long thinking?… | done | none | fail (unscorable) | 5.45 |
| [E-0085](experiments/E-0085/) | E-0085 — dense Qwen3-8B: the W / KV comparator ladder under long generation and… | done | – | – | 9.82 |
| [E-0084](experiments/E-0084/) | E-0084 — the missing KV3 cell of the hybrid comparator ladder (measurement) | done | none | – | 6.86 |
| [E-0083](experiments/E-0083/) | E-0083 — which long-context benchmarks can tell hybrid compression recipes apar… | – | – | – | 17.04 |
| [E-0082](experiments/E-0082/) | E-0082 — can a KV-exposure term change a state-bit allocation? (C-0154 method f… | done | – | – | 1.98 |
| [E-0081](experiments/E-0081/) | E-0081 — does AWQ asymmetric clipping change the hybrid W4 baseline? (measureme… | done | – | – | 3.24 |
| [E-0080](experiments/E-0080/) | E-0080 — measured peak memory of the hybrid W / KV / state recipes with packed … | done | – | – | 6.01 |
| [E-0079](experiments/E-0079/) | E-0079 — priced-PARK facts for C-0160 (inherited vs read damage of 2-bit KV in … | done | – | – | 4.49 |
| [E-0078](experiments/E-0078/) | E-0078 — C-0159 priced step 2: survivor ceiling of a progressive KV schedule on… | done | – | – | 2.91 |
| [E-0077](experiments/E-0077/) | E-0077 — priced-PARK fact for C-0159: the survivor ceiling of a progressive KV … | done | – | – | 0.00 |
| [E-0076](experiments/E-0076/) | E-0076 — low-bit weights (W2 / W3) with AWQ asymmetric + clipping and AutoRound… | done | – | pass (unscorable) | 10.39 |
| [E-0075](experiments/E-0075/) | E-0075 — feasibility check for C-0158 (second-order, loss-weighted state-error … | done | none | – | 3.32 |
| [E-0074](experiments/E-0074/) | E-0074 — feasibility check for C-0157 (fast- vs slow-time-constant head protect… | done | none | – | 6.83 |
| [E-0073](experiments/E-0073/) | E-0073 — feasibility check for C-0156 (stopping-decision sensitivity as a hybri… | done | – | – | 1.01 |
| [E-0072](experiments/E-0072/) | E-0072 — feasibility check for C-0155 (6-bit GDN state: rounding bias x scale-s… | done | none | – | 4.34 |
| [E-0071](experiments/E-0071/) | E-0071 — Do buffered GDN state codecs (PW-S8) fix rounding bias or recency? (C-… | – | – | – | 0.00 |
| [E-0070](experiments/E-0070/) | E-0070 — Does the post-release damage of a layer-0 GDN state error travel throu… | hold | hold | pass (hold) | 16.84 |
| [E-0069](experiments/E-0069/) | E-0069 — feasibility check for C-0154 (does post-release damage of an early GDN… | done | none | – | 0.46 |
| [E-0068](experiments/E-0068/) | E-0068 — T-4 related-work comparator ladder on Qwen3.5-4B under the Q-014 proto… | done | none | pass (unscorable) | 36.52 |
| [E-0067](experiments/E-0067/) | E-0067 — feasibility check for C-0153 (zero-byte Weyl dither vs buffered GDN st… | done | none | – | 9.26 |
| [E-0066](experiments/E-0066/) | E-0066 — reasoning-evaluation protocol for hybrid quantization (feasibility; bl… | done | – | – | 11.37 |
| [E-0065](experiments/E-0065/) | E-0065 — feasibility check for C-0152 (KV2 Jensen softmax bias vs accumulated e… | done | none | – | 1.07 |
| [E-0064](experiments/E-0064/) | Preregistration — E-0064: zero-byte Weyl-dithered rounding vs error feedback fo… | hold | hold | pass (hold) | 20.48 |
| [E-0063](experiments/E-0063/) | E-0063 — feasibility check for C-0151 (zero-byte unbiased rounding vs error fee… | done | none | – | 0.95 |
| [E-0062](experiments/E-0062/) | E-0062 — Engineering: T-1 ground truth on the gs15 stack — the E-0022 Qwen3-8B … | done | none | pass (unscorable) | 13.86 |
| [E-0061](experiments/E-0061/) | E-0061 — Engineering: hybrid W x KV space on Qwen3.5-2B per benchmark, state fi… | done | none | pass (unscorable) | 8.57 |
| [E-0060](experiments/E-0060/) | E-0060 — Engineering: do the stored engine-era Transformer outputs reproduce on… | done | none | pass (unscorable) | 3.26 |
| [E-0059](experiments/E-0059/) | E-0059 — Feasibility: pre-attention spike writers vs output-Fisher weight resto… | done | none | – | 0.82 |
| [E-0058](experiments/E-0058/) | E-0058 — Feasibility: wrong records from GDN key-producing weights vs stored K … | kill | hold | pass (kill) | 1.49 |
| [E-0057](experiments/E-0057/) | E-0057 — Feasibility: wrong-record retrieval under state quantization WITH writ… | kill | kill | pass (kill) | 5.94 |
| [E-0056](experiments/E-0056/) | E-0056 — Head-local W_q/W_k restore vs head-matched key cache on copy divergenc… | hold | hold | pass (hold) | 2.34 |
| [E-0055](experiments/E-0055/) | E-0055 — Does per-item contextual calibration remove the knapsack's ICL advanta… | hold | hold | pass (hold) | 13.58 |
| [E-0054](experiments/E-0054/) | E-0054 — Reproduce the published hybrid baselines on Qwen3.5-2B / 4B (engineeri… | done | none | pass (unscorable) | 27.37 |
| [E-0053](experiments/E-0053/) | E-0053 — Feasibility of C-0147 (quantization as accidental contextual calibrati… | done | – | – | 0.26 |
| [E-0052](experiments/E-0052/) | E-0052 — Engineering: one persistent gs15 container (D-039) | abandoned | – | – | 0.00 |
| [E-0051](experiments/E-0051/) | E-0051 — Engineering: packed (E-0048) vs fake quant on the evaluation metrics (… | pass | none | pass (unscorable) | 9.85 |
| [E-0050](experiments/E-0050/) | E-0050 — Update-direction score vs faithful GGA for recurrent-state bit allocat… | kill | kill | pass (kill) | 24.27 |
| [E-0049](experiments/E-0049/) | E-0049 — Feasibility (redesign): a faithful GGA baseline for C-0146 | kill | kill | pass (kill) | 6.74 |
| [E-0048](experiments/E-0048/) | E-0048 — Engineering: KIVI packed-decode kernel parity with fake quant, and eff… | done (eng… | none | pass (unscorable) | 0.04 |
| [E-0047](experiments/E-0047/) | E-0047 — Hybrid stack on tf5 + feasibility for C-0145 / C-0146 (T-4, D-024) | hold | hold | pass (hold) | 0.18 |
| [E-0046](experiments/E-0046/) | E-0046 — Engineering: gs15 GPU lanes for this project (D-023) | done | – | – | 0.00 |
| [E-0045](experiments/E-0045/) | E-0045 — Engineering: actquant image on torch 2.11 / CUDA 12.8 / transformers 5… | – | – | – | 0.30 |
| [E-0044](experiments/E-0044/) | E-0044 — Feasibility: copy-divergence events and key-restore ceilings for C-0144 | kill | invalid | pass (kill) | 2.33 |
| [E-0043](experiments/E-0043/) | Preregistration — E-B: Matched-memory disagreement between independent-head and… | infeasible | none | fail | 1.63 |
| [E-0042](experiments/E-0042/) | Preregistration — E-A: Is any per-head value screen active in the non-knapsack … | done | none | ? | 0.00 |
| [E-0041](experiments/E-0041/) | Preregistration — One-edit repair from the next larger cap | hold | hold | pass | 0.05 |
| [E-0040](experiments/E-0040/) | Preregistration — Batch gain at deployment caps | hold | hold | ? | 0.04 |
| [E-0039](experiments/E-0039/) | Preregistration — Compound exchanges versus greedy cap-fill | kill | kill | ? | 0.05 |
| [E-0038](experiments/E-0038/) | Preregistration — Dependency-guided placements versus matched placements | kill | kill | pass (kill) | 11.58 |
| [E-0037](experiments/E-0037/) | Preregistration — Transferred query moments versus the same document's full-pro… | kill | kill | pass | 0.72 |
| [E-0036](experiments/E-0036/) | Preregistration — Final-mask noise deletion as an allocation choice (C-0123) | hold | hold | ? | 2.41 |
| [E-0035](experiments/E-0035/) | Preregistration — E-0035: Skipped-position calibration transfer | hold | kill | fail (hold) | 9.00 |
| [E-0034](experiments/E-0034/) | Preregistration — Pooled recovery from half-batch compression search | failed | none | ? | 0.24 |
| [E-0033](experiments/E-0033/) | Preregistration — Skipped-position calibration versus ordinary short calibration | infeasible | none | fail | 0.00 |
| [E-0032](experiments/E-0032/) | Preregistration — Long-context passage-order ranking against measured prose div… | hold | hold | ? | 34.23 |
| [E-0031](experiments/E-0031/) | Preregistration — Recovering feasible batch improvements at half cost | infeasible | none | fail | 0.00 |
| [E-0030](experiments/E-0030/) | Preregistration — Are incumbent precision profiles rare under placement samplin… | done | none | pass | 0.75 |
| [E-0029](experiments/E-0029/) | Preregistration — E-T15b: Archive census of lookup splices and early-correct ca… | done | none | pass | 0.26 |
| [E-0028](experiments/E-0028/) | Preregistration — E-T15a: Packing-swap reversal screen for one allocation pair | hold | hold | pass | 7.91 |
| [E-0027](experiments/E-0027/) | Preregistration — Does a second gold copy reverse a cache-lean vs weight-lean r… | failed | none | ? | 6.23 |
| [E-0026](experiments/E-0026/) | Preregistration — Does a second gold copy reverse a cache-lean vs weight-lean r… | infeasible | none | fail | 0.08 |
| [E-0025](experiments/E-0025/) | Preregistration — Do task-specific allocation gains transfer? | kill | kill | ? | 0.03 |
| [E-0024](experiments/E-0024/) | Preregistration — Size a locked comparison at the two target caps | done | none | pass | 0.19 |
| [E-0023](experiments/E-0023/) | Preregistration — Paired scoring of hard-cap grid and knapsack | done | none | ? | 5.39 |
| [E-0022](experiments/E-0022/) | Preregistration — Band-uniform random allocations versus the knapsack on two se… | kill | kill | pass | 26.39 |
| [E-0021](experiments/E-0021/) | Preregistration — Replay the grid and lock hard-cap comparators | win | promote | pass | 0.29 |
| [E-0020](experiments/E-0020/) | Preregistration — E-new: Band-uniform memory-feasible sample versus knapsack on… | infeasible | none | fail | 0.00 |
| [E-0019](experiments/E-0019/) | Preregistration — Does decision-subspace error rank the knapsack correctly on 4… | abandoned | – | – | 0.00 |
| [E-0018](experiments/E-0018/) | Preregistration — Does the current prefix’s competitor set matter? | infeasible | – | fail | 0.00 |
| [E-0017](experiments/E-0017/) | Preregistration — Shuffle agreement versus verdict across a uniform configurati… | abandoned | – | – | 0.00 |
| [E-0016](experiments/E-0016/) | Preregistration — Shuffle stability on archived discordant verdict items | done | – | ? | 0.00 |
| [E-0015](experiments/E-0015/) | Preregistration — Agreement decomposition of E-0012 shuffle outputs | done | – | pass | 0.00 |
| [E-0014](experiments/E-0014/) | Preregistration — E-TBD: Exclusive-win decomposition by FP16 correctness (knaps… | abandoned | – | – | 0.00 |
| [E-0013](experiments/E-0013/) | Preregistration — E-new: Uniform feasible sample versus knapsack on a frozen fr… | failed | – | – | 0.96 |
| [E-0012](experiments/E-0012/) | Preregistration — Answer stability under answer-preserving shuffles | done | – | ? | 1.36 |
| [E-0011](experiments/E-0011/) | Preregistration — Answer-direction error at matched decision positions | done | – | ? | 3.69 |
| [E-0010](experiments/E-0010/) | Preregistration — Historical panel portability and memory eligibility | done | – | ? | 0.00 |
| [E-0009](experiments/E-0009/) | Preregistration — Can a module cutoff predict errors at fixed precision? | failed | – | ? | 0.30 |
| [E-0008](experiments/E-0008/) | Preregistration — TREC coarse six-class ordering diagnostic (C-0025) | abandoned | – | – | 0.00 |
| [E-0007](experiments/E-0007/) | Preregistration — E-0002 witnessed-exposure archive audit (PopQA trace + bounde… | abandoned | – | – | 0.00 |
| [E-0006](experiments/E-0006/) | Preregistration — E-TBD (engine assigns id): Calibration-draw replication of th… | abandoned | – | – | 0.00 |
| [E-0005](experiments/E-0005/) | Preregistration — Opposing key/weight precision audit and predictor comparison … | abandoned | – | – | 0.00 |
| [E-0004](experiments/E-0004/) | Preregistration — Jointly resampling repeated evaluation questions | done | – | ? | 0.00 |
| [E-0003](experiments/E-0003/) | Preregistration — Full-budget seed replay in the fixed Qwen3 stage-2 space | done | – | ? | 0.25 |
| [E-0002](experiments/E-0002/) | Preregistration — Held-out class offsets on archived TREC coarse questions | failed | – | ? | 2.78 |
| [E-0001](experiments/E-0001/) | Preregistration — E-TBD: Fresh-item inventory, historical replay audit and join… | abandoned | – | ? | 0.00 |

## Graveyard (newest first)

- G-0179 lup1: coherent lost-update price for state widths — known: cross-write products are already inside C_w on the live trajectory (0.681 vs Eq. 8 0.638, unresolved)
- G-0178 ksm1: KV precision cost from signed task margins under exact attention reweighting — proof review_1 known: Theorems 1-4 valid, but decision content restates E-0108 saturation and the pOCl gates; mixed-pla…
- G-0177 tvs1: first-order (TV) state allocation objective vs squared Eq. 8 — E-0147 p1 A5 flatness rejected 3/4 cells (scalar proxy) but p2 equal-byte L12 h6 2<->3 exchange: paired post-sampler TV…
- G-0176 kmd1: state error priced through KV codec group metadata (step/offset) at K3 — proof review_1 known: first-order signed metadata term vanishes under unique extrema (s->0); decision content already i…
- G-0175 V35K K3: K3-coupled weighted exchange selector over shared-prefix overlap — E-0146 p1: mean W = 1.000 on 32/32 dev traces (mean d_t 0.017-0.040; first 1,024 steps give W >= 0.999997) for one scre…
- G-0174 OP-Eq8: state Eq. 8 costs priced at the deployed K3 KV operating point — E-0144 p1 step 0: 7 MB head widths differ from clean Eq. 8 on 4.2% (s0) / 3.3% (s1) of heads (< 20% stop); bit shift 0.…
- G-0173 stb1: ex-ante low-width blow-up criterion for GGA+PW GDN state (cumulative relative radial growth b… — E-0143 p1: feature-region intervals 2.8x too wide; p2: windowed transition-product K_T >= 111 > sqrt(99) on all 6 cells…
- G-0172 fixed key basis r=16 + 4-entry ring of recent off-subspace writes for a 7 MB GDN state — E-0141 p1 (fp32 oracle, 24 p76 traces, Codex reading process/readings/E-0141-p1): vs equal-byte static rank 20 the ring…
- G-0171 long-trace dNLL score inside a hybrid KV knapsack — E-0097 (audited kill): at Tc, knap_long = knap = 71.8% on 400 MATH L3-5 items, paired 0.0 [-3.75,+3.75]; both trail fp …
- G-0170 KV2 damage in a hybrid inherited through written history — E-0079 feasibility: KV2 excess .0122 nats (< .020 bar); clean rows read at 2 b explain it (.0121); rows written under 2…
- G-0169 State writeback during ingestion causes wrong-record retrieval in GDN hybrids (revival of G-0164) — E-0057 (audit pass): at 4/3/2-bit writeback on Qwen3.5-2B the model emits malformed answers (96-100%), not wrong record…
- G-0168  — selected-head W_q/W_k restore ties the same groups' FP16 key cache (0.485 vs 0.471, upper +0.07 < 0.15); the selected g…
- G-0167  — byte-matched targeted key-subspace restores recover at most 26% (upper 95%) of first-divergence events, far below the c…
- G-0166  — dependency-guided placement locks the same configuration as the matched permutation search (dep6); no benchmark differe…
- G-0165 update-direction (lost / reversed update count) score for recurrent-state bit allocation — E-0050 (audit pass): DIR4 vs GGA4 greedy acc -0.14 [-0.18,-0.10], trace NLL worse on 300/300 items; GGA's gradient weig…
- G-0164 recurrent 'address' blocks of a GDN hybrid cause wrong-record retrieval under state quantization — E-0047: 6/200 wrong records at 4-bit state (5 in excess of FP); address arm 0.005 vs control 0.010
- G-0163 For Qwen3-8B at 16,384 tokens and a 5.762 GiB hard cap, proposing compound exchanges that fund a on… — engine KILL verdict of E-0039: kill condition met: macro_delta_upper_pp compound_vs_repaired = 0 (< 2.0: met)
- G-0162 The idea that screening value-cache precision per head, ignoring the four query heads that share on… — Zero active per-head value screens in the traced paths: the s0le lineage, the stage-1 and bo3 archives, second_search_n…
- G-0161 Coherence-ratio replay at copy steps versus prose, killed if the ratio is at most 1.3 in every laye… — With identical sibling attention and identical output-projection slices the ratio equals the group size for any attenti…
- G-0160 Overlap-weighted value-error search metric: score a configuration by value-path output error restri… — Its retrospective success test repeats the two knapsack-above-s0le directions already obtained by the propagated attent…
- G-0159 A ThinK channel mask built from per-layer query second moments pooled on other documents (combined … — killed at iter 115 by both voters: E-0037 refuted the transferred-query-mask idea (C-0124); wait for the running E-0036…
- G-0158 Building the ThinK key-channel mask from query second moments pooled on other documents, instead of… — E-0037 (audited) found the same-document full-prompt mask error over transferred-mask error at 64 pruned channels and 2…
- G-0157 The idea that wrong response-cap hits had already produced a correct answer at an earlier boundary … — E-0029 found 0 of 3178 eligible wrong cap hits scoring correct at the first newline, first sentence end or first 32 tok…
- G-0156 At 5.762 GiB on Qwen3-8B at 16,384 tokens, selecting one of 20 frozen band-uniform allocations sepa… — killed at iter 85 by both voters: C-0094 (what limits fixed-cost joint compression search) should next test candidate c…
- G-0155 Selecting separate six-task winners from a frozen 20-allocation pool on 50 questions per task was p… — The audited held-out six-task advantage was −3.00 percentage points, and its approximate 95% upper bound of +0.26 fell …
- G-0154 At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and … — killed at iter 82 by both voters: Experiment E-0022 refuted C-0038: none of 40 random full-budget allocations matched t…
- G-0153 Hypothesis that at least 10% of uniformly drawn Qwen3-8B 16K allocations spending within 0.05 GiB b… — E-0022 scored 20 such draws per budget on 600 fresh items and found none at or above the knapsack (nearest misses -13.8…
- G-0152 At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller… — killed at iter 52 by both voters: E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both ta…
- G-0151 Benchmark-free search metric that scores a compressed Qwen3-8B configuration by its final-hidden-st… — In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above z…
- G-0150 Hypothesis that the knapsack beats s0le at 5.155 and 5.762 GiB on Qwen3-8B 16K by breaking fewer FP… — E-0014's registered falsifier was met on the primary archive frame, but only through zero-width intervals in cells with…
- G-0149 Diagnostic that the knapsack's target-budget advantage over s0le on Qwen3-8B 16K comes from items w… — The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 pe…
- G-0148 Hypothesis that repeated evaluation questions make the archived 95% interval for the knapsack-minus… — Audited experiment E-0004 resampled all rows of each underlying question together (3 seeds x 10,000 replicates) and the…
- G-0147 Reference-free search metric that ranks compressed Qwen3-8B configurations by how often each config… — In audited E-0012 the knapsack-minus-s0le agreement sign was opposite to the archived verdict at 4.548, 5.155 and 5.357…
- G-0146 Proposal to bound the uniform-sample winner prevalence of Qwen3-8B 16K configurations by a normal-t… — Calibration selection both raises the mean and shrinks the spread of the archived arms, so the direction of the bias in…
- G-0145 TR/H1 re-read on the same hybrids — At 5.155 TR rose 1.427e5→1.629e5 with donor MLP, and at 5.762 rose 6.657e4→7.175e4. Both violated H1. Attention hybrid …
- G-0144 `jkqk`, split attention into q/k and v/o — Gold-span lp −3.25 and −4.30 versus −6.06 for `s0le`. q/k also changed the AWQ scale tuple. Interaction estimate −.25 […
- G-0143 `jkswap`, `json_kv` part swap at 4.548 — Gold-span lp `s0le` −6.06, knapsack −2.23, attention hybrid −1.74, MLP −8.74, K −6.27, V −5.92. Attention hybrid oversp…
- G-0142 R11 approximate allocation reach and `amatch` — Nearest own allocation .176 SD at 5.155 and .330 SD at 5.762. Within .5 SD, 14 and 4 configs. Exact-part reach interpre…
- G-0141 Full task table and family re-score — At 4.548, knapsack gained 19.0 on `json_kv` while losing 10.1 `qasper`, 5.5 `lcc`, 4.5 `repobench`. At 5.155 only `trec…
- G-0140 RAW1 and full-verdict comparison — TREC coarse/fine explained ~59%/~70% of HELMET deficits. LongBench deficits were −.72/−.80. Duplicate TREC inputs reduc…
- G-0139 `icctl`, reverse donor, gate/up/down and joint attention/MLP controls — Common unique hashes 175/152. Reverse MLP −2.63 [−5.95,+.64] and −8.87 [−12.45,−5.47]. No single projection established…
- G-0138 `icswap`, TREC whole-part swaps and hybrid J — Full MLP donor improved TREC. At 5.155 its ln J increased .183. Later full-verdict check was −.27 [−1.00,+.45] versus `…
- G-0137 Format-failure explanation — Correlation of format failure with early attention bits −.04 Qwen3/−.06 Llama, with verdict +.02/−.16 // Closed. Ordina…
- G-0136 Proxy overoptimization/Goodhart curvature — Qwen3 ln-J advantage versus verdict correlation −.08, curvature CI [−30,+41]. No supported turning point // Baseline co…
- G-0135 Exact stage-1 membership — Knapsack attention/MLP/KV parts were absent at 0/10 membership on both models, while `s0le` parts were present 10/10. N…
- G-0134 Winner’s curse on unseen sources — Median `100 ln(J_ours/J_knap)` −6.1 in sample, −4.9 WikiText, −6.2 C4, −.6 on 16K government prose. Registered document…
- G-0133 Optimizer’s curse on held-out documents — On 16 disjoint government documents Qwen3 median shrink −.004. S0 still had lowest held-out J at 9/10 budgets in the re…
- G-0132 Additivity regime at length — Significant positive J gaps at 16/64/128K occurred in 8/5/6 Qwen3 budgets and 8/4/5 Llama budgets. Registered growth pr…
- G-0131 H1 group-only swaps and H19–H23 reach/split controls — H1 group-size correlations −.21 Qwen3 and +.26 Llama. Group-only swaps nonsignificant. Three configs chosen for proximi…
- G-0130 Qwen3 4.953 swaps, Llama K-cache/MLP-depth swaps, Llama code factorial, Qwen3 projection/depth swaps — Llama 4.527 code gap +9.53, MLP main effect +8.51 [6.96,10.15]. Qwen3 5.762 whole MLP +4.05 [1.60,6.68] on ICL/single-d…
