# RESEARCH.md - actquant rloop (the project's state page; rewritten in place, never appended to)

Updated: 2026-12-27 16:50 KST

## Compare against
### D1: fixed memory, KV and state adjusted as the output grows (Qwen3.5-4B, W4; natural answers; equal cap by ledger; accuracy as graded)
N8 = 200 development items the original ends at 6K to 10K, right by 12,288, about 73 MB, two seeds unless said. All arms of a row pair on L40S unless said.
| what | number (items, setting, limit) | run or paper |
|---|---|---|
| ceiling: 8-bit state never lowered (7.6 MB OVER the cap), KV as KV only | N8 89.8; N16 89.2 (+3.0 [0.8, 5.2] over JK, +17.2 [12.5, 22.2] over KV only) | step 150a, read150.txt; r2298, read165.txt |
| best static plan that fits (all KV 2 bit, 4.4-bit state) | N8 54.0 (one seed, other card); N4 69.5 | step 140 |
| GGA+PW state + KV, fixed split fitted to the cap (KV comes out 2 bit; DB7 widths, nearest) | N4 11.8, N8 4.0, N16 0.5 (99.5 % not ended; at N4, N8 texts solve, then do not end; no loops) | step 166, r2409 to r2412 |
| published joint KV + state quantization 2611.38968 on our width menu, one width a memory, static, no error feedback (does not fit), no exact KV window (U8) | its loss grid picks KV 2 bit + state 8 bit at N4, N8, N16 (+.274 nats a token); N4 0.0 right, 0.0 ended of 400 (the prompt is no longer read correctly); N8, N16 running | step 173, r2503; 2611.38968 |
| published progressive KV, PM-KVQ (our port, no learned K scaling) | N8 72.0; N4 82.8; N16 64.5 (-7.5 [-13.2, -1.8] against KV only, -21.8 [-27.5, -16.0] against JK) | steps 140, 160 / E-0198; r2199, read160.txt; 2505.18610 |
| rival assembled from published parts (KD; weak, 19 below KV only) | N8 59.2 | step 150, r2076 |
| PM-KVQ 4 > 3 > 2 with the state fixed at 8 bit (P8, the user's baseline) | N4 79.5 (R +18.8 [14.2, 23.5]); all misses are texts cut at about 3,500 tokens because the memory is full, ended texts 100 % right; N8 85.2 (R +6.2 [2.5, 10.2]; misses cut at about 10,800 tokens; on texts it ends 96.1 against R 92.9); the 8.4 MB exact window is worth its place (step 175: all recent KV at 4 bit costs 12.0 [11.0, 13.1] nats a text); N16 88.5: R -2.0 [-5.5, 1.2], NOT beaten; only 26 texts cut, at about 23,200 tokens. STRONGEST KV-ONLY RIVAL AT N8 AND N16 | step 172, r2504 to r2508, r2520 to r2522 |
| 8-bit state fixed for ever, KV 4 > 3 > 2 under the cap (K8) | N4 82.0 (-11.2 [-15.0, -7.5] against JK, -6.2 [-10.5, -2.2] against KV only); N8, N16 running | read168a.txt |
| KV only, 4 > 3 > 2 oldest first (K) | N8 78.2; N4 88.2; N16 72.0; fresh F4 90.2, F8 95.0, F16 76.0 | steps 144, 147, 151 |
| KV only with the automatic plan and corrected writes (KAr), the rival that counts | N8 83.0; fresh F16 74.0 | step 153, r2072; step 156 |
| STATE LAST, KV to 2 bit first (JL): a possible answer of our own search, no published rival (user 12-27) | N8 89.0 | step 152, r2030 |
| hand order: KV to 3, state once, KV to 2 (JK) | N8 88.0; N4 93.2; N16 86.2; fresh F4 95.0, F8 98.8, F16 86.5 | steps 144, 147, 151 |
| our best: automatic plan in the hand order (JKA), state lowered once | N8 89.8 (by value 91.5); fresh F16 84.5 | steps 149, 156; r2015, r2138 |
| JKA against KAr | N8 +6.8 [3.0, 10.8]; fresh F16 (100 puzzles x 2 seeds) +10.5 [3.0, 18.0]: won on both; writes not shown matched | steps 153, 156; r2072, r2082, r2138 |
| JK against STATE LAST | -1.0 [-3.8, 1.8]: open | step 152 |
| score + search against STATE LAST and against JK (KV by token blocks, hand state plan) | N8 89.0: +0.2 [-2.8, 3.2] over gradual state last (88.8), +1.0 [-2.2, 4.2] over JK: OPEN, no room under the ceiling 89.8; the forecast percentages are withdrawn (floor counted once per unit) | step 159, read159.txt, r2244 |
| OUR METHOD (R): score + search, single state heads and KV heads one by one, widths A2, law A2F | N4 98.2: +5.0 [2.5, 7.8] over JK, +10.0 [6.8, 13.2] over KV only (K), +15.5 [11.8, 19.5] over PM-KVQ; N8 91.5: +3.5 [0.0, 7.2] over JK (open), +13.2 [8.8, 17.8] over KV only (K), +19.5 [14.5, 24.5] over PM-KVQ low state, +1.8 [-0.2, 3.8] over JKA (same widths and law, hand order: open), level with the ceiling 89.8; N4 same widths, law and units, hand order (H) 95.5: R +2.8 [1.0, 4.8], so the ORDER by our score is credited at N4 (step 174); STATE LAST with the same units, widths and law (L) 97.2: R +1.0 [-0.8, 3.0], open; KV only at the same widths, law and units (O) 93.0: R +5.2 [2.8, 8.0]; the reinforcement term in the score is NOT the reason: the sum of squares alone gives the same order (step 176, .99); N16 86.5: +0.2 [-3.8, 4.2] over JK (open), +14.5 [10.0, 19.2] over K, +22.0 [16.8, 27.5] over PM-KVQ low state, -2.8 [-6.0, 0.8] to the ceiling 89.2, -2.0 [-5.5, 1.2] to P8 | step 164, r2393 to r2396; step 174; same176.txt |
| does output damage (KL at held law, 32 fixed texts) order lowering times? | yes: JS/JK 1.83 [1.65, 2.02] at equal bytes, JI/JK 1.87, Spearman .964; not better than the trivial rivals STATE LAST .982, bytes .964 | step 157a, r2114 to r2117, read157.txt |

## Now
- Goal status: NOT MET. GOAL (user 12-24): at a fixed memory shrink the recurrent state and the KV cache dynamically and optimally as tokens grow; accept at equal measured PEAK memory over (a) the best static plan that fits at the last token and (b) KV-only narrowing with a fixed state. (b) holds on the 4B by ledger at N4 and N8 but NOT at N16 (PM-KVQ 4 > 3 > 2 with the state fixed at 8 bit: 88.5 against R 86.5, 12-28); peak measured at N4 and N8 only, one text each. (a) holds against all-2-bit only. One model.
- THE CONTRIBUTION (user 12-27): HOW KV and state are lowered gradually TOGETHER: which unit, when, to how many bits. Units: one state head, one KV head's K or V (user 19:33, 19:35); no grouping, no token position yet. Score: half of the squared effect of the unit's error on later log-probs, one constant a memory, a one-time floor; search: greedy by damage a byte, within 1 % of exact (forecast).
- Investigations: E-0194 MAIN, step 164. E-0193 on hold. E-0190, E-0191 to close (tell the user). E-0179 to E-0188 waiting. E-0195 to E-0198 (track kv) closed.
- Running 12-28 00:2x: state last (L) at N4 and N16, KV only matched (O) at N16, baselines GGA+PW static N16 and 2611.38968 N8, N16, law check of step 177 (r2407, r2680, r2681, r2688, r2689, r2696, r2715 to r2725). Next: whether the price of the state is too low.
- 9B: exact gate PASS (r2087). Laws not read until the single-head bound (share of write energy) is frozen.
- Results that hold (levels and numbers in experiments/E-0194/log.md): bits and forgetting move together, and more state bits pay only when the forgetting is held (step 142, +7.0 [4.6, 9.4], 410 hard items, two seeds); HX1017's lead over the published plan is which heads lose old content (steps 91 to 93, 97); joint beats KV only at three lengths and on fresh puzzles (steps 144, 147, 151); fresh maths not shown; the state's later lowering pays +4.0 [1.0, 7.0] (step 148); a width per KV head costs +.7 to 1.1 % kernel time over a width per layer (r2312).
- STANDING RULES from the user: state at most 8 bit + PW; KV 2, 3, 4 only; caps bind per length class; natural answers only; bits and tokens, not MB alone; gs14 first, all 8 cards (4 to 7 shared, our memory limit there lifted 12-27); no 32K runs now.
- Everything that stood here before, word for word: process/notes/now_before_1227-2045.md (older: now_before_1227-1650.md).

## Queue
What the user asked for or is owed:
- 12-27: the gradual joint test with our own score and search, answers with accuracy (main run at N16).
- 12-28 (user): residual window and state floor. Our engine keeps the last 128 to 255 tokens exact and charges 256 (8.4 MB); KIVI keeps 0 to 127 (4.2 MB). The state's floor of 4.45 bit (3.01 code + .40 scale + 1.03 queue) is the hand-set 7 MB budget of E-0136 on, not chosen by our method. User 12-28: keep 256 for now, do not re-measure; state the difference from KIVI in the report. Owed: the floor chosen by the score.
- 12-28 (user, DECIDED): cap = a ratio of the memory with nothing lowered at the target length, exact window at most 128 tokens; how: plan.md step 179 (with Codex c136): engine fix, new prices, then r = .60, .50, .70 (user) at three lengths, ours and the three baselines, about 98 GPU-h.
- 12-28 01:45 (user: "그럼 다시 측정해야 되지 않나? ... KIVI 기존 코드에도 rotation 까지 적용한게 있잖아"; "두번쨰 scale 이 큰의미가 있나 애초에 그만큼 비트를 더 먹는건데"): ONE KV code for all arms = existing KIVI + Hadamard, no second scale; random signs in ALL arms (check read 12-28 02:29: right 71.5 on, 66.5 off, +5.0 [-2.5, 12.5]); measured again under step 179. Every older row of ours or GGA+PW against PM-KVQ / 2611.38968 mixes allocation with the 2-bit code.
- 12-28 02:38 (user: "지금 엔진이 fp16 fake quant kivi 를 쓰나? 커널까지 작업하나?"): accuracy runs hold KV as BF16 values that were quantised (bytes by ledger); packed KV store and read kernel exist (r2312, r2318) for the OLD 2-bit code. Owed: the same under the common code (rotated KIVI + signs, V window by token), then measured peak and tok/s of the arms that are compared.
- 12-28 (user): other memory caps. Today each class has ONE cap = everything at its last width at its last token (+32 KB), the lowest possible and the one that favours lowering the state most. Owed: a cap sweep between that floor and floor + 7.6 MB (where an 8-bit state fits to the end), our method against PM-KVQ with the state at 8 bit.
- 12-27 21:0x: state fixed at 8 bit + KV 4 > 3 > 2 under the same cap (K8), N4, N8, N16: running. GGA+PW: state and KV fixed so that they fill the cap at the last token.
- 12-27 21:4x (user): BASELINES at N4, N8, N16, same items and caps: (1) GGA+PW state + KV, fixed split fitted to the cap (comes out as 2-bit KV) (cSG): in line; (2) published joint quantization 2611.38968 on OUR width menu (KV 4/3/2 x state 8/6/4/3/2, user 21:5x): loss grid, then the pick at each cap; port in test; (3) PM-KVQ with 4 > 3 > 2 and the state fixed at 8 bit (P8, step 172): in line. On file: PM-KVQ 16 > 8 > 4 > 2 with our low state (N4 82.8, N8 72.0, N16 64.5). K8 (our oldest-first lowering on an 8-bit state) was NOT what the user asked: N4 82.0 kept, the rest stopped. BreadthKV at the token stage. All else goes into our method.
- 12-27 18:03: published methods not measured yet: GGA+PW state + static 2-bit KV at N16 (being built), 2611.38968 (wider cap). BreadthKV: only at the token-level stage (user 20:5x).
- 12-27 15:5x: the report draft (search/docs/progress/261214/report_draft_261226.md) rewritten once the main run is in.
- Asked of the user, unanswered: may the no `--time` rule be lifted; AIME 32K; below 2-bit KV or dropping tokens; Search-for-problems scope; freeing /data-store1.

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.

## Facts moved from Now (12-18 21:5x)
- JSD is not the plan score (G-87); its sign against accuracy depends on the harness (E-0153 p1). E-0152: any early change redraws downstream errors.
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
