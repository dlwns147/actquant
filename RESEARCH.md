# RESEARCH.md - actquant rloop (the project's state page; rewritten in place, never appended to)

Updated: 2026-12-27 16:50 KST

## Compare against
### D1: fixed memory, KV and state adjusted as the output grows (Qwen3.5-4B, W4; natural answers; equal cap by ledger; accuracy as graded)
N8 = 200 development items the original ends at 6K to 10K, right by 12,288, about 73 MB, two seeds unless said. All arms of a row pair on L40S unless said.
| what | number (items, setting, limit) | run or paper |
|---|---|---|
| ceiling: 8-bit state never lowered (7.6 MB OVER the cap), KV as KV only | N8 89.8 | step 150a, read150.txt |
| best static plan that fits (all KV 2 bit, 4.4-bit state) | N8 54.0 (one seed, other card); N4 69.5 | step 140 |
| published static joint split 2611.38968 at these caps | unmeasured (does not fit these caps; a wider cap is owed) | 2611.38968 |
| published progressive KV, PM-KVQ (our port, no learned K scaling) | N8 72.0; N4 82.8; N16 64.5 (-7.5 [-13.2, -1.8] against KV only, -21.8 [-27.5, -16.0] against JK) | steps 140, 160 / E-0198; r2199, read160.txt; 2505.18610 |
| rival assembled from published parts (KD; weak, 19 below KV only) | N8 59.2 | step 150, r2076 |
| KV only, 4 > 3 > 2 oldest first (K) | N8 78.2; N4 88.2; N16 72.0; fresh F4 90.2, F8 95.0, F16 76.0 | steps 144, 147, 151 |
| KV only with the automatic plan and corrected writes (KAr), the rival that counts | N8 83.0; fresh F16 74.0 | step 153, r2072; step 156 |
| STATE LAST, KV to 2 bit first (JL): a possible answer of our own search, no published rival (user 12-27) | N8 89.0 | step 152, r2030 |
| hand order: KV to 3, state once, KV to 2 (JK) | N8 88.0; N4 93.2; N16 86.2; fresh F4 95.0, F8 98.8, F16 86.5 | steps 144, 147, 151 |
| our best: automatic plan in the hand order (JKA), state lowered once | N8 89.8 (by value 91.5); fresh F16 84.5 | steps 149, 156; r2015, r2138 |
| JKA against KAr | N8 +6.8 [3.0, 10.8]; fresh F16 (100 puzzles x 2 seeds) +10.5 [3.0, 18.0]: won on both; writes not shown matched | steps 153, 156; r2072, r2082, r2138 |
| JK against STATE LAST | -1.0 [-3.8, 1.8]: open | step 152 |
| score + search against STATE LAST and against JK (KV by token blocks, hand state plan) | N8 89.0: +0.2 [-2.8, 3.2] over gradual state last (88.8), +1.0 [-2.2, 4.2] over JK: OPEN, no room under the ceiling 89.8; the forecast percentages are withdrawn (floor counted once per unit) | step 159, read159.txt, r2244 |
| score + search, KV by layer and state by head (user 12-27 19:29 to 19:33) | not measured; needs N16's ceiling first | step 164 |
| does output damage (KL at held law, 32 fixed texts) order lowering times? | yes: JS/JK 1.83 [1.65, 2.02] at equal bytes, JI/JK 1.87, Spearman .964; not better than the trivial rivals STATE LAST .982, bytes .964 | step 157a, r2114 to r2117, read157.txt |

## Now
- Goal status: NOT MET. GOAL (user 12-24): at a fixed memory shrink the recurrent state and the KV cache dynamically and optimally as tokens grow; accept at equal measured PEAK memory over (a) the best static plan that fits at the last token and (b) KV-only narrowing with a fixed state. (b) holds on the 4B by ledger (N4, N8, N16, fresh puzzles); peak measured at N4 and N8 only, one text each. (a) holds against all-2-bit only. One model.
- THE CONTRIBUTION (user 12-27 evening): HOW KV and state are lowered gradually TOGETHER: which unit, when, to how many bits. Steps 157b (prices, search), 158 (driver, done), 159 (generated answers with both going down step by step, not gated) are the main line.
- USER 12-27 15:40 and 16:3x: the contribution is HOW it is decided (KV score, state score, one unit, search); the work as a whole has no core yet and the state is not lowered gradually. True. No replication arm is started before steps 157 / 158 answer.
- Reply owed: the gradual test (told: tonight).
- Investigations: E-0194 MAIN (this question). E-0193 on hold. E-0190, E-0191 to close (tell the user). E-0179 to E-0188 waiting. Track kv (another session): E-0195 to E-0198, handed to the lead 12-27 19:33, closed; nothing runs.
- Running: forks of the state's middle widths (r2228 to r2230, r2245 to r2257). Step 161 main stopped by the user's change of unit. Agents: driver and forks of step 164 (KV by layer), price and search 164, refill + packed store.
- Next: layer forks f164, one score per head and per KV layer (step 103's price, linear, floor taken out) checked on withheld texts; ceiling on N16; then the main run where there is room; 2611.38968 at a wider cap; BreadthKV.
- 9B: exact gate PASS (r2087). Laws not read until the single-head bound (share of write energy) is frozen. Used as a frozen forecast of the search.
- Results that hold (levels and numbers in experiments/E-0194/log.md): bits and forgetting move together, and more state bits pay only when the forgetting is held (step 142, +7.0 [4.6, 9.4], 410 hard items, two seeds); HX1017's lead over the published plan is which heads lose old content (steps 91 to 93, 97); joint beats KV only at three lengths and on fresh puzzles (steps 144, 147, 151); fresh maths not shown; the state's later lowering pays +4.0 [1.0, 7.0] (step 148).
- STANDING RULES from the user: state at most 8 bit + PW; KV 2, 3, 4 only; caps bind per length class; natural answers only; bits and tokens, not MB alone; gs14 cards 0 to 3 first; no 32K runs now.
- Everything that stood here before, word for word: process/notes/now_before_1227-1650.md (older: now_before_1224-0235.md).

## Queue (last progress)
- [12-19 18:3x] G-91 better than the gradient: K4 and the width law retired; next = idea cycle 1219-1822-G_80-S1.
- [12-19 00:5x] R: G-90 cost models from any field: 6 gated in two rounds, none gave a design (lup1 known); strategy review 3 done (DEC-1219-b); fpt1 known; ops1 known; E-0155 p2 undecided; next from the joint plan.
- [12-18 23:5x] R: G-80/G-81 KV cost model: note kvft1 (Codex) = no test now: no candidate differs from the strongest full K/V rival with a clear margin (E-0151 already has DEFECT key score wrong, gradient right on K4V2 vs K3V3). Blocker: a new account of finite K/V error during long decoding -> an area of the next G-90 batch.
- [12-17 09:5x] 72 MB joint loss: interaction term (G-56, P68HG).
- [12-17 07:2x, blocked until a D1 method beats the incumbent on dev] method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.

## Facts moved from Now (12-18 21:5x)
- JSD is not the plan score (G-87); its sign against accuracy depends on the harness (E-0153 p1). E-0152: any early change redraws downstream errors.
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
