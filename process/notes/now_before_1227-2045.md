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

