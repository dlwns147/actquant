# Research review 1226-0345

## Recommendation

**Before price103 is finished, measure in closed loop how much room a joint dynamic score has over a trivial "narrow only when full" policy, at a budget where memory fills early.** Use the same arms as the closed-loop target of step 103, beside forward KL. Let step 104 finish; it is valid and needed.

Why this, now:

1. **The last three days were spent at an operating point with almost no room, and this was found only at 01:27.**
   - At 7 MB only 1.25 MB is actually allocated, because all heads at 2 bits already cost 5.75 MB (`log.md` 01:27).
   - Under one enforced end, about 2 points separate the exact state from any good plan: 93.8 against 91.6 to 92.1 (`plan.md`, step 100).
   - About 100 steps of head attribution were run inside those 2 points plus a stopping effect.
   - The new goal (user 02:42 to 03:20: one score for KV and state, dynamic, fixed memory) is about to start the same way. A score engine (price103) is being built before anyone has measured what the score could win.

2. **In the dynamic setting most of the gain may come free from laziness, not from the score.**
   - On file: at 99 MB the exact state is free until about 9.7K tokens, and 3-bit KV fits to 12.5K beside 7 MB (`draft1.md`, D5).
   - 4-bit and 3-bit KV lose nothing measured (`log.md` 02:42).
   - Any policy that keeps everything exact until memory is full therefore beats every static plan. That gain is already published: PM-KVQ shrinks 16 → 8 → 4 → 2 only once the budget is used.
   - PM-KVQ's own gradient-based block allocation adds "up to 0.84 %" on top of the progressive shrinking ([PM-KVQ](https://arxiv.org/html/2505.18610v1), opened).
   - So the contribution of a score is only the difference between a principled order of narrowing and a trivial one. Nobody has measured that difference here.

3. **Step 103's pass rule cannot show N5 as written.**
   - Its target is forward KL on fixed texts, Spearman ≥ .7 (`plan.md`, "Choosing the score").
   - The project's own records say fixed-text loss does not order closed-loop outcomes:
     - step 96: Spearman .67 and .50, and the harmless loss of the 16 heads priced highest (r1118);
     - step 98: what the noise-free arms said about the 56 heads did not carry to the deployed codec (r1144, r1153);
     - 12-22: Q9 halved window KL and lost accuracy.
   - With "the simplest of G, I, S, V that passes" as the default, the published gradient G may pass on KL and be adopted while still wrong for answers.
   - V, the only candidate aimed at N5, waits on the sister project's value gate, which has not run (`draft1.md`).

## The test

**The ladder.** Closed loop, enforced end, one seed, development items. Choose the budget M so that the exact state plus 3-bit KV fills at about 2K to 4K tokens. My estimate is about 40 to 55 MB; compute it from the byte ledger, not from my arithmetic.

| Arm | Policy |
|---|---|
| E | No limit: exact state, 3-bit KV |
| St | Best static plan sized for the last token |
| Lz-S | Lazy, state first: at fill, state → HX1017 + compensation; then KV oldest-first 3 → 2 as needed |
| Lz-K | Lazy, KV first: state kept exact as long as possible, KV narrowed first |

Freeze these readings before any output:

- **Dynamic gain** = best lazy − St. I expect it to be large; it is the known result.
- **Room for any score** = E − best lazy.
- **Exchange signal** = Lz-S − Lz-K. This is the KV ↔ state trade that N1 exists for.

**A cheaper first rung if the generator cannot narrow KV mid-text.**
- Run the state half only: exact state to token s, then HC, against HC from the first token, in generation under the enforced end.
- This is the closed-loop twin of step 104.
- It uses the map switch that steps 53 and 61 already ran in generation, so little new code is needed.
- I did not check that the switch still runs on the current driver.

**Cost.** About 1.5 GPU-h per arm on 634 items (from r1144, r1149), so 6 to 10 GPU-h for four arms, and 3 for the state half.

**What each outcome changes.**

- **Best lazy within 2 points of E, interval including 0:** there is no room for a score at that budget. Lower M or lengthen the outputs until there is room. If none appears down to the codec floor, the honest result is "lazy narrowing with any sane order suffices", and the mathematical model's job becomes explaining why.
- **Lz-S and Lz-K differ by 3 points or more, interval off 0:** the exchange is real. Each candidate (G, I, S, V) must then predict the sign of that difference, and of two or three further orders, before they are run. This becomes step 103's gate beside KL.
- **A score passes KL and gets the closed-loop sign wrong:** it is dropped whatever its Spearman.

## Against continuing, and the strongest alternative

**Continuing as planned (price103 → panel on forward KL → rule).**
- The engine is sound: r1155 put the adjoint within 1 % of finite differences, and test102 passed.
- It should go on. The change is that the ladder is built beside it and read first, and that no score is chosen on KL alone.

**Strongest alternative nobody has measured: a label-free value V from the project's own forced-end machinery.**
- This is my hypothesis, not on file.
- Define V(prefix) as the chance that the exact model, forced to answer at that prefix, gives the answer it eventually gives on its own. It needs no gold answers, so it stays inside the charter (accuracy as verdict only).
- The enforced-end runs cost 0.4 to 0.9 GPU-h each.
- Cheapest observation: on about 32 held-out non-benchmark maths texts, force the answer at 8 prefixes each. If agreement rises steeply over few tokens, delta_t is concentrated and V is usable as the adjoint's weight. If it is flat or noisy, V is not worth buying here; wait for the sister project's gate.
- Buy it only after the ladder shows room.

**Owed but not urgent:** stochastic rounding in all heads. The record's substitute, DB7 + quad dither at 41.3 against 52.2, covers 2-bit heads only (`log.md` 21:4x entry, line 1821). It matters for a state-only claim, which the user has now set aside.

## Progress

**Six hours (21:45 to 03:40).** About 55 runs, steps 92 to 104.

- **Step 92 (r1105, r1107):** HX1017's retention alone carries the lead: share 1.11 natural, +10.9 of 11.7 under the deadline. The update part carries nothing: −.09 and +1.9 [−1.4, 5.2]. The two parts are additive: interaction −1.1 [−4.9, 2.5].
- **Step 93 (r1095, r1123):** the law is confirmed on never-used items (ratio .95 natural). The clean part is hard maths: +9.5 [3.5, 15.5] against deployed +11.0.
- **Step 95 (r1111, r1133):** the same holds with the update compensated: .91 and .93.
- **Step 94:** the frozen two-sided function I proposed last time ordered K56 and F16 the wrong way round. It is refuted (`log.md` 22:39).
- **Step 96 (r1118):** fixed-text loss under a finite wipe is dropped as a score.
- **Step 98 (r1144, r1153):** the 56 "kept" heads are harmless to lose in the deployed codec. Only the forgetting of the 22 heads transfers (+15.9 of 21.8).
- **Step 99 (r1149):** the first independent-item win of the project's own accuracy-free map over the published cost at equal bytes and equal compensation. Enforced end +5.5 [3.4, 7.6]; hard maths +13.0 [7.0, 19.0]. HC stays 1.6 above.
- **01:27 to 03:26:** the user reset the goal five times in two hours: not length-centred; joint KV + state; from a mathematical model; dynamic; fit the goal, not beat the gradient.
- **Model and tooling:** `draft1.md` and its Codex corrections are a real start on the model. The adjoint is verified (r1155).

**Three days.**
- 12-22: local fidelity fails as an objective.
- 12-23: the write law matters more than widths.
- 12-24: forgetting helps thinking and harms answers.
- 12-25: the cause is the mean law, then retention of old content, and the deadline separates stopping from solving.
- 12-26: a map built from measured loss of old content beats the gradient map on fresh items, and state-only work at 7 MB is found to have about 2 points of room.

**What the last direction established.**
- Established: which part of the law (retention), in both readings, as D2 asked. Also that D1's per-head function fails.
- Left open: which omission of the gradient is at fault, now folded into step 103.
- Never run: the L7 plan and stochastic rounding.
- Pending: step 100 at 6.0 MB, step 101, step 97m, step 104 (r1159).

**Root cause of the stall.** It is not speed or lack of ideas. The work measured mechanisms before measuring room.
- `gap.md` asks for a part to be replaced by its ideal version first, to see how much returns.
- That was done for the cause (step 91) but not for the opportunity.
- The first "how much could any allocation win" number came at step 100, after the user's complaint.
- A second sign of the same habit: results from noise-free arms were treated as facts about the deployed codec until step 98 undid them.
- The ladder is the same correction applied to the new goal on its first day.

## Uncertainties

- I do not know whether the generator can narrow KV mid-text here; the log says only that price103's KV codec is exchangeable. If it cannot, the state half runs first and the KV half depends on the sister project.
- The budget at which memory fills at 2K to 4K is my arithmetic from D5, not the ledger.
- 2-bit KV here is KIVI g128 against KVarN in the sister project; `draft1.md` already lists this mismatch.
- Step 99 is one seed and includes a guard that uses the published damage.
- All mechanism results are noise-free laws on one seed.
- I read `log.md` from 22:39, `plan.md` from step 99, `draft1.md`, the goal card, `gap.md` and `last.md`. I opened no score tables and nothing in qtopics, and ran nothing.

Sources:
- [PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs](https://arxiv.org/html/2505.18610v1)

```review
direction: {next: "Beside price103, run the closed-loop ladder at a budget that fills at 2K-4K tokens: E (no limit), St (best static for the last token), Lz-S (lazy, state narrowed first, then KV oldest-first), Lz-K (lazy, KV first); freeze room = E - best lazy and exchange = Lz-S - Lz-K before output, and make the exchange sign a gate of step 103 beside forward KL. Let step 104 finish.", why: "Three days went into about 2 points of room at 7 MB, found only at 01:27; the new dynamic joint goal is starting the same way, with a score engine before the room is known. Lazy narrowing is published (PM-KVQ) and its gradient allocation adds up to 0.84 %, so a score's contribution is only principled order minus trivial order, unmeasured. Step 103 passes on fixed-text KL, which steps 96 and 98 show does not order closed-loop outcomes.", evidence: "E-0194 log.md 01:27 (floor 5.75 MB, 1.25 MB allocated = 187 tokens of 3-bit KV); plan.md step 100 (exact 93.8 vs 91.6-92.1); r1118 step 96 Spearman .67 / .50; r1144, r1153 step 98 +1.9 [-0.8, 4.4], -0.8 [-2.2, 0.6]; r1149 step 99 +5.5 [3.4, 7.6]; draft1.md D5 (exact state free to 9.7K at 99 MB), V gate not run; plan.md 'Choosing the score' N1-N5; arXiv 2505.18610", test: "634 development items, seed 1, enforced end: E, St, Lz-S, Lz-K at one budget; first rung if KV cannot be narrowed in generation: exact state to s then HC against HC from token 0, the closed-loop twin of step 104", cost: "6-10 GPU-h for four arms (about 1.5 each, from r1144 / r1149); 3 GPU-h for the state rung; engine work for the mid-text KV switch unknown", decide: "if best lazy is within 2 points of E with the interval including 0 then there is no room for a score at that budget: lower the budget or lengthen outputs before more score work, and if none appears the result is that lazy narrowing suffices; otherwise, if Lz-S and Lz-K differ by >= 3 with the interval off 0, each of G, I, S, V must predict that sign and two or three further orders before they are run, a score that passes KL and misses the sign is dropped, and the label-free value proxy is bought next"}
blockers: []
```
