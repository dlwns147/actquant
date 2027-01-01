# What to run next in E-0194

## 1. What the user wants, and what the results show

The user wants one method of our own. It should be a score plus a search that decides which state head or KV head goes down, when, and by how many bits, at a fixed memory as the output grows (12-27 17:48, 12-28 06:13). It should also include a state quantizer suited to widths that fall during generation (12-30 20:29), and it must work on hybrids in general (12-31 02:27).

The user has ruled out:
- scores built on whether the text ends (12-26 02:44, 12-29 15:1x)
- grouping units, token positions, or fp16 state (12-27, 12-29 23:41)
- comparing allocations for their own sake (12-24, 12-26 18:5x)
- treating a lead over badly-used rivals as our contribution (12-28 15:50)

The results show three things:
- At .50 the method (Og) leads every PM-KVQ form. The lead is mostly longer reach.
- Our head price is retired (step 383).
- On the counters, all of the lead over PM-KVQ on a 5-bit state comes from cutting KV one unit at a time, only when the next token does not fit (steps 391 and 393).

The facts sheet leaves out three results:
- **Step 391's "our KV price earns answers" is finishing, not content.** The gain is +39 texts ended of 800, and texts both arms ended differ by −2. On the counters it is −0.28. Step 390 already labelled the same kind of gain as finishing.
- **The switch to rounding at every write was decided on main tasks, where finished texts are 95–100 % right in every arm.** Those tasks cannot see content. On the counters, our older code beat the plain one by +2.5 [0.9, 4.2] at .60 (r4928).
- **The only map of where the lines go is for rounding once in 9 writes.** It shows about 3.1 lines lost, split about evenly between starting codes (1.69) and cuts (1.72). Under every-write rounding the loss is about 8.3 lines (53.9 against 45.6), and that has not been split.

## 2. What stands in the way: where the 7 to 8 lines go

There are four competing explanations:

- **A. Every-write rounding of the starting 8-bit state.** Nearest rounding at every token stalls erase and decay (2612.29580). On interleaved counters that leaves old values in place, which shows up as recall slips. The evidence: 8-bit KL is 2.97× higher at every write than once in 9 (step 373). Once in 9, nothing lowered sits 0.8 under uncompressed. Under every write, the loss grows by about 5 lines.
  - Predicts: uncompressed − Oz ≈ 5–7 lines; Oz9 − Oz ≈ +3 to +5; Ok − Og and Ot − Og each ≤ 1.
- **B. The cuts themselves, made worse by every-write rounding.** At 4 bit, every write costs 6.45× the KL of once in 9.
  - Predicts: Oz − Og ≥ 4, with Ok − Og ≥ 2.
- **C. The 4-bit KV starting code or the prompt coding.**
  - Predicts: Oz_s − Oz ≥ 3, where Oz_s is Oz with KV kept in bf16.
- **D. Reach (texts stopped when memory is full).** The gap between .50 and .60 is only 1.4 lines, so this is a small part.

A is the best supported.

## 3. The one test to run first

Run step 399 (`mk399.py`) on the Qwen3.5-4B counters: 100 texts, 720 lines, the same texts as steps 340/342/355, and plain nearest + PW (the fp8 write queue) at every write unless stated. Add two arms to it:

| Arm | What it is |
|---|---|
| Oz | nothing lowered, as prepared |
| **Oz9** (new) | the same as Oz, but coded once in 9 writes, with the current prompt coding |
| **Oz_s** (new) | the same as Oz, but with KV in bf16 |
| Ok | Og with the state kept at 8 bit |
| Ot | Og with KV kept at 4 bit |
| On | Oa's ordered list of KV steps, taken in two lots at Od's tokens |

Every arm is paired with the uncompressed row (53.9). Cost is about 0.7 GPU-h per arm, about 5 GPU-h in total, against about 195 left.

What each difference answers:
- uncompressed − Oz: loss from the starting codes
- Oz9 − Oz: how much of that is the write rule
- Oz_s − Oz: how much is the KV code
- Oz − Og: loss from all cuts
- Ok − Og: the state cuts' share
- Ot − Og: the KV cuts' share

**M and U.** M = 1.9 lines, the project's bar. The most a better cut score or search could gain on the counters is U = Oz − Og. On file, with rounding once in 9, that is 1.72 [0.93, 2.49] (`facts.md` item 5). For every-write rounding U is unknown, and this test measures it.

**Step 393's question (is the gain when KV falls, or which units fall how deep):** Oa − On measures *when* and On − Od measures *which units and how deep*. I expect the gain to be *when*. Og − Ob is −0.28 on the counters, so the order of units adds nothing there, and Oa spreads its cuts over time, which keeps the mean KV bits over the text higher.

**After each outcome:**
- **Oz − Og < 1.9 at both caps:** the counters cannot judge any cut score or search (U < M), and that lever is closed on this task. If A also holds, the 5 or so lines are in the state write rule. Then the question to the user decides the rule, and contribution 2 is a write rule for falling widths. It must be set against PACE's periodic encoding and LeapQuant's buffer, which already show per-token against periodic rounding.
- **Ok − Og ≥ 1.9:** price the state cuts under the write rule they actually run with.
- **Oz_s − Oz ≥ 3:** ask the user whether KV may start above 4 bit.
- **When wins (Oa − On ≥ 1.9):** the rule "one unit at a time, only when the next token does not fit" is only greedy cutting at the cap, the same move as Downshift and ARKV. Name it as such, not as ours.

**Next model:** Falcon-H1R-7B, with the same Oz / Oz9 / Oz_s rows, after step 398. It is readable now (44.0 %), and starting codes were 70.8 % of its KL (step 338).

## 4. What not to do now

- **No more KV-order or exchange-rate arms.** Step 391 on the counters and steps 390 and 395 show no content gain. Steps 396 and 397 may finish, but nothing should be added to them.
- **No new head price and no new rounding variants** before the split. Stochastic rounding (step 373) and stall-gated rounding (step 394) are already refuted on Qwen.
- **No once-in-9 runs on the main tasks** until the user answers question 4.
- **No Nemotron counters.** The uncompressed model gets 6–16 % of lines right.
- **Correct two earlier decisions:**
  - "Our KV price earns answers" (step 391) should be restated as finishing, like step 390.
  - The 01-01 02:20 closure that adopted the plain every-write code rested on tasks that cannot see content. Reopen it if Oz9 − Oz ≥ 1.9.
- **Owed items:** owed 74 is this test. Owed 43, 49 and 52 (running the rivals' original code) come before any final table, not before this test. Owed 25 and 30 lost their reason when our head price was retired.

## 5. What was asked in particular, and published work

The question is the right one, but it is missing Oz9 and Oz_s. Without them, "the starting codes" cannot be told apart from "the write rule".

The nearest published work on file:
- **2612.29580:** nearest rounding stalls the state, at bf16; moving the slow heads to fp32 removes 88 % of the damage. It has no 2–8-bit widths, no PW, and no falling widths.
- **PACE (2610.29545) and LeapQuant (2609.38166):** periodic rounding, at one fixed width. PACE's Table 3 at INT4 gives dP = 1: 76.7 against dP = 8: 84.1, but resident bits rise as well.

A live search found nothing newer that compares per-token and periodic rounding in GatedDeltaNet. It turned up 2612.02307, which mentions both kinds; I did not open it. The strongest rival for the goal, PM-KVQ on GGA+PW, is in the comparison (H).

**Question for the user:** should every arm, rivals included, use rounding at every write (as published) or once in 9 writes (which keeps more content but finishes fewer texts)?

Requirements:
- 12-27 17:48 "같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여" — met: the test splits *when* from *which units and how deep*, and measures U for any decision rule.
- 12-28 15:50 "성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임" — met: no rival rows; the test targets the method's own loss against uncompressed.
- 12-26 02:44 / 12-29 15:1x (ending is not the axis) — met: step 391's gain is reclassified as finishing; the test is content on counters.
- 12-23 "acc 만 보는게 아니라 generated tokens, logits" — met: lines both arms wrote and recall slips are read, not only right %.
- 12-30 20:29 contribution 2 (state quantization for dynamic widths) — met: Oz9 − Oz decides whether the write rule reopens it.
- 12-31 02:27 "다른 하이브리드 … 일반적으로 통용되는" — met: Falcon-H1R-7B next with the same rows.
- 12-31 20:35 (write rule: "뭐에 맞춰서 하는게 맞지?") — put back to the user as the one question above.
- 12-27 19:29 / 12-29 23:41 (units, no token positions) — met: units stay one state head and one KV head's K or V.

Sources:
- [arXiv 2612.02307, Compressing Gated DeltaNet States with a Shared Value Basis](https://arxiv.org/pdf/2612.02307)
- [NeurIPS 2026, When Dynamic Scaling Fails](https://neurips.cc/virtual/2026/173810)
- [arXiv 2609.04098, Why Gated DeltaNet Survives 4-Bit Quantization](https://arxiv.org/pdf/2609.04098)
