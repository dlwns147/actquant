# What to do next in E-0194

**Short answer: no solution of our own is left worth testing inside the setting the user allowed.** The score and search have no room to show a gain, and a state code at the same rounding rate has nothing to win on the three main tasks. The one permission worth asking for is widths below 2 bit, KV first.

## 1. What the user wants and what the results show

**What the user wants.** A better score and search, or a better state quantizer, for lowering KV and state together during generation. It must be more than a mix of published parts, hold across hybrid models, and win on MATH, ZebraLogic and KOR logic at equal measured memory.

**What the user ruled out:**
- heuristics, added forgetting, and scores built on whether the text ends;
- token positions, grouping and eviction;
- caps of .70 and .80 for now; a memory pool shared by several texts ("later");
- a state above 8 bit, and state codes without the write queue (PW);
- counting our lead over the published methods as progress: "existing methods use the memory badly" (12-28 15:50).

**What the results establish:**
- **At .60, lowering costs nothing.** Nothing lowered minus our method is −1.17 [−4.08, 1.75] (step 407). On KOR logic it is −0.48.
- **At .50, the lowering steps themselves cost almost nothing.** Among texts that end inside our method's memory limit, nothing lowered minus the method is +0.83 [−1.96, 3.67] (step 407). Falcon-H1R on counters gives +0.67 (step 400).
- **The whole .50 loss is length.** W4 alone minus the method is 6.0 [2.8, 9.1] points. At .50, 617–674 of 768 state heads and all KV already sit at 2 bit.
- **Order and price do not matter.** The plain rule (all KV cuts first, then the state) ties our joint queue: 60.7 / 60.5 / 60.8 (step 406). Choosing a schedule per text gives nothing (steps 415 and 416).
- **Every state code of ours at the same rounding rate failed** (steps 410, 412, 417, 418, 418 b). The published rule of rounding once in 9 writes lowers KL, but loses 3.0 points in answers on the main tasks (−6.0 on maths), because texts end later.
- **The starting codes cost nothing that shows on the main tasks:** +0.42 at the target length (step 408), −1.44 on KOR logic. They do cost content on the counter task (+3.5 to +4.2 on Qwen; +3.1 from the state on Falcon).

**What the facts sheet leaves out:** steps 401, 404 and 406 (the falling state pays only in length; the plain rule ties), and the step 399 d loss in answers.

**What stays unexplained:**
- why a lower KL lengthens maths texts;
- the 10–28 point gap in texts that end, between our setup and the 16-bit original (room76).

## 2. The cause

There are three competing explanations:
- **(A) The lowest setting binds.** At .50 every unit is at its floor, so no choice remains; at .60 there is slack, but cuts cost nothing. This predicts that a text's answer is unchanged by the cuts, and that accuracy follows the bytes of the floor.
- **(B) The cuts damage texts and make them longer.** This predicts the method ends fewer texts inside the wall than the nothing-lowered arm does. Measured: +0.83, not shown.
- **(C) The starting codes lose content.** This predicts losses among texts that do end. Measured on the main tasks: none shown.

**(A) is best supported.** The floor at 4K .50 is 30.7 MB: 2-bit KV 20.6 (67 %), state 5.75, exact window 4.2. With KV at 2 bit and the state at 2 bit plus the write queue, taking a unit down costs almost nothing, so no score or search has anything to decide. This is why every order, price and code test returned a tie.

## 3. What follows

**Gains inside the allowed setting (project bar M = 3 points):**
- **Score or search:** at most 1.75 at .60, 0 to 2 at .50 (facts line 23). U is below M, so this lever is closed.
- **State code, main tasks:** the starting codes cost +0.42, with the interval [−2.67, 3.50] around zero. The lever is closed.
- **Smaller state floor:** at 4K, +10 % of the memory buys 9.2 points from 6.1 MB, about 1.5 points per MB. That rate falls to about 0.9 points per MB at 8K and 0.3 at 16K. Removing the whole write queue (1.6 MB) is worth at most 2.4 / 1.4 / 0.5 points at 4K / 8K / 16K, which is below M. It is also forbidden, because PW stays in every arm.

**Nothing of ours is left inside the setting.** The one permission is: **let KV and state widths go below 2 bit (1 bit).** With that, the .50 floor stops binding, and a 1-bit cut would cost real damage, so a score would have something to decide again.
- **U is 6.0 points:** the W4-alone minus method gap (r5288), all of it texts longer than the floor holds. That is at least M.
- **L is unknown:** nobody has measured what a 1-bit unit costs.

**ONE test to run first.** It is a measurement only, so it needs no permission. It extends the planned step 411 from the state to KV, because KV is 67–85 % of the floor bytes.
- **Setup:** Qwen3.5-4B, the working method's own .50 cuts, 8 texts of 7,500 tokens.
- **Arms:** the last-cut units held at 2 bit, against the same units at 1 bit. Use the published KIVI g128 and GGA+PW codes with 1-bit grids, and charge every scale byte. Run state and KV apart.
- **Reading:** KL per byte freed, against the 2-bit step.
- **Kills it:** 1-bit costs more than 2× per byte in the tail for both KV and state.
- **If it passes:** put the question to the user, with the number. If the user says yes, the answer test is the method with 1-bit entries added at 4K and 8K .50 (200 items × 2 seeds) against the method without them, then on Falcon-H1R. It fails if the gain's upper end is below 3, or if accuracy among texts that end drops by 2 or more.
- **If it fails:** tell the user plainly that no setting inside the menu, or one step outside it, gives a method room.

## 4. What not to do now

- No more state codes at the same rounding rate. No once-in-9 rounding in answers. No order, price or per-text schedule tests at .50 or .60.
- Do not report step 414 (+6.5 at the rival's peak) as progress. It is a memory-use lead.
- Owed items whose reason is gone: 25 and 93 (no new score goes to answers), and 94 (step 417 came out between its bars).
- Owed 95 and the 8K peak run (r5362) may finish as rows in the table only.

**Wrong earlier decision:** on 01-02 00:02, step 417 was put first even though steps 408 and 409 had already shown the starting codes cost nothing on the main tasks. Its branch "then answers on three tasks" had no ceiling behind it. Also on 01-01 20:18, the width below 2 bit was aimed at the state, which is the small share of the floor bytes.

## 5. What was asked, and prior work

**Root cause:** the floor binds, not the choices.

**Solution inside the setting:** none.

**Prior work:**
- PM-KVQ lowers KV as memory fills, down to 2 bit, with no state.
- 2611.38968 uses one uniform KV width and one state width, picked from a grid.
- Downshift lowers KV precision across requests, with no state.
- 2610.15755 organises the memory of several requests (shared pages against separate pools) but never changes precision.

None of them lowers KV or state below 2 bit during generation. The strongest rival on file, PM-KVQ on a GGA+PW state at a mean of 5 bit, is in our comparison.

A shared pool is not the permission to ask for: a score in a pool can win at most what the cuts cost, which is 3.67 or less.

**Question for the user:** May the KV and state width menus go below 2 bit, for example 1 bit, since at .50 all KV and 617–674 of 768 state heads already sit at 2 bit, and the whole 6.0-point gap to W4 alone is texts longer than that floor holds?

Requirements:
- 2026-12-27 03:23 "애초에 우리 kv 탐색공간은 2 3 4 이지 않나": the menu is not widened without asking; it is the one question put to the user.
- 2026-12-28 15:50 "지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임": step 414's lead is not counted as progress.
- 2026-12-29 17:00 "더 나은 점수, 방법, 해결책을 찾는게 목표": every lever judged by U against M; closed ones are said to be closed.
- 2026-12-28 07:49 "더 낮출수 없으면 끝내야 하지않나": kept; the floor is what binds.
- 2026-12-26 01:41 "이렇게 답을 길게 하냐 여부만 가지고 결정해도 되는거냐고": the answer test also fails on accuracy among texts that end.
- 2026-12-28 10:46 "나중에 확장할 일이지 지금할일이아닌데" (shared pool): not proposed; its ceiling shown small.
- 2026-12-27 02:4x "8비트 pw를 상한으로": the starting-code lever is not proposed.
- 2026-12-28 08:28 "PW는 모든 state quant 에 넣는게 아니냐고": the write queue is kept; removing it is ruled out and under M.
- 2027-01-01 17:38 "80%까지는 당장 재지 말고": only .50 and .60 are used.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법": the answer test repeats on Falcon-H1R.
- 2026-12-29 23:41 "토큰 단위는 지금 규려할게 아니라니까": units stay a state head and a KV head's K or V.
- 2027-01-01 23:50 "W4만 적용한 모델과 정답률이 같은 가장 작은 메모리 <- 뭔소리지?": that claim is not proposed.

Sources:
- [Joint KV-Cache and Recurrent-State Quantization (2611.38968)](https://arxiv.org/pdf/2611.38968)
- [Native Dual Pools or Shared Paging? (2610.15755)](https://arxiv.org/pdf/2610.15755)
- [Hybrid models meet SGLang](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)
- [DASC (2608.30386)](https://arxiv.org/pdf/2608.30386)
- [Run Exact, Rest Compressed (2612.07603)](https://arxiv.org/pdf/2612.07603)
- [HYPIC (2607.01299)](https://arxiv.org/pdf/2607.01299)
- [KVBuffer (2605.19049)](https://arxiv.org/pdf/2605.19049)
- [Retrofitting Linear Attention into Diffusion LMs (2608.06628)](https://arxiv.org/pdf/2608.06628)
- [Tandem (2610.26660)](https://arxiv.org/pdf/2610.26660)
- [pytorch.org post](https://pytorch.org/?p=6054)
