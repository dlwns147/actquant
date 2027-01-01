# What to do next in E-0194

## 1. What the user wants, and what the results show

**What the user wants.** A principled score and search that lower the KV cache and the recurrent state together, head by head, as the output grows under a fixed memory limit. They also want a quantizer for the state while its width falls. The method must hold for hybrid models in general.

**What the user ruled out:**
- Scores built from "the text does not end", and credit for forgetting.
- Grouping, token positions, caps of .70 / .80 for now, and 32K runs.
- A state above 8 bit + PW.
- Answering with reference rows instead of causes (01-01 18:59).

**What the results establish:**
- **Cuts cost almost nothing.** At .60, nothing lowered against our method is −1.17 [−4.08, 1.75] (r5268). At .50, among texts that end inside their memory wall, it is +0.83 [−1.96, 3.67]. On counters it is +1.0 (Qwen) and +0.67 [−0.46, 1.90] (Falcon, r5213).
- **Where the gains come from.** Two things earn answers. Lowering only when memory is full earns +2.7 (Qwen) and +4.3 (Falcon). Letting the state fall earns +10 over the best fixed width, and all of that is longer reach (r5228).
- **Our own prices earn nothing.** Our head price lost to GGA's order. The claim for our KV order was withdrawn. The interleaving rules are level (r5263).
- **The loss is in the starting codes.** On Qwen counters it is +5.7 to +7.1, of which +3.5 is the every-write rule (r5190). On Falcon the state code costs +3.1 and the KV code +2.0 (r5239).

**What the facts leave out:**
- The Falcon 2×2 of the starting codes (r5239).
- At .50, 617 to 674 of the 768 state heads and all 64 KV units end at 2 bit. The order of cuts has almost nothing left to decide there.
- The largest loss on record is still unassigned. Inside the same wall, the original model ends 10 to 28 points more often than our method (r996).
- Two things are unexplained:
  - Rounding the state once in 9 writes keeps more content on counters, yet on maths it costs −6 because texts end later (r5207).
  - Stochastic rounding helps Falcon but costs Qwen 1.6× to 25× more.

## 2. The cause

**(a) The score.** A cut's damage is its per-token harm times the tokens it is held. Lowering only when full makes cuts late. At .50 they also all end near the floor. So no ordering has anything to win.
- The rival account is that our score misses a term (feedback, time held, direction). It would predict a large gap between "nothing lowered" and our method that the score fails to capture. That gap is about 0, so this account is refuted.
- The lever is closed at .60 by the rule in `gap.md` (the smallest gain that would change a choice, M, against the most any fix could return, U). M = 3 points. U = 1.75, the upper end of step 407 (r5268). U < M, so the lever is closed.
- At .50 it is parked: the point is 0.83, and the misses are texts longer than the wall.

**(b) The state code.** The loss is re-coding the 8-bit state at every write and feeding each rounding back through the recurrence. It is not the falling widths: keeping the state at 8 bit changes −0.38 / −0.25.
- One rounding is harmless. Coding the exact state afresh at each fold gives KL −.001 on Falcon-H1R.
- In equations: e_t = A_t e_{t−1} + η_t, with A_t = α_t(I − β_t k_t k_tᵀ) for the Qwen3.5 recurrence (Gated DeltaNet) and α_t·I for Mamba-2. The error read at token t is q_tᵀ Σ_j Φ(t,j) η_j, and its energy includes the cross terms 2Σ⟨Φη_i, Φη_j⟩.
- On Falcon the errors are one-sided. Giving them a random sign leaves .025 of the KL, so the cross terms dominate. On Qwen, the measured ratio of accumulated to independent error is 1.7: the errors are nearly independent, and variance dominates.
- This one equation predicts both family differences on file:
  - Stochastic rounding helps where the cross terms are large (Falcon) and hurts where they are small (Qwen).
  - Fewer roundings (once in 9) help on Qwen.

Whether the state code matters on the main tasks is not measured.

## 3. The one test first: owed item 89, the 2×2 of starting codes on the main tasks

**Setup:**
- Qwen3.5-4B, W4 awqclipstd, our engine, nothing lowered.
- The same slot count in every arm: batch alone moves a row by about 0.6.
- Maths + puzzles at 4K and 8K (the step 407 items), plus KOR logic at 4K and 8K (the step 408 items). KOR's 16K class is left out: the uncompressed model is right on only 14 %.
- Two new draws.

**Arms:**

| Arm | State | KV |
|---|---|---|
| CC (= Oz) | 8-bit + PW, coded every write | 4-bit KIVI g128 |
| XC | exact FP32 | 4-bit |
| CX | 8-bit | exact BF16 |
| XX | exact | exact |

Beside them, the W4-only vLLM row the user ordered at 18:03.

**Reading:**
- Verdict: right answers at the target length.
- Shown beside it only: the share that ends inside the .50 wall.
- M = 3 points pooled, from the room rule of step 407.

**What to do after each outcome:**
- **XC − CC ≥ 3, interval above 0:** the state code carries the main-task loss. Build the solution below.
- **CX − CC ≥ 3:** ask the user whether KV may start above 4 bit while memory is free.
- **Both < 3, but vLLM − XX ≥ 3:** the engine is at fault. Repair it before any claim.
- **All < 3 (this kills the line):** the 10 to 28 points are W4 plus the prompt form, and the user fixes the weights. Both contributions then have no room on these tasks and caps. Tell the user.

**The solution, only if the state carries the loss: a re-coding period per head in the same queue as KV.** The period P_h (writes between codings) becomes a unit choice priced by damage per byte, with the queue bytes charged:

E_h(P) = σ_w² g_h [1 + 2Σ_m ρ_h(mP) a_h^{mP}] / (P(1 − a_h^{2P}))

- ρ_h is the lag correlation of successive rounding errors, measured on calibration text with no accuracy.
- PACE Eq. 5 is the case ρ = 0. It gives the longest periods to slowly forgetting heads. This form gives them to heads with high ρ instead, which predicts a large gain on Falcon and little on Qwen.
- Kill: less than 10 % KL gain over a uniform once-in-9 at equal bytes on calibration text. A per-head rule of this kind already failed once (rule371), so it must pass this before any answers run.

## 4. What is not to be done now, and which decisions were wrong

**Not now:**
- Any order, price or unit test at .50 / .60 on maths and puzzles: U < M.
- New rounding variants before the 2×2.
- Caps of .70 / .80, 32K runs, a shared memory pool.

**Decisions that were wrong or have lost their reason:**
- The 01-01 02:07 closure "always nearest" does not hold on Falcon. Stochastic rounding there gave +1.6 [0.18, 2.93] (r5240).

**Owed items:**
- **Lost their reason:** 25 (step 407 is a stronger ceiling), 44 (Nemotron is out for answers), 35 (waits on the 2×2), and 58 (.80 is stopped).
- **Before any table is told:** 2, 43, 49 and 52. They are not needed before the test.

## 5. What was asked in particular

**(a) Is there room for a better score?** None at the settled caps on these tasks. A score can only matter where cuts are held over most of a text and their widths stay above the floor. Inside the goal, that is several texts sharing one memory limit (G-28, memory by batch): texts of different ages compete there, so on-demand delay cannot make every cut cheap.

**(b) A better state quantizer?** It is decided by the test above.

**Nearest published work:**
- PACE (2610.29545) and LeapQuant (2609.38166) use one global period, no cross term and no joint queue.
- 2611.01864 shows the positive cross terms, but does no allocation.
- LinQuant (2610.39418) is about prefill operands only.
- The strongest method on file is in our comparison: PM-KVQ on a fixed GGA+PW state.

**Question for the user:** may texts that share one memory limit come now, since that is the setting where a score must matter?

Sources: [PACE](https://arxiv.org/pdf/2610.29545), [2611.01864](https://arxiv.org/pdf/2611.01864), [LinQuant](https://arxiv.org/abs/2610.39418), [2611.38968](https://arxiv.org/pdf/2611.38968), [2609.39185](https://arxiv.org/pdf/2609.39185), [2610.15139](https://arxiv.org/pdf/2610.15139), [2609.30950](https://arxiv.org/pdf/2609.30950)

Requirements:
- 2027-01-01 18:59 "왜 score 나 state dynamic mixed precision quant에 대한 근본적인 원인 해결책에 대흔 프로세스를 안밟지?" — met: a cause for each of (a) and (b), a conditional solution with its equation, and one deciding test. The W4 row is kept as a reference only.
- 2027-01-01 18:03 "아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?" — met: the test carries KOR logic.
- 2027-01-01 17:38 "80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?" — met: no .70 / .80. The score gap is answered as U < M at .60.
- 2026-12-29 17:00 "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지" — met: the score lever is closed by its ceiling, not by claims.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음" — met: the verdict is right answers. The share that ends is shown beside it only.
- 2026-12-27 02:4x "8비트 pw를 상한으로 두고 하라 했잖아" — met: the starting code tested is 8 bit + PW.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임" — met: the cause is stated for both families (Falcon's 2×2 is on file) and the proposed rule uses a term measured per family.
- 2026-12-25 12:58 "32k도 많으니까 지금은 더 적은 거 위주로 분석하고" — met: 4K and 8K only.
- 2026-12-28 10:46 "아니 나중에 확장할 일이지 지금할일이아닌데" — respected: the shared limit goes to the user as a question and is not run.
