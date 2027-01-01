**1. What the user wants, and what the results show**

The user wants one method of their own that holds on hybrid models in general. It has three parts: a score and a search for lowering KV and state together as the output grows at fixed memory; a state quantizer for falling widths; and the points that set this goal apart. They have ruled out:
- heuristics;
- gains that come from forgetting or from ending sooner;
- scores made from accuracy;
- forced endings;
- any lead that only comes from rivals using memory badly (12-28 15:50).

The results establish four things:
- **The choice of cuts has almost no room.** On Falcon, nothing lowered minus our method is +0.67 [-0.46, 1.90] (r5213). On Qwen it is +1.0 [-0.2, 2.3] (r5193).
- **Our head score earns nothing.** SP is -0.92 against GGA's order (r5197). The KV-price claim was withdrawn (r5165).
- **The only mechanism shown is delay.** Cutting KV one unit at a time, only when needed, gains +2.7 on Qwen (r5175) and +4.3 on Falcon (r5186).
- **The content loss sits in the starting codes.** It is +4.72 on Falcon (r5213) and +4.2 on Qwen (r5171).

The facts leave two things out:
- **Falcon's start codes are not Qwen's.** Falcon already writes its state once in 9 writes in every arm, yet still loses 4.72. On Qwen, once in 9 recovers +3.50 of the 4.21, leaving +0.70 (r5190). So "the start codes" names two different losses, and Falcon's has never been split: no run in our engine with the state exact, the KV exact, or both (fact 3).
- **The 4.72 may not be a code at all.** It is measured against vLLM, another engine with another sample. On Qwen, that engine-and-sample gap was about 1.4 (not shown).

**2. Cause of what stands in the way**

Three explanations compete for Falcon's start loss:
- **(a) The 8-bit matrix state code.** The KL evidence points here: the 8-bit state alone makes .948 of the starting codes' KL (step 341). This predicts that our engine with the state exact recovers at least 1.9 lines.
- **(b) The 4-bit KV.** This predicts that exact KV recovers the lines.
- **(c) Engine and sampling.** This predicts that our engine with nothing coded scores about Z0 (39.3).

(a) has the best support, but only in KL. KL has ordered state plans against the answers before (r5149-era, 35.4 vs 21.2), so it cannot decide this alone.

Why must the state fall at all? By the records, only for reach:
- On Qwen 8K/16K, the gain inside the rival's reach is +3.44, not shown. The gain over the whole text is +8.0 [4.6, 11.3] (r5142).
- On Falcon, a state fixed at 4 bit reaches 12,236 tokens against 13,644 for the falling state, and the two tie (+0.06).

State bytes are constant while KV grows. Lowering the state therefore buys a fixed number of tokens: ΔT = (S_w − S_floor) / (2-bit KV bytes per token). This pays only where the original model's texts end inside that window.

**3. What follows, and the one test**

**A reach rule for the state (costs no GPU time; write it before step 401 is read).** For each arm of step 401 (Qwen, fixed mean 4/5/6/8 bit, 8K, 4K, counters), predict the method minus F_w as:

  share of the original's texts that end naturally inside (T_w, T_fall] × the ended-right rate

- T_w and T_fall come from the byte ledger.
- The ended-right rate is 95–100 % in every arm (facts).
- No accuracy of a compressed arm is used, and the grouping by the original's length is the one the user asked for.

The rule fails if any cell's measured value lies outside its 95 % interval around the prediction. If it fails, the falling state carries content and its price matters again. If it holds, "the state falls last, and only by the reach the ledger gives" is an output of the arithmetic, not a hand order. That answers "where and why" on any hybrid from its byte ratio.

**The one GPU test: split Falcon's start codes (this is owed 34).**
- **Texts and settings:** the 100 counter texts and seeds of step 400, no cap, one program, matched slots. Batch size alone moves a row by about 0.6 (r5193), so every arm is re-run together.
- **Arms:**
  - Z0: 8-bit state written once in 9 with PW, KV 4 bit.
  - N: nothing coded (FP32 state, BF16 KV), in our engine.
  - S: exact state, KV 4 bit.
  - K: 8-bit state, exact KV.
- **What is read:** right % of the 720 lines, lines both arms wrote, and recall slips.
- **Bar:** M = 1.9 (the frozen bar).
- **U:** unknown. The ceiling is 4.72 [2.43, 7.12] (r5213) minus the engine-and-sample share, which only arm N measures. That is what `gap.md` requires before building anything.

What to do after each outcome:
- **Kill: the upper end of N − Z0 is below 1.9.** Falcon's loss is engine and sampling. The state-code lever is Qwen-only, so contribution 2 is closed for generality.
- **N − S ≥ 1.9, interval above 0.** The state code is the common lever. Use step 360's part split to find which part of the code loses it. Then build one equal-byte code, tested on both families on lines both wrote.
- **Z0 − K ≥ 1.9 on the KV side.** Ask the user whether KV may start above 4 bit while memory is free.

**4. What is not to be done now**

- No new head scores, KV prices or rounding variants. All are refuted: r5197, r5165, r5149, rule371.
- No 2-bit floor: it is under M.
- No Nemotron counters: the model is out on that task.
- No .70/.80 cells, and no Downshift build, until the user answers.

What happens to the owed items:
- **Lost their reason:** owed 22, 25 and 30 (the stored-path price is retired, and Z0 − G2 bounds every cut).
- **Before any claim, not before this test:** owed 2, 43, 49, 52 and 85.
- **Before +3.50 is called repeated rounding:** owed 82.

**Which earlier decision was wrong.** Step 399d rejected once-in-9 because maths texts ended later: −3.0 pooled, while right answers where both arms ended went up +0.68 (r5207). That credits writing at every token with an earlier ending that is a forgetting effect. The user ruled out crediting such effects (12-29 15:1x). The right referee is the original model's own ending rate on the main tasks. The published account (2612.29580) even predicts the opposite direction: rounding to nearest stalls decay and lengthens texts. Also, the facts' phrase "the start codes make the loss on both" joins two different codes. Keep them apart until the test above is read.

**5. What was asked in particular, against published work**

The next work is to settle the start codes by the test above, while the reach rule answers "must the state fall" from the byte ratio.

Once in 9 writes is not ours. LeapQuant (2609.38166; p = 16, with a buffer) and PACE (2610.29545) come first. What neither has is a byte-ratio account of when a falling state is worth anything, or a split of the start loss across two recurrent families.

The strongest rival, PM-KVQ on a GGA+PW state at mean 4 bit, is in the comparison. The lead over it is mostly delay, not our score.

**Question for the user:** may our engine run the nothing-coded row on the main tasks (8K .50/.60), to judge whether once-in-9's later endings are a loss or a return to the original?

Requirements:
- 2026-12-31 "하이브리드 모델들에 일반적으로 통용되는 방법": the test decides whether the start-code lever exists beyond Qwen.
- 2026-12-30 20:29 "state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법": the room for contribution 2 is measured before any code is built.
- 2026-12-24 02:20 / 12-26 02:57, the goal of lowering dynamically at fixed memory: the reach rule says where the state must fall.
- 2026-12-27 18:02 "우리의 할당 방법이 그렇게 나오면 그렇게 가면 되는거": "state last" comes out of the arithmetic, not from a hand order.
- 2026-12-29 15:1x, forgetting and ending gains are not credited to allocation: this is why 399d's rejection is questioned.
- 2026-12-28 15:50, the lead comes from rivals using memory badly: no lead over the rivals is claimed.
- 2026-12-25 12:58 / 12-26 18:33, split by the original's length: used in the reach predictor.
- 2026-12-26 02:44 and 12-28 08:57, a model and not a heuristic: the rule is byte arithmetic with no constants set by hand.
- 2026-12-23 "acc 만 보는게 아니라": lines both wrote and recall slips are read beside right %.
- 2026-12-27 02:4x (8-bit + PW ceiling) and 12-27 03:23 (KV starts at 4): every arm keeps these settings.
- 2027-01-01 11:29 "제미나이 사용 중지": this plan involves no Gemini.
