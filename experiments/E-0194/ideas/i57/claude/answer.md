**1. What the user wants, and what the results show**

The user wants better methods, not a mix of published parts. Contribution 1 is a score and search for lowering KV and state together as the output grows. Contribution 2 is a state code that works while widths fall. The setting is fixed: KV at 4/3/2 bits, state at 8 down to 2 bits with PW, caps at .50 and .60, and each state head and each KV head's K or V decided alone. The user does not credit texts that merely end, does not want accuracy used inside a score, and does not want the setting widened (01-02 02:10). The only progress they count is the chain of related work, then gap, hypothesis, solution and method (01-02 15:57).

What the results establish, on content (the counting task):
- **When a unit is cut matters.** Cutting one KV unit at a time, only when the next token does not fit, beats two lots at PM-KVQ's fixed tokens with the same order and steps: +2.7 [1.1, 4.3] on Qwen, +4.3 [3.5, 5.1] on Falcon. In the Qwen run (r5175), recall slips fall by 0.83 per 100.
- **Which unit is cut hardly matters, among sensible orders.** Our KV price against PM-KVQ's order: −0.2 on Qwen. Our state-head order against GGA+PW: 45.4 against 45.6.
- **The facts sheet leaves something out.** Shuffled state orders lose 12.0 [6.2, 17.8] on the main tasks at 8K .50, and 26 to 37 lines on counters (results 425, 437). So the choice of unit matters a great deal at a coarse level (keep the slow heads). Any decay-aware price gets that, including GGA's published one. It is saturated, not absent.
- **The method is close to the uncompressed model on content.** Nothing lowered beats the method by only +1.0 [−0.2, 2.3] on Qwen and +0.7 [−0.5, 1.9] on Falcon.

**2. Cause**

- **A. Exposure (best supported).** Damage ≈ Σ_u r_u·H_u, where r_u is a unit's damage rate per token once lowered and H_u is the number of tokens it is held at the lower width. Every cut is irreversible. The rate is flat from the first token for KV, and for the state it builds up to its late level by about 2,048 tokens. So the lowest total damage comes from making every cut as late as the cap allows (a standard exchange argument). "Which" enters only through how much r_u per freed byte varies, and once slow heads are kept that variation is small (rank correlation .97 to .99 between prices).
- **B. Burst.** A lot of 64 cuts at one token puts in correlated error at once, and the model's own next words amplify it. This predicts the lost lines sit just after each lot token. A predicts the loss grows with the time since the lot.
- **C. Slack.** Unused memory before the cap is the same as A in aggregate, so I merge it into A.

**3. What follows, and the one test**

If A holds, the search is "cut only when the next token does not fit." That is Downshift's trigger (2612.18060, KV only) and PM-KVQ's "once the memory budget is fully utilized." Adding the state to it is the obvious step. The score only needs decay awareness, which GGA already publishes. Pricing the state's build-up curve with each head's real age already returned only 0.2 to 1.2 %.

So: **no method of our own follows inside the user's limits on content.**
- M = 1.9 lines (the frozen bar).
- U = nothing lowered minus the method: +1.0 on Qwen and +0.7 on Falcon (facts table, rows "nothing lowered against the method"). Both points are under M. The upper ends are 2.3 and 1.9, so Qwen is formally "not resolved," but L ≤ 0.
- Nothing lowered is not a strict ceiling for every schedule. Reach and timing moved answers by 4 to 7 points elsewhere.

**The one test (files only, 0 GPU-h).** Use step 399's saved counter texts (r5175: Oa, On, Od, 100 texts) and the cut logs.
- For each text, compute ΔH(t), the extra unit-tokens On has at low width compared with Oa, from the logged cut tokens.
- Regress On's per-line deficit against Oa on ΔH at each line's position.
- Separately, take the share of the deficit that falls within 256 tokens after each lot token. The 256 comes from the state build-up rate on file (.36 at 256 tokens); KV is flat.
- **Kills A:** the ΔH slope interval includes 0, **or** that 256-token window holds at least twice its share of the post-lot lines' deficit.
- **If A holds:** the method claim is the on-demand rule, told as extending Downshift to the state. Then run owed 93 (the plain published arm with the same trigger). It should tie X, and a tie ends contribution 1's search for a new score in this setting.
- **If B holds:** the open question becomes how far apart forced cuts must be spaced. A spacing rule could be ours, but it must be derived from how fast the burst error decays, not set by hand.

**4. Not now, and earlier decisions that lost their reason**

- Not now: any new price form, exchange-rate test, agreement or closeness score, or Falcon order run. U is under M for all of them.
- Owed items whose reason is gone: 105 (step 436 is dead); 25, 35, 44, 58 and 97 (room is measured).
- Owed 104 (Ot − Og) is predicted null by A. It is cheap, but it comes after this test, not before.
- Owed 49 (PM-KVQ's integer program) must come before any baseline table is told, but not before this test.
- Wrong: decisions 44 to 46 started steps 434, 436 and 437 to look for new score causes while the facts already showed X within about 1 line of nothing lowered on content. Room should have been read first. The question's premise that "which hardly counts" is also wrong as stated: it counts coarsely, and that part is already published.

**5. What was asked in particular, and prior work**

- Nearest published work:
  - PM-KVQ's Table 4 shows the shrink schedule alone moves AIME24 from 12.08 to 38.33. It has no theory of why.
  - Downshift lowers KV on demand but never prices the state.
  - ARKV works on tokens, which is out of scope.
  - A web search found no paper that compares on-demand lowering with scheduled lowering under the same conditions.
- Our own possible addition is the exposure account with its measured constants, as analysis. It is not a method.
- Strongest evidence against my view:
  - On Falcon, our KV price beats PM-KVQ's order by +1.2 [0.4, 1.9], so the choice of unit does register there.
  - The Qwen upper end of 2.3 is above M.
- Question for the user: if the test confirms exposure, do you accept "no score or state code beats the published on-demand rule on content in this setting" as contribution 1's finding, so that the work moves to contribution 3?

Sources: [PM-KVQ](https://arxiv.org/pdf/2505.18610), [ARKV](https://arxiv.org/html/2603.08727v1), [PM-KVQ (ICLR 2026)](https://iclr.cc/virtual/2026/poster/10009118), [2506.08018](https://arxiv.org/pdf/2506.08018v3), [2603.27469](https://arxiv.org/html/2603.27469v1)

Requirements:
- 2027-01-02 15:57 "관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임": met by the exposure hypothesis, its rival, the test that kills it, and prior work checked.
- 2027-01-02 15:40 "근본적인 원인이나 해결책을 찾는 방향이 아니잖아": met; no new room or variant runs, only a test of the cause.
- 2027-01-02 02:10 "성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지": met; no widening proposed, and U is computed inside the setting.
- 2026-12-28 06:13 "어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점": met by showing the criterion (when to cut) and that its on-demand form is already published.
- 2026-12-26 20:31 "단순히 받아들이는게 아니라 … 우리의 기여점을 확실하게": met; Downshift and PM-KVQ are named as the base, and the absence of a method of our own is said plainly.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 … 분배랑은 상관 없고": met; endings are left out and only content effects are used.
- 2026-12-18 20:5x "정답률 자체를 쓰면 벤치마크에 너무 종속적": met; the test uses cut logs and line positions, with no accuracy inside any score.
