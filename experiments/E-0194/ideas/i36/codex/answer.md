## What we can claim now

**Lower precision only when memory is needed. Allow both memories to shrink, but the need to shrink state depends on the workload.** We have evidence for this scheduling principle across two hybrid architectures. We have yet to establish that our joint score makes better decisions than a simpler schedule.

At half the original memory budget, Qwen’s joint schedule beats the best tested fixed state with the same on-demand KV allocator by 10.0 percentage points [5.2, 14.8] across 4K and 8K. Nearly every finished answer is correct. This establishes a practical completion benefit, leaving better reasoning unproved.

On counters, fixed state at 5 bits on Qwen and 4 bits on Falcon comes within 0.14 and 0.06 points respectively. Neither interval establishes equivalence. Delaying identical KV cuts earns 2.68 points on Qwen and 4.30 on Falcon. That is the strongest replicated finding about content.

Three results outside the latest summary matter.

- Step 396 withdrew the claimed advantage over plain KV layer order on fresh samples.
- Step 398c found our state score **worse** than GGA by 0.92 points on Falcon despite better fixed-text KL.
- Step 399d found that coding every ninth write improved Qwen counters but cost 7.25 points at 8K/.50, mainly through later endings.

There is no demonstrated universal improvement in either scoring or state coding yet.

## What remains unexplained

I favour **the ability to surrender state bytes late** as the main explanation of the Qwen advantage. A fixed high width sacrifices reachable tokens. A fixed low width exposes the recurrence to low precision early. Falling widths can avoid both costs.

Reach alone already failed its forecast in five of eight cells. The competing explanation is that the precise interleaving matters because some state cuts are cheaper than the second KV cut. Step 161 supports that on fixed text in 84% of relevant exchanges. Step 389 gives weaker support on generated answers. I predict that exhausting KV first will recover most of the joint advantage.

Falcon has a separate problem. Step 345 retained 99.4% of the KL loss with exact waiting writes. Step 360 removed 97.5% of excess KL by randomizing error signs. Repeated directional matrix rounding is the leading explanation there. Step 403 is already testing whether that translates into correct lines.

## One test first — does the joint price earn its place?

Proceed with the decision recorded at 14:08. Run **L8 and L5 against Og**, Qwen3.5-4B W4, .50, using step 401’s 4K and 8K items, 200 per length, two matched seeds. Reuse matched Og outputs.

- **Og** uses the existing joint queue.
- **L8** starts at state 8 and KV 4. Whenever the next allocation exceeds the cap, exhaust eligible KV cuts in `mk391c.py`’s `OWN` order before allowing any state cut. Then lower state in `mk386.py`’s GGA queue order until it fits.
- **L5** follows L8 after installing `wid214.json`’s `G79g5` at the first 128-token boundary after the prompt at or above 256. Skip state transitions already passed by each head.

Keep every-write nearest coding, exact prompt, windows, sampling and packed byte accounting identical. Verify equal final reach per item, identical tokens before divergence, and measured peak including temporary storage. Record first divergence, state widths, KV widths, completion and correctness by task and among pairs that both finish.

**M = 3 accuracy points**, step 401’s decision threshold. **U is unknown** against these controls. The old +1.0 and the unlowered model are neither bounds nor matched comparisons. Before generation, replay the schedules and bound each empirical gain by `100 × Og-correct draws exposed to a different action before ending / all draws`. Skip a contrast below 3. Otherwise this is the smallest direct test.

Pool lengths equally, bootstrap paired items with seeds together, use 97.5% intervals for two comparisons.

- Beat both by at least 3 with lower bounds above zero → retain joint pricing and test transfer on independent long outputs.
- Either upper bound below 3 → retire the claim that joint pricing is needed here. Keep the simpler competitive schedule. L8 versus L5 distinguishes early state protection from late release.
- Otherwise add one independent paired sample, then park unresolved.

## What waits

Step 400’s treatment of unlowered precision as a universal ceiling was wrong. Precision changes generation itself. Defer new scores, forgetting, and extra rounding designs. Owed 2 precedes equal-peak claims, 82 precedes attributing Qwen’s gain to matrix rounding, and 25 precedes closing head-level search. Owed 35’s waiting-write branch has lost its reason. Step 403 covers 84.

[Downshift](https://arxiv.org/abs/2612.18060) already reclaims KV under pressure. [Shin](https://arxiv.org/abs/2611.38968) studies joint precision without this online competition. [GGA+PW](https://arxiv.org/abs/2610.39931) and [PM-KVQ](https://arxiv.org/abs/2505.18610) supply the strongest directly relevant combined comparator. Its adapted rows are present, with no feasible Qwen .50 integer solution. Complete owed 43, 49, 52 and 85 before claiming faithful published comparisons. Downshift’s full serving system changes the codec and workload, so it cannot isolate the present question.

May KV start above 4 bits while memory is free, given Falcon’s measured 2.00-point recovery with exact KV?

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Both memories can shrink under one fixed cap.
- 2026-12-27 — “KV 먼저, state는 마지막 가 발표된 연구도 아니면 꼭 이겨야 할 대상인가? 우리의 할당 방법이 그렇게 나오면 그렇게 가면 되는거 아닌가” — State last is an acceptable solution and a diagnostic control.
- 2026-12-27 — “4에서 하면 되지 않나? 애초에 우리 kv 탐색공간은 2 3 4 이지 않나” — Retain KV 4/3/2 pending permission.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — Accuracy judges the frozen schedules only.
- 2026-12-29 — “망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨” — Require broader evidence before adopting forgetting.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Keep the simpler schedule if it performs sufficiently well.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — All allocation decisions remain head-level.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Separate scheduling, scoring and state-code claims.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Distinguish replicated timing gains from architecture-specific findings.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Neither proposed control fixes KV allocation.