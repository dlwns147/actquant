## 1. What the user wants

Find a better way to decide **which KV and recurrent-state heads should lose precision as generation consumes a fixed memory budget**, and a better way to store the changing state. Both should work across hybrid architectures. A better benchmark table, a faster implementation or matching W4 accuracy with fewer bytes would be useful, but would leave the research question unanswered.

Keep memory private to each request, use head-level decisions, and judge actual long generation. Forgetting is acceptable if its benefit generalizes and its costs are measured.

## 2. What the evidence establishes

| Approach | What was tested and what remains open |
|---|---|
| Static allocation and [progressive KV](https://arxiv.org/abs/2505.18610) | Qwen3.5-4B W4, 4K–16K, .50/.60, MATH, ZebraLogic and KOR logic. The joint queue beats PM-KVQ with mean-five-bit state by 7.4 points at .50 and 2.9 at .60, the latter uncertain. Of the 7.4, 5.7 comes from longer reach. The asymmetric joint baseline collapsed without its expensive feedback buffer. These are ports. Strict measured-peak parity remains unfinished (367–414). |
| Gradient, propagated-error, divergence and learned scores | Earlier JSD rankings reversed accuracy. Whole-plan prediction failed to improve real 4K/8K queues (294–301). The new state price wins fixed-text KL and loses or ties generated answers (383–389, 398). KV ranking beats random by 3.81 points but remains unresolved against measured sensitivity, +2.31 [−0.4,5.0]. Three falling schedules averaged 60.7/60.5/60.8 (406). |
| State representation and rounding | Write correction rescued an earlier static failure (E-0192). Removing correction, dither and read-shaped rounding together changed current answers by 0.44 [−2.31,3.12]. Buffered [PACE](https://arxiv.org/abs/2610.29545)-style rounding cuts fixed-text error substantially, yet loses 7.25 points at 8K .50. Joint buffer/width search gained 4.0 [−1.5,9.5] over releasing buffers last at 4K only (318). Residual redistribution, scale refitting and grid retention were tested primarily on eight 7,500-token traces with exact KV (410–418). |
| Other hybrids | Nemotron demonstrated queue fidelity on supplied texts. Falcon-H1R-7B gained 4.64 points over its strongest PM-KVQ counter arm, but its 109-puzzle head-price test permits gains up to six points. Neither establishes general long-answer superiority. |

**Several supposed ceilings are invalid.** Removing all cuts permits +1.75 points at .60 on two tasks and +3.67 inside the .50 deadline (407), but a different compression policy can outperform uncompressed storage. The same objection applies to counter tests 399–400. The two-schedule chooser still permits 6.5/3.8 points at 4K/8K (415). Fixed-text tests place no nontrivial bound on answer gains. Even the 384-token extension in 318 can rescue only unfinished requests, at most 42 points there, and actually rescued 15/400.

## 3. The problem worth solving

**Does the best state-writing rule change when memory pressure begins?** The current score values fidelity throughout generation. Yet fewer roundings improve counter completion while delaying reasoning answers, with differences already visible before the first cut (399d). Early rounding might change the reasoning trajectory, while late rounding destroys information needed to finish. The rival explanation is that frequent rounding simply shortens reasoning throughout, with no useful change of regime.

## 4. One deciding observation

Cross the writing rule before and after the first state-width reduction. Run all four combinations of rounding every write and every ninth write, preserving eight PW slots, identical nearest quantization, GGA head widths, KV queue, exact prefill and identical byte limits. At transition materialize pending updates once in every arm, then restart the buffer. Verify duplicate branches reproduce identical tokens.

Start with Qwen .50, 4K/8K, 200 fresh items per length plus 208 KOR items, two coupled draws, and 100 counter texts. Fork each early trajectory at the transition. Count pre-transition completions unchanged. Record graded answers, completion time, memory stops, shared-line correctness and actual peak including scratch. Repeat the winning contrast on Falcon and at .60 before claiming generality.

**M = three accuracy points**, with no demonstrated loss exceeding 1.9 counter points. **U is unknown.** First compute the paired oracle union of the four outcomes against the better constant rule, using simultaneous item-bootstrap intervals. This bounds every chooser restricted to those four realized trajectories, including interactions. Stop that family if its upper bound is below three. Pursue switching if a crossover beats both constants by three with lower bounds above zero and the early/late interaction excludes zero. Otherwise allow one stronger test, then park it.

Budget 4,864 reasoning generations plus 400 counter generations before prefix reuse. At 100 slots and 6.3 steps/s, 8K per reasoning generation alone costs roughly 18 GPU-hours at full occupancy.

## 5. Alongside it

Prepare packed transition kernels, verify peak parity and reproduce the published controls. Defer untested [compensator tokens](https://arxiv.org/abs/2609.38166), low-rank bypass and adaptive rank until their storage is charged against the demonstrated reach advantage. Shared pools and token eviction remain deferred by instruction.

Requirements:

- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Keep packed storage and measure workspace and throughput.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Test actual progressive allocation under fixed memory.
- 2026-12-27 — “레이어 헤드 단위도 아직 우리만의 방법이 없는데 왜 토큰단위까지 고려하는거임 그건 다음 단계야” — Retain head-level decisions.
- 2026-12-28 — “아 그래 비율로 해라 어떻게 할지는 논의하고” — Preserve the existing ratio budgets.
- 2026-12-28 — “PW는 모든 state quant 에 넣는게 아니냐고” — Preserve PW in every arm.
- 2026-12-28 — “아니 나중에 확장할 일이지 지금할일이아닌데” — Defer sharing memory across requests.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Require transfer and measure content losses.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require a useful improvement against simple controls.
- 2026-12-30 — “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼” — Include whole-plan prediction evidence and test achievable selection gains first.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Investigate the allocation decision and storage method together.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture confirmation.
- 2026-12-31 — “지금 실험에 병목이 있나? 커널 패킹 최적화 작업도 계속 병행해 여기에 빠지진 말고” — Keep engine work alongside the research.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Do not rerun the withdrawn baseline.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Use .50 and .60 and test the score’s missing decision.
- 2027-01-01 — “W4만 적용하고 상태와 KV는 원본 그대로 둔 기준 행을 수학·퍼즐에서 재도 될까요?  <- 왜 믈어보는 거지? 그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Include KOR logic and retain W4 as a reference.
- 2027-01-01 — “W4만 적용한 모델과 정답률이 같은 가장 작은 메모리 <- 뭔소리지? 이게 의미가 있나? 우리 기여 관련해서 근본적인 원인과 해결책에 대한 진행이나 프로세스는 어케 됬는데” — Prioritize a causal intervention with explicit rejection criteria.