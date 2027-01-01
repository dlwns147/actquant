**Run a corrected step 399 on Qwen3.5-4B first.** Establish where the missing lines go before designing another score or state quantizer. Keep Falcon-H1R-7B as the second architecture.

### What the results establish

The goal is better long-generation accuracy at equal measured peak memory through dynamic joint allocation, with an effective score and a hardware-friendly state code. Simply using spare memory better than published implementations is insufficient.

At .50, Og beats all four progressive KV rivals on the main tasks at every length. At .60 it cannot establish a lead over the five-bit rival. Its KV order earns 3.50 [0.7, 6.4] points pooled at 8K and 16K, almost entirely through finishing puzzles. On counters, changing that order earns −0.28 [−1.64, 1.13]. Keep the published state-head order.

The counter deficit is 53.9 − 45.6 = **8.3 lines per hundred at .50**, and 6.9 at .60. Its attribution remains unknown.

Two observations omitted from the latest summary matter.

- `results.jsonl`, r3926, found 77 versus eight format failures out of 100 under frequent versus infrequent state rounding. The 3.8-point advantage shrank to 1.3 [−0.3, 2.9] on common lines. Frequent rounding can destroy output structure.
- `read393_50.txt` shows Oa and Od wrote virtually identical fractions, 75.7% and 75.8%. Third-quarter accuracy was 31.8% versus 24.7%. Here the gain genuinely concerns content.

My leading explanation is that repeated state rounding contributes to format failure, while premature KV reduction costs recall. The competing explanation is that concentrating deep KV cuts on insensitive units protects recall even at identical deadlines. The older once-in-nine results cannot establish either mechanism under today's write rule.

### First experiment

Use step 399's 100 counter prompts, existing seeds, W4 weights, exact prefill, nearest rounding with PW, 720 requested lines and Og's token limit per prompt. Preserve the original schedules without reallocating freed bytes.

| Arm | State | KV |
|---|---|---|
| Og | Scheduled | Scheduled |
| Ok | 8 bits | Scheduled |
| Ot | Scheduled | 4 bits |
| Oz | 8 bits | 4 bits |
| E | Exact FP32 | Exact BF16 |
| Z9 | 8 bits, once in nine | 4 bits |
| G9 | Og widths, once in nine | Scheduled |

Run at .50 first. Reuse uncut trajectories truncated separately at each cap. These are deliberately over-budget diagnostic controls. Remove `mk399.py`'s forced two-bit head in Ok and Oz by allowing an empty lowering schedule. Use step 339's exact paths with step 355's prefill.

Report E−Oz for starting-code loss, Z9−Oz for write frequency at starting widths, G9−Og for frequency under cuts, Ok−Og and Ot−Og for individual rescues. Report Oz−Ok−Ot+Og for interaction. Separate the original reference's loss from truncation and engine differences by grading it at Og's deadline alongside E.

Include On from step 399 at .50. Replay Oa's ordered 128 single-width reductions in two groups of 64 at Od's deadlines. `joint164.py` expands double reductions sequentially. Oa−On measures delay, On−Od measures unit choice and depth.

Use `read388.py`'s 20,000 paired text bootstrap draws, seed zero, 95% intervals. Report all lines, common lines, first format failure and recall slips. Retain the frozen **M = 1.9** points and require a positive lower endpoint. A content claim also needs a positive common-line lower endpoint.

- Delay alone passes → retain gradual reduction and compare against the simplest gradual sensitivity order.
- Choice alone passes → withdraw the timing explanation and investigate depth allocation.
- Both pass → retain both. Neither passes → repeat once on fresh paired texts if unresolved, then park.
- State rescue passes → pursue a same-byte state repair, checking G9's finishing penalty. KV rescue passes → investigate repeated 4→3→2 coding loss. Only joint rescue passes → investigate interaction. Starting codes dominate → split them using step 339's two remaining exact controls.

**U is unknown.** Neither an uncompressed reference nor an ideal replacement mathematically bounds improvements from changed trajectories. Measure the affected incorrect-line fraction from paired outputs before building a repair. An upper endpoint below M retires that particular rescue contrast. Step 399's proposed conclusion closing every state-code improvement would be unjustified.

### What waits

Complete owed 74. On H1R retain step 398's three-point screening rule and F5/K5/P5 decomposition with 176 reductions per batch. The corrected 44% reference warrants reconsideration. Defer owed 75, new head scores, Nemotron counters and additional rounding variants. Owed 43/49/52 and measured peak remain necessary before publication claims. Owed 34 precedes any shared-cause claim. Owed 76 need not block this diagnostic.

[PM-KVQ](https://arxiv.org/pdf/2505.18610) already progressively reduces precision. [Downshift](https://arxiv.org/abs/2612.18060) dynamically reclaims KV memory. [Joint hybrid quantization](https://arxiv.org/abs/2611.38968) studies both memories. None establishes this matched timing-versus-depth contrast. The strongest practical comparison remains progressive KV with optimized fixed state, already included, plus its gradual sensitivity-order improvement running in step 396. At .50 the integer program is infeasible. Do not claim fully reproduced published allocation yet.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve dynamic joint allocation under a fixed deployment budget.
- 2026-12-27 — “레이어 헤드 단위도 아직 우리만의 방법이 없는데 왜 토큰단위까지 고려하는거임 그건 다음 단계야” — Keep head-level decisions.
- 2026-12-28 — “우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임” — Separate timing from allocation choice.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require measurable improvement over a strong practical alternative.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test score and codec mechanisms separately.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Replicate on Falcon-H1R.
- 2026-12-31 — “왜 계속 원본이랑 다르게 구현된게 많지? 그냥 처음부터 다시 확인해봐 다른것도 뭐가 있는지” — Require original-code checks before published-method claims.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No further fixed-split baseline runs.