## The problem to solve now

**Find out why preserving the recurrent state more accurately can make the model answer fewer questions correctly.** This is the strongest opening for both requested contributions. It challenges the objective used to search for allocations and the principle used to design state quantizers.

Keep W4 fixed, the existing widths, the 50% memory cap and natural generation. Continue the joint allocation work.

## What the evidence establishes

- **Dynamic allocation works.** Step 420, Qwen3.5-4B, MATH, ZebraLogic and KOR logic, 4K–16K, equal measured peak, gives 54.8% against 49.3% for [PM-KVQ](https://arxiv.org/abs/2505.18610) with five-bit GGA+PW state, a gain of 5.53 points [2.52, 8.62]. Much comes from finishing more answers. This establishes the combined method on one model.
- **The search contribution remains unsettled.** Delaying individual KV cuts helped counters by 2.68 points. Ranking KV heads beat permutation by 3.81 points, but fresh draws against ordinary layer order gave only 1.25 [−1.4, 3.9]. A simple five-bit state drop followed by KV cuts beat the joint queue at 4K and lost at 8K. Gradient prices, finite exchanges, horizon corrections and joint replay have largely been judged on distribution error. Step 161's 73% exchange accuracy on 32 texts establishes neither answer quality nor the benefit of modeling the horizon.
- **State accuracy reverses twice.** GGA's head order incurred 1.70 times the distribution error on eight long texts yet won 3.75 answer points across 8K–16K. Coding once every nine writes reduced error to about 40% of every-write coding yet lost 7.25 points at 8K. Step 423 reproduced both wrong rankings even on each plan's own generations. The combined rounding improvements gained 0.44 [−2.31, 3.12] across four cells.
- **Other architectures matter.** Falcon's eight-text replay strongly favors stochastic rounding, while Qwen and low-bit Nemotron often favor nearest. Falcon's dynamic counter gain from stochastic rounding was 1.98 [−0.10, 4.12]. Its 109-puzzle head-order pilot permits gains up to six points. Neither establishes general benchmark performance.

No-cut and W4 references cannot bound a better allocation. Step 422 permits a 4.72-point W4 advantage at .50. Step 415's estimated perfect choice between two schedules permits 6.5/3.8 points at 4K/8K. Neither closes search. Eight-text codec trials, two-text error decompositions and fixed-text sharing simulations provide no useful answer-gain ceiling.

## Cause and rival

Repeated rounding changes what survives across writes. That can change how long the model keeps reasoning after it has enough information. Earlier forced-answer experiments recovered 59 of 62 rescued answers immediately. But the single head responsible for 52% of the forced closing signal gained only 0.5 points in free completion. [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) establishes stalled updates in BF16. Its selective stochastic remedy failed Qwen's low-bit replay in step 394.

The rival is that early rounding changes the reasoning trajectory irreversibly, with little effect attributable to later low-bit writes. Step 419's apparent late deficit inherits both histories.

## One deciding observation

Run a **randomized crossover at the first state-width reduction**, after joint review.

Use step 420's Qwen .50 packed tables, prompts, sampler and peak limits. Cross GGA versus the project's state-head ordering at identical width counts and KV cuts with four matrix-coding schedules. Code every write or every ninth write independently before and after the cut. Use step 399d's nearest codec and eight-entry FP8 queue. At transition, fold outstanding writes once identically across branches, check unchanged-schedule parity, charge all storage and reject peak overruns.

Start with 200 fresh 8K items per task, two coupled draws, eight arms. Fork each identical prefix at the cut. Retain early finishes in the denominator. Record natural correctness, completion, correct answers among paired finishes, and immediate forced-answer correctness on a separate diagnostic branch. Bootstrap by item, equal task weights, simultaneous 95% intervals.

- Late coding explains the reversal if switching only after the cut loses at least three correct points with an interval below zero, mainly through completion. An upper bound below three on that loss retires this account at that scale.
- Apply the same test to early coding and the head-order interaction. If only early coding matters, search over accumulated history. If order changes the preferred coding rule, jointly price head and coding decisions.
- Require **M = three answer points** over the strongest unchanged schedule and order. **U is unknown** before intervention. For late-only changes its strict sample ceiling is the fraction still open at the cut and ultimately wrong under the baseline. Count it first. Repeat once if unresolved.

At 9,600 generations and 8,192 tokens each, budget roughly 22 GPU-hours at 1,000 tokens/s before prefix savings and diagnostics. Time a pilot and stay below 64 GPU-hours.

## Parallel work

Prepare 4K/16K replication, Falcon transfer, counter diagnostics, and packed-kernel parity and throughput checks. Defer untested termination-aware online selection until the crossover establishes its signal. Defer eviction, rank changes, shared budgets and full feedback buffers because they change coverage, resources or the permitted setting.

Requirements:
- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Keep packed storage and measure throughput.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed peak and dynamic joint cuts.
- 2026-12-24 — “https://arxiv.org/pdf/2505.18610 <- 이거 baseline 에 일단 기록해놔봐” — Retain PM-KVQ as the published comparator.
- 2026-12-29 — “GGAPW 4/6 + PMKVQ랑도 재고있지?” — Keep the existing four-, five- and six-bit comparisons.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test both head selection and dynamic state coding against answer quality.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prepare independent hybrid replication.
- 2026-12-31 — “지금 실험에 병목이 있나? 커널 패킹 최적화 작업도 계속 병행해 여기에 빠지진 말고” — Keep optimization parallel.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-allocation comparison.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Investigate the score reversal at .50.
- 2027-01-01 — “W4만 적용하고 상태와 KV는 원본 그대로 둔 기준 행을 수학·퍼즐에서 재도 될까요?  <- 왜 믈어보는 거지? 그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Include KOR logic in the deciding comparison.
- 2027-01-02 — “왜 내가 설정한 기여에 대해 회피하는 거지? 안되는 근본적인 원인이 뭔데?” — Separate early trajectory effects from later rounding effects experimentally.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Keep V at two bits or above and retain the existing search space.
- 2027-01-02 — “내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임” — Credit only demonstrated improvements to search or quantization.
- 2027-01-02 — “너혼자 하니까 계속 이상한데 빠지는 거잖아” — Require joint assessment of the proposed experiment before implementation.