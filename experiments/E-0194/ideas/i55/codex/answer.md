## The problem to work on now

**Can we predict which precision cuts prevent a model from finishing a correct answer within its memory budget?** Keep the existing widths, head-level decisions and fixed W4 weights. Investigate the score first, with state quantization as an independent test of the same explanation.

The strongest result so far is real. At equal measured peak memory, the joint schedule scored 54.8% against 49.3% for PM-KVQ with five-bit GGA+PW state across MATH, ZebraLogic and KOR-Bench logic, at the 50% cap and 4K–16K lengths (step 420). Most of that gain came from fitting longer generations. The particular score deserves considerably less credit.

## What has actually been tested

| Approach | Evidence and limit |
|---|---|
| Static allocation and progressive KV | [HybridQuant](https://arxiv.org/abs/2611.38968), using its asymmetric codec with PW but without feedback, collapsed at 4K–8K. [PM-KVQ](https://arxiv.org/abs/2505.18610), including layer sensitivity and integer allocation, remained competitive at 60%. Delaying individual KV cuts earned 2.68 points on 100 counter programs. Three substantially different joint schedules averaged 60.5–60.8% at 4K–8K (406). |
| Gradients, JSD, finite errors and interactions | Earlier single-head JSD, long traces, signed errors and covariance did not establish a transferable winner. A static score won 8.2 points at 7 MB and lost 6.6 at 6 MB (99–100). Reinforcement changed only 2.2% of freed state bytes (176). Whole-plan predictor search failed to improve KL by 3% on 16 independent 4K texts (294). Neither result bounds accuracy. |
| State storage | Dither, read-shaped rounding and write correction together earned 0.44 points [−2.31, 3.12] across four cells (376). On 24 fixed-width, 6,144-token replays, low precision suppressed updates substantially, but most slow heads remained eight-bit until late in actual generation (431). Removing state cuts returned at most 0.50 points on 8K maths/puzzles and 2.16 on KOR by the reported intervals (432). This tests one replacement. |
| Scores outside distribution matching | Added forgetting gained 32 points on 8K reasoning but lost 21.2 on counters (185, 268). Natural answer agreement improved 7.1 points, largely through finishing (425). Forced agreement remained uncertain [−1.7, 9.3], with 54% of 16K answers exceeding its 1,024-token allowance (426). |
| Transfer | Falcon-H1R's improved replay KL accompanied 0.92 fewer correct counter lines per hundred (398). Its equal-byte stochastic head comparison allowed −5 to +6 accuracy points on 109 puzzles (375). Nemotron's uncompressed puzzle accuracy was only 3.9%. Neither establishes generality. |

The four-order oracle recovered at most 0.75 points on jointly finished 8K–16K answers, but 10.62 on natural answers, falling to −0.50 out of sample (427). Two-schedule chooser ceilings were 6.5/3.8 points at 4K/8K (415). KOR's upper limits were 4.8–6.7 (428). These bounds leave other schedules open. Corrected step 433 still allows 4.88/5.29 points from KV alone.

## Why the score fails

The project repeatedly optimized prediction of numerical damage before establishing which damage changes answers. Even measuring divergence on each plan's own generated text failed (423). Coding once every nine writes reduced divergence yet lost seven accuracy points and eight completion points at 8K (429).

My hypothesis is that compression changes the probability of leaving reasoning at a useful moment. The rival is that it changes the reasoning trajectory itself. [Quantized reasoning research](https://arxiv.org/abs/2606.00206) supports investigating this distinction. [Answer convergence](https://arxiv.org/abs/2506.02536) offers a label-free signal, although [independent experiments](https://arxiv.org/abs/2609.09989) show that stable answers can still be wrong.

## One deciding experiment

Use Qwen3.5-4B, 50%, 8K, 200 existing maths/puzzle items and 208 KOR items, two paired draws. Compare GGA head order against the project's order, then every-write against ninth-write coding. Hold KV, cuts, slots, prompts and sampling fixed within each pair.

Run both plans on each generated prefix. Cross the source of the sampled `</think>` probability with the source of all other tokens, renormalizing the latter conditional on continuing. After closing, use the trajectory owner's decoder. Keep natural deadlines. Verify unchanged diagonal arms reproduce native decoding. Shadow memory is diagnostic only.

Measure the paired accuracy recovered by exchanging closing probabilities in both directions. Score candidate schedules on independent unlabeled calibration prompts by probability of a naturally completed, parseable answer before memory exhaustion. Compare its ordering with KL and simple completion frequency on held-out plans.

**M = 3 accuracy points. U is unknown.** First bound direct rescue by the fraction of originally wrong trajectories whose closing decision changes under coupled sampling. If its upper 95% bound is below three, retire direct closing control. If the lower bound on recovered accuracy reaches three, pursue the score. Otherwise test once more, then park. Persistent losses under exchanged closing probabilities favor trajectory damage.

Budget approximately 12–24 GPU-hours, subject to a timed smoke test. Prepare Falcon replication and packed-kernel profiling alongside it. Defer eviction, shared pools and rank reduction because they change the permitted decision space. Defer full residual feedback because its storage is unpriced here.

Requirements:
- 2026-12-24 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed-memory dynamic allocation objective.
- 2026-12-26 “기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임” — Judge natural generations without imposing an arbitrary closing deadline.
- 2026-12-28 “끝나는 거만 기준으로 하는 거면 휴리스틱하지 않나?” — Require predictive accuracy beyond completion frequency.
- 2026-12-29 “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep allocation decisions at head level.
- 2026-12-30 “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test both allocation scoring and state coding.
- 2026-12-31 “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prepare independent hybrid replication.
- 2027-01-01 “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-split baseline.
- 2027-01-01 “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Start at 50%.
- 2027-01-01 “그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Include KOR logic.
- 2027-01-02 “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Preserve the precision menu.
- 2027-01-02 “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Propose a non-KL score and a causal test for joint review before implementation.
- 2027-01-02 “근본적인 원인이나 해결책을 찾는 방향이 아니잖아” — Intervene directly on the suspected cause and specify what would refute it.