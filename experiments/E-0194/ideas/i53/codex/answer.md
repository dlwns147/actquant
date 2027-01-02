## The problem to work on now

**Can we predict whether a joint allocation preserves the ability to complete a correct reasoning process, without measuring similarity to the original model?** Test this together with whether the state should be rounded differently before and after its precision falls.

The user wants an efficient score and search, and a state quantizer designed for changing precision. Both must work within the existing memory limits and across hybrid architectures. Improving termination alone, expanding the available widths, and reporting memory savings are insufficient.

## What the evidence establishes

- **Progressive allocation works.** On Qwen3.5-4B at .50, step 420 beats [PM-KVQ](https://arxiv.org/abs/2505.18610) with five-bit GGA+PW state by 5.53 points [1.72, 9.52] at matched measured peak across MATH, ZebraLogic and KOR logic, 4–16K. Most gains come from reaching an answer. Delaying KV cuts also gains 2.68 and 4.30 points on Qwen and Falcon counters respectively. The score’s separate contribution remains uncertain.
- **Better error prediction can select worse plans.** Steps 333–387 measure individual perturbations, gradients, accumulated state error and whole schedules. On Falcon, individual head rankings reach .996 correlation with measured KL, yet the proposed order loses 0.92 counter points. On Qwen, GGA’s order produces 1.70 times the KL but wins 3.75 answer points. Measuring divergence on generated text also reverses the write-rule comparison (423). Nemotron’s short replay studies establish no answer advantage.
- **Search has been too narrowly tested to declare it exhausted.** Forty-two schedules on sixteen calibration texts tested divergence (294). Four saved orders offer at most 1.50 points at the reported upper confidence limit among jointly finished 8–16K answers (427). Natural completion allows 10.6 points retrospectively, disappearing on independent draws. Two schedules’ estimated perfect item-selection limits remain 6.5/3.8 points at 4K/8K (415). KOR upper limits reach 6.7 (428). None bounds a new schedule or codec.
- **State rounding changes behavior.** At 8K .50, rounding every ninth write loses seven answer points and eight completion points across 800 draws, despite better KL. It preserves counter sequences longer. Rolling updates lose sixteen points against every-write rounding even without cuts (429). [Published stochastic rounding](https://arxiv.org/abs/2612.29580) addresses stalled bf16 updates. Here it increases stored-state read error 1.7–2.9 times in fixed-width replay (431). Feedback, scale refitting and waiting-vector repairs mostly received eight-text replay tests, which cannot bound answer gains.
- **The latest negative result matters.** Keeping state at eight bits throughout gains at most 0.50 points on 8K maths/puzzles and 2.16 on KOR by the reported upper limits (432). This weakens the case for repairing narrowing alone. It leaves the initial representation and its accumulated history open. Even uncompressed W4 inside the same deadline has an upper advantage of 4.72 points (422). These comparisons are not mathematical ceilings on alternative methods.

## The deciding observation

My hypothesis is that early rounding changes the reasoning trajectory, making later accurate storage insufficient. The rival is that the current write rule during low-precision decoding determines completion. Step 419 compares survivors with different histories and cannot separate them.

Run **one crossed intervention** on Qwen3.5-4B W4, .50, 8K, using the existing joint queue and the alternative that drops state to five bits when memory fills, then lowers KV. For each schedule run all four combinations of every-write and every-ninth-write rounding before and after its first state reduction. At that boundary preserve the decoded matrix and pending writes, change only future updates, and verify identical prefixes within each fork. Hold slots, draws, widths, memory deadline and packed peak fixed.

On 60 fresh calibration problems per task, generate two independent solutions per arm. Score each arm by the fraction yielding the same valid final answer under a meaning-preserving transformation of the problem, reversing the transformation before comparison. Use variable renaming for maths, entity permutation for puzzles and logic. This tests solution stability without reference logits or gold labels. Compare against ordinary repeat agreement, completion alone and the existing queue. Freeze the winner before fresh grading on 100 items per task, two draws each. Report taskwise accuracy, completion, agreement, peak and throughput.

**M = three accuracy points. U is unknown.** First compute the paired oracle gain from these eight arms on calibration, including unfinished answers. Its exact sample ceiling is the fraction the incumbent misses and any arm solves. Stop this menu if its simultaneous upper bound falls below three. Reject either timing explanation if its corresponding crossed effect excludes three points in the predicted direction. Advance the score only if its locked choice gains at least three points with a positive simultaneous lower bound over both incumbent and simple selection. Otherwise allow one stronger test, then park uncertainty.

Budget approximately 61 million maximum generated tokens, 34 GPU-hours at 500 tokens/s, excluding overhead. Smoke-test and enforce the 64-hour ceiling.

Alongside, prepare Falcon replication and packed transition checks. Defer [BreadthKV](https://arxiv.org/abs/2610.05685), [ThinKV](https://arxiv.org/abs/2510.01290) and learned token eviction until token-level allocation is reopened. Shared pools change the constraint. Low-rank state replacement remains untested here and lacks matched dynamic accuracy evidence.

Requirements:

2026-12-18 — "그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아" — Selection uses unlabeled solution stability.

2026-12-19 — "같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨" — Preserve packed storage and measure throughput.

2026-12-24 — "정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥" — Compare falling joint schedules under fixed memory.

2026-12-27 — "breath kv 는 지금 잴이유가 있나? 나중에 토큰단위로 했을때 재면 되지 않나?" — Defer token eviction.

2026-12-28 — "휴리스틱하지 않나?"; "끝나는 거만 기준으로 하는 거면 휴리스틱하지 않나?" — Test correctness-preserving stability against completion alone.

2026-12-30 — "일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행" — Test allocation selection and dynamic state rounding jointly.

2026-12-31 — "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임" — Prepare independent Falcon replication.

2027-01-01 — "GGA+PW + KV 고정 배분 는 재지 마셈" — No new fixed-split arm.

2027-01-01 — "80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?" — Use .50 and isolate score quality.

2027-01-01 — "W4만 적용하고 상태와 KV는 원본 그대로 둔 기준 행을 수학·퍼즐에서 재도 될까요?  <- 왜 믈어보는 거지? 그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?" — Include KOR logic throughout.

2027-01-02 — "ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지." — Keep the existing precision menu.

2027-01-02 — "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임" — Require a measured improvement in selection or state coding.

2027-01-02 — "KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐" — Propose a non-divergence score for independent review before implementation.