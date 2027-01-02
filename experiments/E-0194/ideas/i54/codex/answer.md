## Why there is still no fundamental progress

The work has established that **letting both memories shrink is useful. It has not established how to choose what shrinks, or how to store the shrinking state better.** Those are precisely the two contributions the user asked for.

The mistake was repeatedly treating evidence for the setting as evidence for the method, then looking for another comparison whenever the method failed.

Step 420's 5.53-point advantage at matched peak memory is real. But step 406's joint queue and two much simpler schedules average 60.7, 60.5 and 60.8. On Falcon, step 403's dynamic state beats a fixed four-bit state with on-demand KV by only 0.15 points after both receive stochastic rounding. The published methods plus straightforward changes explain much of the apparent advance.

## What is actually going wrong

Three explanations compete.

1. **The score misses important differences between decisions.** There is compelling evidence of misranking. On Qwen, rounding once every nine writes substantially improves even the divergence measured on the model's own generations, yet loses seven accuracy points. But a bad ranking does not establish that a better available decision exists. Step 427's perfect choice among four orders gains only 0.75 [0.12, 1.50] points on jointly finished answers. Agreement without labels largely measured completion in step 425. Forced-answer agreement was inconclusive.
2. **The state deteriorates as its width falls.** Step 431 establishes a physical mechanism. At four bits, slow heads lose 47.2% of their net update. But almost all those heads retain high precision until late. Leaving the state at eight bits gains −2.50 [−5.50, 0.50] on Qwen maths and puzzles and −0.48 [−3.37, 2.16] on KOR.
3. **Errors accumulated before narrowing determine what survives narrowing.** This is the most promising unresolved mechanism. Falcon step 360 found that independently reversing rounding-error signs leaves only 2.5% of excess divergence. Step 402 recovered 3.13 counter points with exact state before any narrowing. Published stochastic rounding recovered 1.60. Whether inherited error still matters once that remedy is applied and widths fall remains unknown.

The January 2 14:15 decision went too far. An uncompressed trajectory cannot bound every compressed trajectory's accuracy. The corrected step 433 excludes three points for particular restorations. It does not establish precision surplus everywhere.

## One first test

**Test whether narrowing amplifies inherited matrix error on Falcon-H1R.** Pursue contribution 2 first.

Complete owed 104's inexpensive saved-file Falcon comparison before GPU work. Do not start with the missing KOR cell. It measures removing forced KV cuts above budget and leaves the practical decision unspecified.

Use step 403's G2s, Falcon counters, 100 prompts, 14,336-token reference, .50 budget, identical slots, draws, KV schedule, state widths, queue and stochastic rounding. Maintain a diagnostic FP32 matrix alongside each head, updated from the same layer inputs and waiting writes. At each head's first width reduction, run four paired arms.

| Arm | Matrix supplied to the first reduction | Subsequent folds |
|---|---|---|
| A | Ordinary stored matrix | Ordinary |
| B | FP32 shadow | Ordinary |
| C | Ordinary stored matrix | Recompute from an FP32 shadow initialized at the reduction |
| D | FP32 shadow | Continue from that shadow |

In every arm the model reads the prescribed quantized matrix. In C initialize the shadow from the decoded reduced matrix. Preserve random streams by head, token and entry. Verify identical prefixes before intervention.

Measure correct lines out of 720, paired by prompt, with simultaneous 95% bootstrap intervals for B−A, C−A and D−A. Report lines both wrote separately.

Inherited error predicts B−A positive and larger than C−A. Continuing accumulation predicts the reverse. A gain confined to D indicates interaction. No meaningful recovery supports the starting-code remedy already being sufficient.

**M = 1.9 counter points**, the existing Falcon decision threshold. **U is unknown.** Step 403's 43.1−40.9 = 2.2 points mixes different conditions and cannot bound this intervention. This experiment measures the recoverable effects directly. If all three upper limits fall below 1.9, retire these repairs. If a lower limit reaches 1.9, derive a same-byte correction for the winning error source. For inheritance, test whether the discarded residual can be represented at the transition using the existing write queue. For continuing error, target recurrent accumulation. If unresolved, allow one stronger paired test, then park it. Any practical winner must beat G2s and F4s at measured peak and throughput on fresh main tasks. Counter gains alone establish no contribution.

## Prior work and outstanding obligations

[Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) already supplies the stochastic remedy. [GGA+PW](https://arxiv.org/abs/2610.39931), [PM-KVQ](https://arxiv.org/abs/2505.18610) and [joint KV/state quantization](https://arxiv.org/abs/2611.38968) do not settle this transition experiment. G2s incorporates the strongest observed simple repair. The joint paper's extra residual requires charged storage.

Owed 35's matrix diagnosis was answered by step 360. Owed 83 applies if expanding beyond four counter arms. Keep 93 before any new score contest and 25 before ruling out head selection. Defer 26, 44, 49 and 58 to their original claims. Drop 97 as a prerequisite because this test makes no claim that divergence itself is universally invalid. Do not widen widths, tasks or budgets.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed budget and dynamic schedule.
- 2026-12-28 — “dynamic state mixed precision 만의 보정식이 기여점이 될건데 휴리스틱 베재하고 논의해서 프로세스 밟아봐 기존 연구도 참고하고” — Isolate the width-transition mechanism before designing a correction.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Prioritize contribution 2 and distinguish it from baseline gains.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Test the unresolved mechanism on Falcon and require transfer.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Keep the existing width menu.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Account for the failed label-free alternatives and use a causal intervention outside the divergence family.
- 2027-01-02 — “그래서 왜 아직도 내가 설정한 기여에서  근본적인 진행이 없는 거지?” — Identify the mistaken inference, the unresolved cause and a test that can end the proposed direction.