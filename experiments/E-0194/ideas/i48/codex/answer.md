## Decision

Withdraw the current-versus-superseded margin. **I would stop developing another score for individual cuts on these results.** The evidence supports retiring the proposed scores. It does not establish that every possible allocation has less than three points left.

The next test should measure how much choosing between existing orders could recover through answer content alone. It costs no GPU time.

## What stands in the way

The user wants a better way to decide which state head or KV head to lower as memory fills, or a better way to store the state as its precision falls. The distinction matters because step 420 already beats PM-KVQ with GGA+PW at mean five bits by 5.53 points [2.52, 8.62] at equal measured peak across three tasks. That establishes a useful deployment result. It leaves the contribution of the score unresolved.

Three explanations compete.

- **Selective forgetting.** Useful heads distinguish obsolete information from information still needed. Step 136 predicts against this. The distinction was +0.008 [−0.013, 0.028]. None of 768 heads showed the proposed separation. Step 137's corrected state contribution was 3.4% and 3.9%, with interactions of 6.8% and 6.4%. I accept p210's qualification that exchanging a valid fact in exact memory does not measure damage from quantization. That leaves a possibility without positive evidence. Step 235's unreadable answers cannot supply that evidence. I withdraw the margin.
- **Loss of useful information.** Better orders should produce more correct answers at a common deadline. Step 426 found 0.0 [−4.0, 3.8] points despite a natural advantage of seven points at 8K. Agreement gained 3.7 [−1.7, 9.3]. The 1,024-token allowance censored 54% at 16K. The comparison with nothing lowered also changed batch size. Neither result excludes three points.
- **Changes in completion time.** This best fits the evidence. Step 397 found 38 additional correct answers and 42 additional endings, with only two additional correct answers among 418 paired completions. Step 399 isolated a genuine content benefit from delaying KV cuts, +3.21 lines per hundred among lines both wrote. Changing which units fell at the same times gave −0.16 [−1.36, 1.01]. Timing and unit selection deserve separate explanations.

Agreement was a genuine alternative to gradients. Its target failed to separate the disputed plans reliably, and the proposed direct implementation costs about 243 GPU-hours per complete decision. Rank and retained capacity remain untested. Neither has evidence here that it distinguishes useful memory from persistent mistakes. My forecast for the withdrawn margin is zero demonstrated points.

## One deciding test

Use the saved Qwen .50 runs from steps 383, 396 and 397. Keep separate matched comparisons of Og against Op, PM-KVQ sensitivity order Ow, and KV permutation Oy. Match item, seed, length, starting codes, cut times and byte schedule. Reject mismatched rows. Use 8K and 16K equally.

For each alternative \(a\), item \(i\), draw \(s\), calculate

\[
d_{ias}=1[\text{both finish}](1[\text{a correct}]-1[\text{Og correct}]).
\]

Average draws first. The perfect item chooser's gain over Og is

\[
U_{\rm saved}=100\,\mathrm{mean}_i\max(0,\max_a\bar d_{ia}).
\]

Use only common draws for the joint maximum. Report each pair separately too. Repeat with Ow as reference. Choose on one draw and evaluate on the other, then reverse. Break ties toward the reference. Bootstrap paired items within length for 95% intervals. Report natural accuracy and unmatched endings separately.

**M = 3 points**, the standing decision threshold. **U for a new allocation is unknown.** For the narrower saved 8K state comparison, `results.jsonl` r5083 already gives a ceiling of approximately 2.2 points: 64.2% ended minus 62.0% correct. Even repairing every completed mistake cannot return three. The proposed maximum includes every observed combination available to an item chooser within its specified menu.

- Upper bound below three against either strong reference ends that menu as a content lever.
- Lower bound at least three with positive held-out selection warrants examining the disputed cuts from identical lowered prefixes, owed 25.
- Otherwise use one independent replication of the disputed pair if the bound allows three. Park it if still unresolved.

This is a diagnostic using grades. No deployment score learns from them.

## What to leave aside

Reverse the January 2 04:49 decision to advance my margin. Keep step 426 parked. Step 407's claim that nothing lowered bounds every allocation was mistaken. Step 396 also withdrew step 391's KV-price claim.

This test addresses owed 99 in part. The combined published-order rival in owed 93 remains necessary before any new score enters answers. Owed 97 matters only for diagnosing reverse KL, 96 lapses with its failed screen, and 101 precedes any new state-code forecast. None blocks this reading.

[Positions Are Not Facts](https://arxiv.org/abs/2609.33759) already demonstrates stronger updated-value preference alongside worse complete answers in six models. It supplies no joint precision price. [PM-KVQ](https://arxiv.org/abs/2505.18610) and [GGA+PW](https://arxiv.org/abs/2610.39931) are included together in the strongest measured rival. Their simplest combined on-demand ordering still needs the matched comparison. No widening of the setting is indicated.

Requirements:

- 2026-12-18 — “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아” — Grades judge recoverable room only.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed cap and falling precisions.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Give no general credit for earlier endings.
- 2026-12-29 — “당연히 그에대한 trade off도 고려해야하고” — Separate correct content from completion.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Evaluate the score's own contribution and cost.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Keep the existing widths and tasks.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Assess alternatives outside output closeness, withdraw the unsupported proposal, and submit one deciding test for joint review.