**Keep Og as the working allocator. Test whether repeatedly rounding recent state writes destroys information that could be preserved at the same storage cost.** The first experiment should isolate that cause under falling widths, before building another score or codec.

## What the results establish

The goal is better long-output accuracy at a fixed measured memory limit, with a defensible rule for allocating precision and a hardware-friendly state representation. Beating a rival that leaves memory unused does not settle either question.

Step 406 justifies ending the present order tests. The three rules averaged 60.7%, 60.5% and 60.8%. Their apparent length dependence weakened on fresh draws. Step 401 also changes the interpretation of the earlier ten-point lead over the best fixed state. Inside that rival's length limit, the lead was only 0.56 points.

Two findings survive. Delaying KV compression until necessary improves counter accuracy on Qwen and Falcon. Allowing state precision to fall buys useful generation length on Qwen. Neither establishes that our particular prices are necessary.

**The remaining actionable loss is in state storage.** On Qwen, changing the write rule alone recovered 3.50 points before any precision cuts. On Falcon, exact state recovered 3.13 points with KV unchanged. These losses have different likely causes.

## Why the writes matter

In Qwen's current implementation, a waiting write's left vector starts at \(p=\beta k\). At every subsequent token it becomes

\[
p' = Q_{\rm FP8}\{a[p-\beta k(k^\top p)]\}.
\]

Each rounding error enters the next transformation and eventually the historical matrix. The value vector is encoded only once.

Three explanations compete.

- **Repeated vector rounding.** Keeping the initial FP8 error but eliminating subsequent rounding should recover most of the benefit of keeping raw writes.
- **Initial vector rounding.** Recovery should require preserving the original vector too.
- **Historical matrix rounding.** Neither intervention should substantially help while the matrix is rounded every token.

The first is my leading explanation for Qwen. The recorded replay in `code/mk405.py` gives the ordinary implementation roughly ten times Z9's squared read error. Exact left vectors bring it close to R1. However, R1 also changes operation order. `lost405.txt` shows that R1 delays the first program failure by 66 lines [34, 99], while its gain on jointly written lines is only 0.9 [−0.9, 2.6]. The attribution of 72% to vector rounding is premature.

Falcon is different. Step 345 left 99.4% of the divergence with exact waiting writes. Step 360 implicates accumulated matrix rounding there.

## The first test

Run one three-arm causal experiment on Qwen3.5-4B W4, using step 399d's dynamic `.60` counter configuration, 100 texts, identical draws, 100 slots, 720 requested lines and 14,336-token limit. This cell had the largest observed write-rule gain.

1. **A** reproduces Og exactly.
2. **B** encodes each new left vector in FP8 exactly as A, then maintains its decoded value in FP32 through subsequent transformations and folding.
3. **C** also removes the initial FP8 rounding of that vector.

Use `kern183.py`'s existing transformation, merge order, matrix rounding, eight slots, value encoding and width-change schedule throughout. Preserve pending vectors across cuts. Verify A token-for-token against the saved run. B and C use diagnostic scratch memory and cannot compete as deployment methods.

Use paired whole-text resampling, 20,000 replicates, seed zero, and 97.5% intervals for B−A and C−B, following step 405. Report correct lines out of 720, jointly written accuracy, first program failure and recall errors.

**M = 1.9 percentage points**, the existing counter threshold. **U is unknown.** Neither the exact-state difference nor Z9 bounds a different rounding trajectory. This is the smallest direct intervention distinguishing the causes.

- A contrast reaching M with its interval above zero supports that cause. Require improved jointly written accuracy before claiming content recovery.
- An upper endpoint below M retires that specific intervention here. If both fail, investigate matrix rounding, including the combined C−A result before dismissing vector errors.
- Otherwise repeat once on 100 fresh texts, then park unresolved results.

If repeated rounding wins, reconstruct pending vectors from stored original keys and gates at read and merge time, retaining everyday matrix rounding. Check the actual byte layout, throughput and 399d's three-point safety margin on reasoning tasks. Test Falcon separately.

## What waits

The earlier decision treating unlowered precision as a ceiling was wrong. Compression can improve completion. Do not revive horizon pricing, token allocation, pruning or a benchmark-trained predictor. Owed 88's saved-text analysis is available. Owed 83 applies above four arms. Owed 2 and 43/49/52 remain prerequisites for deployment and published-baseline claims. Owed 25/87 can wait.

[GGA+PW](https://arxiv.org/html/2610.39931v1) already maintains FP8 write pairs. [PACE](https://arxiv.org/html/2610.29545v1) already buffers inputs and rounds periodically. Neither establishes the proposed separation under falling widths. The strongest relevant practical comparison remains GGA+PW with [PM-KVQ](https://arxiv.org/html/2505.18610v1) and its on-demand improvement. Both are represented in the record, with reference fidelity still outstanding. They cannot isolate this internal error.

Requirements:
- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Require packed storage and throughput verification.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the dynamic schedule and fixed deployment cap.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — Use accuracy only to judge interventions.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require improvement over Og.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep allocation at head level.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Prioritize the second objective while the first lacks demonstrated gains.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Distinguish Qwen and Falcon mechanisms and require transfer testing.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-KV baseline.