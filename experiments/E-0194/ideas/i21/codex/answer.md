## First test

Run **stored-path head selection against GGA on fresh, large ZebraLogic puzzles on Nemotron-3-Nano-4B**, at the existing 50% memory cap. Keep the KV decisions and state budget identical. Include the strongest practical rival, PM-KVQ on GGA+PW at four bits.

The conclusion that Nemotron has no room is premature. The answer experiment tested J, the previous score. It never tested stored-path selection. Moreover, uncompressed minus J was +2.0 points with a 95% interval of −8.8 to +12.7. That cannot establish a two-point ceiling.

## Why twice the KL buys equally good answers

The strongest explanation is that **the errors measured by average KL have different consequences for solving**.

`readan322.txt` contains a telling comparison missing from the headline result. At P4’s own reach, J trails P4 by 2.5 points. Allowing J its additional generation restores only two points. P4 finishes fewer puzzles, but 47.8% of its completed answers are correct against J’s 42.7%. Completion selects different puzzles, so this last difference is descriptive.

Three explanations compete.

- **Difficulty dilution.** On the 136 rows with at most 19 cells, J already scores 47.1% against uncompressed 44.1%. On the 22 rows with at least 25 cells, uncompressed scores 50%, J 13.6%, P4 22.7%. This predicts a larger compression loss on fresh large puzzles.
- **Harmless distribution changes.** Stored-path selection reduces KL even on difficult puzzles but leaves correctness unchanged at matched reach. Most of the saved error affects interchangeable reasoning text.
- **Insufficient sampling.** The apparent difficulty interaction disappears on fresh puzzles. The current large-puzzle result covers only eleven independent items.

I favor dilution, provisionally. The 8K KL comparison also includes counters, uses supplied text, and ends at P4’s reach. It measures a different population and intervention from natural 12K puzzle generation.

The score itself has a sound mechanism. In r4202, repeated rounding of already quantized states reduced actual error to 0–28% of the open-loop calculation on six of eight heads. Replaying the stored state repaired single-cut rank to .995 and improved matched head selection to .779 of GGA’s KL. Summing across folds has earned no separate credit.

## Experiment and decision

Freeze the [ZebraLogic](https://huggingface.co/datasets/WildEval/ZebraLogic) subset with at least 25 cells before reading further answers. Use every available unseen item, excluding calibration, gate and previous answer items. The threshold comes from the exploratory breakdown above. Use the two paired seeds, sampling, grader and 12,288-token limit of `mk322n.py`. Count every unfinished answer wrong.

Run five arms.

| Arm | Rule |
|---|---|
| U | Uncompressed reference |
| J | Existing joint queue |
| G2 | GGA head order following J |
| S2 | Stored-path head order following J |
| P4 | Progressive KV with fixed GGA+PW mean four-bit state |

Use `mk322p.py`’s unrotated S2 prices and `sol322c.follow` for both head substitutions. Keep J’s KV events, eight FP8 slots, nine-write fold and 0.50 × uncompressed memory at prompt plus 12,288. Audit actual state bytes after every event because `follow` can undershoot. Measure packed peak and throughput.

**M = three accuracy points**, the earlier step 305 adoption threshold. **U is unknown** on fresh items. The historical uncompressed advantage over P4 is 50.0 − 22.7 = 27.3 points on that exploratory subset, neither a bound nor a forecast. Before generating S2, count G2 failures whose generation reaches the first differing head decision. Their fraction bounds the paired gain under identical execution and random draws. Stop if below M.

Bootstrap whole puzzles 20,000 times as in `readan322.py`. Require S2−G2 ≥3 with its 95% interval above zero. Require a separate positive interval against P4 for practical superiority. Report J alongside and stratify by U’s natural length.

- Both pass → validate on Falcon-H1R after resolving its completion gate.
- Only G2 passes → retain the score and investigate the state/KV split.
- Upper endpoint below three against G2 → retire this head-order gain here. If KL still improves, investigate which reasoning decisions survive compression.
- Otherwise add one independent paired sample, then park an unresolved result.

## Priorities and published work

Keep the stored-path direction. Withdraw the aggregate ceiling conclusion. Defer tighter caps, rotations, slot search and Falcon’s engine port. The latter would delay the direct answer test.

Owed 2/12 require measured memory before attribution. Owed 23 is addressed by r4250 and 26’s length correction is done. Keep 5, 22, 24, 25 and 27 for their respective claims. Owed 1, 8, 13 and 19 do not precede this comparison.

[GGA+PW](https://arxiv.org/abs/2610.39931) supplies gradient-based head allocation. [ReplaySSM](https://arxiv.org/abs/2610.13778) supplies checkpoint replay. [FisherQuant](https://arxiv.org/abs/2612.33476) studies trajectory sensitivity for weights. Their distinction here is pricing the recursively stored candidate state for dynamic allocation. QBitDelta remained inaccessible, so novelty stays open. The strongest measured rival, [PM-KVQ](https://arxiv.org/abs/2505.18610) combined with GGA+PW, is included directly.

Requirements:  
2026-12-24 02:20 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed cap and real gradual allocation.  
2026-12-26 18:33 — “그니까 원본 모델이 어느정도까지 길이를 내놓고 답을 내놓은지에 대해서 나누고 그거를 비교하는게 낫지 않나?” — Report results by uncompressed natural length.  
2026-12-28 21:48 — “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Use label-free distributional prices and judge their consequences with answers.  
2026-12-29 23:41 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep the decision unit at the head level.  
2026-12-30 20:29 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Isolate the score’s contribution while holding the codec fixed.  
2026-12-31 02:27 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Test Mamba-2 directly and reserve a second architecture check.  
2026-12-31 05:06 — “그니까 왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?” — Compare stored-path selection directly against GGA at matched budgets.  
2026-12-31 06:15 — “네모트론만 고려하고 있는게 아니지 근데?” — Retain Qwen and Falcon transfer checks before claiming generality.