## Recommendation

Keep X as the reference. **Reprice the joint allocation under the new write rule, and test whether it prevents errors that propagate through subsequent generation.** This is the remaining justified test of the score before changing the experimental setting.

### What is actually limiting accuracy?

The apparent contradiction rests on two different experiments. Step 299 reduced KL by 40%, 47% and 62% at 4K, 8K and 16K using fixed final widths. Step 300 measured generated answers under gradual lowering, using prices calculated for the old write rule. The corresponding gradual KL against the exact state remains unverified.

Three explanations compete.

1. **Exposure.** The largest improvement occurs at widths reached shortly before memory runs out. At earlier plans the improvement was only 13–18%. This predicts much smaller savings over real trajectories.
2. **Error propagation.** A counter can be updated correctly from a previously corrupted value and remain wrong for many lines. Preventing a late error saves fewer lines than preventing an early one. This predicts fewer fresh errors alongside unchanged total wrong lines.
3. **Wrong allocation after changing the codec.** Rounding less often changes the relative cost of state and KV precision. Keeping the old queue can spend scarce bytes protecting errors already removed by the new codec.

I favor the first two together. At .50, fresh errors fell from 6.40 to 4.49 per hundred lines while accuracy fell one point. The improvement was concentrated in a few texts. Moreover, the uncut model gains only 2.6 points within X’s reach, concentrated in the last third. These are empirical comparisons, not mathematical ceilings.

The third explanation remains actionable. Step 300a shows that the old gradient approximation understated four-bit damage fivefold. Under the new rule it predicts four-bit damage within 5%. The failure of searches under the old rule cannot settle this new allocation problem.

### One deciding experiment

Use Qwen3.5-4B W4, the existing .50 and .60 caps, and the same packed memory accounting. Run three paired arms.

- **A** — deployed X.
- **B** — nine-write folding with X’s original queue.
- **C** — nine-write folding with prices recomputed under folding.

For C, repeat X’s existing 32-text calibration, 2,048-token horizon and gradient estimator, including KV gradients through the changed recurrent computation. Compute every permitted adjacent width transition using the actual stored state and pending queue. At each memory shortage choose the smallest increase in estimated damage per newly freed byte, recomputing KV bytes at the current length. Keep X’s tie-breaking, initial widths and packing. Eight pending writes plus the incoming write determine nine. No new tuning constant enters.

First replay A/B/C on the existing 40 unseen calibration texts at 4K, 8K and 16K using identical forced prefixes and an exact-state reference with identical reference KV across arms. Record whole-trajectory KL, changes in freed bytes by component, and the logits at repeated-value decisions on separate generated calibration sequences.

**Kill repricing if C fails to reduce B’s trajectory KL by 3% at both 8K and 16K**, using step 294’s existing materiality threshold. Report paired intervals. Verify the three-GPU-hour allowance with a smoke measurement before scaling.

If it passes, lock C and judge fresh counters against A/B and PM-KVQ with GGA+PW at mean 4/5/6/8 bits. Measure paired right lines, fresh errors, and subsequent wrong lines inherited from each error until recovery. Report measured peak and throughput. Require a positive paired 95% lower bound against X for an accuracy claim.

My forecast is little aggregate improvement on present counters. The magnitude of C versus B is unknown. If gradual B barely improves KL, exposure explains the discrepancy. If KL improves and inherited losses remain, retire aggregate KL as the selection objective here. If C wins, replicate on another long-output dependency task.

### Where a better score could matter

Use long generated records with independent updates and later reuse, where compression begins well before the last required decisions. Screen the setting beforehand by comparing uncut and X over their common reachable lines, then measuring how much an ideal state-only or KV-only restoration recovers. Require a detectable recoverable gap before searching. The existing .50 last-third gap of 7.5 points is a promising diagnostic.

Do not reopen pruning, token allocation, added forgetting, 9B, or another learned predictor of the old KL. Step 236 achieved .929 rank correlation on unseen head sets, yet step 301’s learned queues lost at both lengths. Step 295 establishes genuine value in gradual lowering. Declaring all allocation scores exhausted would go beyond that evidence.

[PACE](https://arxiv.org/abs/2610.29545) already supplies periodic rounding. [PM-KVQ](https://arxiv.org/abs/2505.18610) supplies progressive KV lowering. Neither establishes how changing recurrent write frequency changes the joint allocation optimum. [Positions Are Not Facts](https://arxiv.org/abs/2609.33759) independently demonstrates that improving local value preference can worsen complete answers. Its intervention edits memory access, leaving progressive joint precision unresolved.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Joint gradual lowering under one fixed cap.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — Accuracy judges locked choices only.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require improvement over X itself.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain individual head decisions.
- 2026-12-29 — “GGAPW 4/6 + PMKVQ랑도 재고있지?” — Include fixed-state progressive KV comparators.
- 2026-12-30 — “이전 score 관련 실험들과 관련 연구들을 참고해서 근본적인 gap, solution 에 대한 프로세스 밟아봐” — Ground the proposal in previous failures and published methods.
- 2026-12-30 — “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼” — Distinguish successful whole-plan prediction from failed prospective selection.
- 2026-12-30 — “그리고왜 9b로 갑자기 넘어가는 거지 근본적인 해결책이나 원인을 안찾거?” — Resolve the mechanism on 4B first.
- 2026-12-30 — “왜 4k로만 판단하고 잇는 거고 왜 손실이 저장할때만 생기는 거지? 그걸 비트로 보상이 안되나? 저장 손실에 대한 근본적인 해결책이 뭔데?” — Test all three lengths, isolate write frequency and reallocate bits under the changed storage mechanism.