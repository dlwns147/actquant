## Recommendation

Run **X, F and G on the actual 8K reasoning benchmark at 50% memory**. The most promising finding is that changing how the recurrent state is stored changes both the damage from lowering its precision and the accuracy of the score used to allocate bits. Whether either improvement buys better answers remains unknown.

### What the evidence establishes

The user wants a better method for dynamically shrinking state and KV under a fixed memory limit. The gains from simply allowing state precision to fall are already substantial. They do not establish that X chooses the right heads to lower.

Three findings matter beyond the supplied summary.

- Step 295 shows that gradual allocation beats using X’s final widths throughout by 22.5 points on counters at 60% memory. Timing matters even when both methods usually finish.
- Step 296 shows that bits **can** compensate for storage damage. Raising the remaining two-bit state heads to three bits reduced divergence by 22% for another 0.55 MB. Raising KV to three bits saved 25% for 9.7 MB. Yet protecting the slow heads at equal memory saved only 1.1% in actual gradual replay (step 298b).
- Whole-plan scoring received a real test. The direct search failed to reproduce a 3% improvement on independent texts (step 294). Switching to learned whole-plan prices halfway through generation made divergence 10.6–21.6% worse at 4K and 2.2–32.2% worse at 8K (step 301). These results reject those predictors under the old storage rule. They establish no general ceiling on search.

HX1017 also exposed a genuine conflict. In step 217, lowering its other 347 heads helped maths by 19.5 points and hurt puzzles by 50.5. A score that measures only error magnitude cannot distinguish these directions. Deliberately increasing forgetting subsequently cost counters 21.2 points. Keep it excluded.

### The competing explanations

For a fixed input trajectory, write the state error approximately as

\[
e_t=A_t e_{t-1}+\epsilon_t,
\]

where \(A_t\) propagates previous error and \(\epsilon_t\) includes fresh encoding error. Lowering precision increases the latter. Repeated encoding gives persistent heads many opportunities to accumulate it. Buffering writes removes most matrix-rounding events while retaining the intervening updates.

This explanation predicts improvement even before the first cut. That happened at 8K, where divergence fell from 2.17 to 0.98 millinats per token. Removing the existing write correction barely changed the result (step 299). Storage frequency is the best-supported cause of the fidelity loss.

A competing explanation is that most recovered fidelity affects harmless output details. It predicts little improvement on reasoning despite lower divergence. Another is that the old prices misallocate memory under the new codec. It predicts G beating F on answers.

Step 304 cannot decide between them. Its eligibility gate failed. Moreover, the supposedly uncut reference itself departed from the requested format on 81 texts against eight for F. Treating that reference as an upper bound on F was the wrong decision. The earlier decision to abandon that particular counter setting remains correct.

### One test first

Use Qwen3.5-4B W4, the existing 8K 50% benchmark specification, 200 items and two paired seeds. Preserve the sampler, natural stopping, grading and per-item caps. Count unfinished answers as wrong.

- **X** uses the existing per-write implementation and prices.
- **F** uses X’s prices, buffers eight FP8 writes and folds on the ninth, following step 300 exactly.
- **G** uses F’s implementation and the frozen step 300 calibration prices measured under that implementation.

In every arm start at state eight and KV four, use the existing width menus and lower the cheapest head or K/V head per byte whenever full. Remove the duplicate queue allocation, charge the 3,840 extra bytes, smoke-test packed equivalence and measure peak bytes and throughput. Reuse X only if equivalence and memory accounting match.

Estimate paired accuracy differences F−X and G−F, resampling items with their seeds together, with simultaneous 95% intervals. Report maths and puzzles separately, along with answer correctness, generated tokens and logits.

Use **three percentage points**, the existing step 304 practical threshold. For each contrast, advance if its lower bound reaches three, retire that improvement at this setting if its upper bound falls below three, otherwise make one independent confirmation and park unresolved results.

The forecast for accuracy is unknown. Step 300 predicts divergence ratios of .654 and .969 respectively. Step 143 already demonstrated that better answers can accompany worse divergence.

If F wins alone, make periodic storage the common baseline. If G wins, test codec-specific allocation against that baseline. Confirm promising results at 4K and 16K, both caps, against static and PM-KVQ with GGA+PW at four, five and six bits under identical storage. If neither wins, investigate the signed task conflict from step 217 before another predictor.

### Prior work and exclusions

[PACE](https://arxiv.org/abs/2610.29545) and [LeapQuant](https://arxiv.org/abs/2609.38166) already buffer writes. [GGA+PW](https://arxiv.org/abs/2610.39931) already prices heads using gradients. The open question is whether recalibrating prices for periodic storage improves joint dynamic allocation down to two bits at equal measured peak memory.

Defer pruning, token allocation, 9B and another generic divergence search. Use GS14 and Slurm for eligible runs. No evidence supplied establishes a storage shortage.

Requirements:
- 2026-12-24 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve joint dynamic allocation and measured memory limits.
- 2026-12-28 “GS14 GPU 다 써 그냥” — Use available GS14 capacity.
- 2026-12-29 “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require improvement over X itself.
- 2026-12-29 “GGAPW 4/6 + PMKVQ랑도 재고있지?” — Include the requested matched rivals.
- 2026-12-29 “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain head-level decisions.
- 2026-12-30 “이전 score 관련 실험들과 관련 연구들을 참고해서 근본적인 gap, solution 에 대한 프로세스 밟아봐” — Compare previous failures, competing causes and published remedies.
- 2026-12-30 “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼” — Account for the independent whole-plan predictor tests.
- 2026-12-30 “그리고왜 9b로 갑자기 넘어가는 거지 근본적인 해결책이나 원인을 안찾거?” — Resolve the mechanism on 4B first.
- 2026-12-30 “왜 4k로만 판단하고 잇는 거고 왜 손실이 저장할때만 생기는 거지? 그걸 비트로 보상이 안되나? 저장 손실에 대한 근본적인 해결책이 뭔데?” — Start at 8K, quantify bit compensation and isolate storage from allocation.