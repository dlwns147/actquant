## Recommendation

**Run the Qwen counter comparison first. Rebuild the Falcon-H1R prices and queues in parallel, with answers conditional on the repaired queue result.** These settle different questions. Qwen can establish whether choosing heads better improves generated content. Falcon tests whether the method transfers to another architecture.

### What stands in the way

The user wants a practical score and search that progressively reduce both memories under a fixed cap, and a state quantizer suited to that process. A victory obtained because a competing method leaves memory unused does little to establish either contribution.

Three explanations compete.

1. **The price measures the wrong error.** Quantizing a clean state once misses how subsequent writes act on an already quantized state. On Nemotron, replaying the actual storage recursion raises single-head rank agreement from .944 to .995 (r4211). Squaring successive groups separately also reaches .997. This supports replay and weakens the case for coherent summation as the essential improvement.
2. **The price improves fidelity without improving answers.** On Nemotron, the older queue roughly halves KL against PM-KVQ with a four-bit state at 8K, yet scores 37.3% against 37.7% on puzzles (r4197, r4216). Tiny-R gets the overall damage approximately right while losing the head comparison, 1.100 times GGA's KL (r4276). Correct damage estimates alone are insufficient.
3. **The apparent improvement comes from calibration differences.** `code/mkw322.py` reveals that Qwen's GGA costs use WikiText-2, a different calibration codec and BF16 snapshots. Our costs use our own trajectories and write rule. The observed comparison changes more than the mathematical score.

The first explanation best accounts for the improved forecasts. The second is the most important unresolved obstacle. Earlier Qwen results strengthen it. Gradual lowering beats starting at the same final widths by 56.2 points on counters (r3830), while changing the write schedule gained 3.8 points largely through preserving output format (r3926). Neither establishes a benefit from head selection.

Falcon's supposed saturation has no surviving evidence. The 08:17 decision to develop a path-integrated price before verifying forward equivalence was premature. The 07:13 decision that only Falcon could decide answers should also be withdrawn.

### The first deciding test

Use `mk318c.py`, `mkw330.py` and `readw330.py` on Qwen3.5-4B W4. Reuse the 100 step-318 counter prompts, 720 requested lines, one sample, seeds 3180000 through 3180099, cap .50 and maximum 14,336 generated tokens. These are the existing frozen settings.

- **G** uses `q179kd1G`, eight FP8 slots, one fold every ninth write and the existing stored-path queue.
- **W** uses `q179kw1G`, following G's KV cuts and state-byte schedule with GGA's marginal cost per freed byte.
- Retain `ucd318` as the uncompressed reference.

Check every transition. The builder asserts W uses **no more** bytes than G. It permits undershooting by one head step. Report the difference and compare at the shorter token limit as a sensitivity check.

Score all 72,000 requested lines, missing lines wrong. Bootstrap paired texts 20,000 times with seed zero, using the existing 95% interval. Report common-line accuracy, fresh recall errors, format breaks and first differing cut alongside first differing generated token.

**M = 1.5 percentage points**, the frozen step-330 threshold. **U is unknown.** `read318c.txt` gives 53.9 − 48.0 = 5.9 points against uncompressed and 3.83 on common lines. Neither bounds G minus W. W is already built, so generating W is the smallest direct measurement. Before generation, count G's correct lines following the first differing cut. Dividing that count by 72,000 gives a strict ceiling on G's possible advantage under matched sampling.

- G leads by at least 1.5 with the interval above zero and fewer common-line errors → repeat with GGA recalibrated on identical trajectories and codec.
- W leads equivalently → reject fidelity alone as the selection criterion here.
- Upper bound below +1.5 → retire this head substitution for this setting.
- Otherwise double the independent prompt count once, then park an unresolved result. The reader's automatic “under about 1.5” verdict is unjustified for wide intervals.

### Falcon and outstanding work

Repeat the original calibration with the embedding multiplier restored, checking token-ID equivalence on every calibration class. Rebuild all dependent plans. On eight held-out 8K texts at .50 require SP/G2 ≤ .90 with interval below one, retaining J, separate-fold SP and PM-KVQ on GGA four, five and six bits. Pass → natural ZebraLogic answers excluding calibration items, paired exposure and the existing three-point bar. Fail → measure disputed marginal cuts from identical lowered prefixes before abandoning head selection.

Owed 5 is satisfied by step 318. Do 31 now, 27 with Falcon, 30 before answer claims and 25 before declaring no room. Keep 1, 2, 8, 12 and 13 for baseline and measured-memory claims. Defer 19 and 26. The abandoned gradient variants remove the immediate reason for 28–29.

[ GGA+PW](https://arxiv.org/html/2610.39931) is the closest head allocator and is represented by W. [FisherQuant](https://arxiv.org/html/2612.33476) supplies trajectory sensitivity for weights. [PM-KVQ](https://arxiv.org/abs/2505.18610) progressively lowers KV. None establishes this recursive state comparison. PM-KVQ plus GGA remains the practical benchmark, but changes reach and cannot isolate head choice. QBitDelta's full text was inaccessible, so owed 22 remains open and novelty is unclaimed.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve dynamic allocation under a fixed memory cap.
- 2026-12-28 — “우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임” — Hold the memory schedule fixed when testing head choice.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — Use correctness for evaluation only.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain head-level allocation.
- 2026-12-30 — “그니까 왜 아직도 gga pw 기반 점수에서 더 나은 걸 못찾는 거지, jsd 등 다양한 걸 고려하라했는데 말야” — Test the proposed score directly against GGA and distinguish fidelity from answer quality.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Separate the contribution of scoring from storage and search.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Retain the negative Tiny-R result and independently retest Falcon.
- 2026-12-31 — “지금 실험에 병목이 있나? 커널 패킹 최적화 작업도 계속 병행해 여기에 빠지진 말고” — Continue physical memory and throughput verification alongside the deciding experiments.