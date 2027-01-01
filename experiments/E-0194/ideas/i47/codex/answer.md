## 1. What the user wants

Find a better way to decide **which KV and recurrent-state memories to compress, when, and by how much**, as generation fills a fixed memory budget. The user also wants a better state quantizer for that setting, with evidence across hybrid architectures.

The latest priority is a score outside KL, JSD and their gradient approximations. Accuracy judges the method. It cannot train the score. Failure to finish needs an explanation. Merely predicting it, widening the bit menu, or demonstrating that joint compression helps would leave the main request unanswered.

## 2. What the evidence establishes

| Approach | What was actually tested | What remains open |
|---|---|---|
| Progressive allocation | Qwen3.5-4B W4, 100 slots, .50 budget, 4/8/16K, MATH, ZebraLogic and KOR. At matched measured peak, the joint method beat [PM-KVQ](https://arxiv.org/abs/2505.18610) with five-bit state by 5.53 points [2.52, 8.62], principally through longer reach (420). | At .60 the lead was uncertain. This establishes a system benefit on one model. |
| Gradient, decay, propagated error and learned prices | Eight severe puzzle cuts ranked well by replay KL (.905) and poorly by gradient (.05). Prices learned from joint cuts subsequently increased real-queue KL 6.1%. Searching 42 schedules on 16 calibration texts at 4K produced no confirmed improvement (235–243, 294). | Severe cuts and short replay cannot establish the ordering of competitive long schedules. |
| Allocation controls | At 8/16K, permuting KV heads lost 3.81 points. Against PM-KVQ’s sensitivity order the advantage was 2.31 [−0.4, 5.0]. Three falling schedules averaged 60.7/60.5/60.8 at 4/8K (396–406). | Neither the precise exchange rate nor the new state ranking beat the strongest simple alternatives convincingly. |
| State coding | Earlier residual correction gained 5.8 points at 7 MB over 634 items (E-0190). Dither, decay correction, rank reduction, buffered writes, scale refits and error feedback were subsequently tested, often on eight forced histories. Periodic coding reduced KL to .423 of ordinary coding yet lost 7.25 accuracy points at 8K .50 (399, 410–418). | The small replay studies bound no natural-answer gain. Falcon’s 109-puzzle comparison still permits +6 points. Nemotron’s harder puzzles yielded only 3.9% uncompressed accuracy. |
| Whole-output scores | Own-generation divergence repeated KL’s mistakes (423). Two-draw agreement gained 7.1 points, only 1.9 among completed pairs (425). Forced answers on 158 items showed zero accuracy difference, with intervals reaching +6.6 (426). | The latter excludes 42/200 items, potentially 21 points overall. About 30% of answers exceeded its allowance. |

Other limits matter. A perfect chooser between two schedules could still gain 6.5/3.8 points at 4/8K (415). Saving seven waiting writes buys 308 tokens, covering only 1.84 points of additional correct W4 answers on those fixed trajectories (424). Neither bounds a changed trajectory. The uncompressed reference’s 1.78-point advantage inside the wall is likewise no ceiling (422).

## 3. The problem worth solving

**Which compression errors change what the model remembers and subsequently writes into memory?**

The strongest clue is the reversal between fidelity and accuracy under periodic coding. Earlier interventions implicated weakened writes and repeated reconsideration. The rival explanation is that changing rounding alters reasoning duration without damaging useful memory.

[Compute, Commit, Retrieve](https://arxiv.org/abs/2612.23920) finds that recurrent computation can leave its effect in KV even when replacing the final recurrent state changes nothing. Its prefill intervention leaves our dynamic decode question open. [Positions Are Not Facts](https://arxiv.org/abs/2609.33759) also shows why recovering one value can sacrifice necessary context.

## 4. One deciding observation

Run a **crossed memory intervention during generation**.

Use step 399d’s Qwen W4, 8K .50, 200 items × two coupled draws, identical cuts, sampler and packed widths. Generate with every-write coding and once-in-nine coding. At the first state cut, independently replay each source prefix under both codecs. At the next completed 128-token block, construct all four combinations of recurrent memory and KV from those same-token replays. Include convolution state and pending writes with recurrence. Continue every branch under every-write coding to the original wall. Verify unchanged combinations reproduce their controls.

Measure paired natural accuracy, completion, repetitions and answer identity. Estimate each memory source’s effect averaged over the other source and their interaction.

On separate unlabeled calibration histories, introduce two competing single-token values for one identifier, then update it. Score each schedule by the signed logit margin of current versus superseded value, averaged over randomized identifiers, query delays and reversed assignments. Include unchanged identifiers to detect indiscriminate forgetting. This tests whether compression preserves distinguishable updates. Rank whole schedules by that margin, without fitting accuracy.

**M = 3 accuracy points. U is unknown.** Require simultaneous paired 95% bounds. A source recovering at least three points by its lower bound merits development. An upper bound below three retires that intervention. If only completion changes and the margin fails to order the four branches, retire this score. Otherwise validate its locked selection against [GGA+PW](https://arxiv.org/abs/2610.39931) in the same queue. Repeat an unresolved comparison once at 16K, then park it.

Budget at most 64 GPU-hours, with a one-item smoke test and timed pilot before committing. This is a proposed experiment, not a measured runtime.

## 5. Parallel work

Prepare Falcon replication, KOR and counter controls, packed-memory parity and GPU profiling. Finish the registered 16K agreement check. Defer evolutionary search until its objective predicts useful decisions. Shared pools, eviction and lower V widths change the setting. Shadowing and higher-order gradients retain the disputed objective.

Requirements:

- 2026-12-18 “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아” — Accuracy is reserved for judgment.
- 2026-12-18 “아니 모델링을 했으면 예측이 잘되는지를 확인을 해야지” — Require prospective prediction before adopting the score.
- 2026-12-20 “RULER 를 왜재는거지 긴 입력태스크라서? 긴입력은 성능 차이 없는거 알잖아. 긴입력 태스크는 잠시 미루고 긴출력에 집중” — Focus on long generation.
- 2026-12-24 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed budget and real dynamic cuts.
- 2026-12-26 “출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음 물론 그게 중요한 원인일 순 있겠지만 어떤 근본적이고 수학적인 모델링 같은게 제얀되어야 함” — Test memory transmission and competing-value discrimination independently of completion.
- 2026-12-28 “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Measure causal interventions, tokens, logits and generated outcomes together.
- 2026-12-30 “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Connect the score, state codec and joint memory mechanism.
- 2026-12-31 “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prepare independent hybrid replication.
- 2026-12-31 “지금 실험에 병목이 있나? 커널 패킹 최적화 작업도 계속 병행해 여기에 빠지진 말고” — Keep profiling and packing parallel.
- 2027-01-01 “GGA+PW + KV 고정 배분 는 재지 마셈” — Use the published state score inside a dynamic queue.
- 2027-01-01 “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Prioritize the .50 score failure.
- 2027-01-02 “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Retain the existing widths and task setting.
- 2027-01-02 “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Propose an independent non-KL hypothesis and falsification test for comparison with the other researcher's proposal. No experiment or additional model consultation was performed in this read-only assessment.