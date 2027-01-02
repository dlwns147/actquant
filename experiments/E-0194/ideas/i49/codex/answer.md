## The problem worth solving now

**Can we predict when lowering state precision improves a model’s ability to finish a correct answer, even when the released memory buys no extra tokens?**

This is the strongest remaining opening for a score outside the gradient and KL family. It also gives the state quantization work a concrete objective.

The user wants an efficient decision rule for shrinking both memories during generation, general across hybrid architectures. They doubt benchmark-specific accuracy predictors, artificial stopping, hand-picked forgetting rules and improvements obtained by expanding the compression menu.

## What the evidence establishes

- **Dynamic allocation works.** At equal measured peak memory, Qwen3.5-4B at .50 scored 54.8 against 49.3 for [PM-KVQ](https://arxiv.org/abs/2505.18610) with five-bit [GGA+PW](https://arxiv.org/abs/2610.39931), +5.53 points [2.52, 8.62] across MATH, ZebraLogic and KOR logic (420). Much comes from finishing more answers. The PM-KVQ port includes layer sensitivity and integer programming but omits learned key scaling. HybridQuant’s asymmetric state code with PW collapsed at 4K–8K without its full feedback buffer. That leaves the buffered method unjudged.
- **A superior allocation score remains unproved.** Gradient, JSD, finite perturbations, signed accumulated errors, interaction models, learned whole-plan predictors and direct KL search have been explored. Replay KL ranked eight damaging puzzle interventions at .905 (235), yet the learned queues increased KL 6.1% (243). Our state ranking lost 3.75 answer points to GGA at 8K–16K (383). KV ranking beat permutation by 3.81, but its replicated advantage over ordinary layer order was only 1.25 [−1.4, 3.9] (396–397). Own-generation divergence also chose the wrong write frequency (423).
- **Other objectives have been tried.** Retention, closing probability, structural-token margins, recall and answer agreement each captured something. Agreement gained 7.1 points mostly through completion (425). At a forced common deadline its advantage was unresolved, with 54% of 16K answers exceeding the answer allowance (426). Artificial forgetting gained 32 points at 8K but lost 21.2 on counters (185, 268).
- **Storage remedies remain conditional.** Dither, read-shaped rounding and correction together gained 0.44 [−2.31, 3.12] across four cells (376). Rounding every ninth write reduced divergence yet lost 7.25 points at 8K .50. Feedback, scale reuse and shorter write queues mostly received replay tests. Falcon stochastic rounding improved counter lines by 1.98 [−0.10, 4.12]. Falcon’s coupled puzzle comparison allowed gains up to six points, Nemotron’s up to 8.8 against GGA, and Tiny Falcon supplied replay evidence only. None settles generality.

The strongest clue is step 261. Starting 162 slow heads at three bits gained **14.8 points [9.8, 19.8] at 8K with the released bytes unused**. The related 16K intervention gained −1.0 [−5.2, 3.2]. These used an earlier codec. Early rounding may change persistent memory enough to prevent unproductive continuation. Alternatively it merely induces premature answers on unusually easy tasks.

## The deciding observation

Test whether **consistency under a known change of the question** selects beneficial early compression better than completion alone. [Multidimensional reasoning consistency](https://arxiv.org/abs/2503.02670) motivates the approach. I found no local test using answer-changing transformations to select compression schedules.

1. Use the step-420 packed Qwen W4 engine, .50, 8K and 16K, exact prefill, identical sampling streams and measured peak limits. Compare the current queue, step-406 delayed five-bit rule, and two versions of the current queue starting heads at three bits. Use step-261’s slow set and an equally sized fast set matched by layer and eventual width. Leave savings unused, preserve subsequent cuts with widths capped at three, and verify identical maximum reach.
2. Generate 64 independent calibration pairs per length, balanced across arithmetic, logic and grids. Transform arithmetic by adding a known nonzero offset to the requested result, rename grid entities bijectively, and permute logic answer options. Use independent draws. Score each plan by the fraction finishing both answers with the required transformation satisfied. Invalid answers score zero. Also record completion alone, ordinary repeated-answer agreement, closing logits and recall errors. Lock each selector’s winner per length before grading.
3. Judge on 200 fresh items per length, two paired draws, natural endings, equal task weights. Bootstrap items with simultaneous 95% intervals. Require the slow intervention to beat matched fast heads and the selected plan to beat both the current queue and completion selection by three points. If completion alone ties, retire the extra score. If early compression only increases malformed or wrong completions, retire that mechanism. Repeat an unresolved comparison once, then park it.

**M = 3 accuracy points. U is unknown** for early intervention. At 8K–16K the four saved orders’ perfect finished-answer chooser gained only 0.75 [0.12, 1.50] (427). Natural-answer hindsight gained 10.62 but transferred −0.50. Two-schedule ceilings were 6.5/3.8 (415), KOR upper estimates 4.8–6.7 (428). W4’s +1.78 and 308 extra tokens’ +1.84 are comparisons, not ceilings. The proposed factorial directly measures the missing room.

Budget approximately 20–32 GPU-hours, extrapolating from r5372–73, staged within 64. Prepare Falcon’s coupled replication and packed throughput checks alongside it. Defer token eviction, query-dependent token precision, pruning and shared-request scheduling because they change the decision being tested.

Requirements:
- 2026-12-18 — “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아” — No benchmark grades enter selection.
- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Existing packed widths and throughput checks remain mandatory.
- 2026-12-20 — “긴입력 태스크는 잠시 미루고 긴출력에 집중” — The test uses long generations.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Both memories shrink under a fixed measured peak.
- 2026-12-27 — “레이어 헤드 단위도 아직 우리만의 방법이 없는데 왜 토큰단위까지 고려하는거임 그건 다음 단계야” — Allocation stays at head and layer level.
- 2026-12-28 — “끝나는 거만 기준으로 하는 거면 휴리스틱하지 않나?” — Completion is an explicit rival to the proposed score.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Require transfer across tasks and examine recall damage.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test a new selection objective and the causal effect of early state quantization together.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prepare an independent Mamba-2 hybrid replication.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-split baseline run.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Use .50 and test the score directly.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Preserve the two-bit floor and existing menu.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Propose a label-free behavioral score for independent cross-model review before implementation. No experiment was run.