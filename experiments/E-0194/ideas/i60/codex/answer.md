## Recommendation

Keep every-write coding (W1) as the working method. Test whether coding once every nine writes (W9) belongs specifically in heads that preserve the structure of an answer. **The evidence supports different functions across heads. Whether those functions require different write rules remains open.**

### What is actually going wrong

The user wants a better allocation and quantization method at fixed memory. We have spent too much effort explaining victories over inefficient baselines. Step 406 found essentially identical average accuracy across three allocation rules. Step 427 bounded the gain from perfectly choosing among four existing orders on completed answers at 1.50 points, below the three-point requirement.

The write-rule contradiction is more promising, but the premise needs correcting.

- With falling widths, W9 preserves the counter program for another 51 and 99 lines at .50 and .60. Before either run loses the program, its accuracy changes by −0.2 and +0.4 points (step 429). Its advantage concerns maintaining the sequence.
- At 8K .50, W9 loses seven points in accuracy and eight in completion. At a common forced deadline the two rules both score 64.9% (426). W9 has no demonstrated disadvantage in solving.
- W9 produces only .085 times W1's accumulated read error over 4,096 tokens (436). Even measuring divergence on each method's own generated text ranks them backwards (423). Label-free answer agreement initially succeeds (425), then loses its advantage under a common deadline (426).

The best-supported explanation is that recurrent state preserves both useful instructions and ongoing reasoning patterns. Preserving these has different consequences under a deadline. Exact state scores 67.4%, above both rules, so deliberately damaging memory is unwarranted.

The rival explanation is a common change in generation dynamics across all heads. A second rival is rounding-induced suppression of updates. That explains rolling coding's failure, but step 430 finds less suppression under W9 than W1. Neither scalar retention nor accumulated error orders all three rules.

### One test first

Test whether the previously identified heads that preserve structured output carry W9's benefit independently of its completion cost.

Steps 223–225 supply a calibration-derived intervention. Lowering 162 inexpensive slow heads improved maths by 52 points without demonstrated puzzle damage. Lowering 98 expensive heads in the third half-life quartile destroyed 36.5 points of puzzle accuracy at three bits. Step 224 found broken field names in 43 of 45 completed wrong puzzles. These are width interventions, so their transfer to write frequency is the hypothesis.

Use Qwen3.5-4B W4, Og's unchanged .50 schedule, prompt processing, sampling, FP8 eight-write queue and width conversions. From the first generated token, dispatch each head to its existing W1 or W9 implementation, retaining that assignment through every cut. Use the exact 98-head list from step 225, without refitting.

Run four paired arms:

1. All W1.
2. All W9.
3. W9 on those 98 heads, W1 elsewhere.
4. W9 on 98 controls, W1 elsewhere. Within each layer match the selected heads without replacement to unselected heads by minimum total absolute log-half-life difference, breaking ties by head index.

Start with step 399d's 100 counter prompts at .60, where the uniform difference is largest. Reuse uniform outputs only after token parity. Measure right lines, first program failure and accuracy before failure. Bootstrap paired prompts with simultaneous 95% intervals.

**M = 1.9 points**, the existing counter decision threshold. **U = unknown.** Uniform differences cannot bound mixed-head interactions. The two mixed arms are the smallest direct test.

I predict arm 3 gains at least 1.9 points over W1 and beats arm 4. A common effect predicts comparable gains from both masks. Kill this split if either gain's upper bound falls below 1.9 against W1 or at or below zero against controls. If both lower bounds clear their respective thresholds, test the locked split on 8K .50 maths and puzzles, requiring less than three points lost against W1, then KOR and another hybrid. Otherwise add one independent draw and park if unresolved. A gain confined to output format cannot establish improved content.

Measure packed peak and throughput before adoption. The assignment is compile-time metadata, with unchanged per-request storage.

### Prior work and decisions

[PACE](https://arxiv.org/abs/2610.29545) already supplies periodic rounding and mixed head widths. [GGA+PW](https://arxiv.org/abs/2610.39931) supplies head allocation and buffered writes. [LeapQuant](https://arxiv.org/abs/2609.38166) also buffers updates. The remaining question is whether different heads require different rounding schedules at identical storage as widths fall. GGA+PW and both uniform cadences are represented in the comparison. Falcon's published stochastic rounding already matches exact state within uncertainty (435), so it comes first there.

Step 419's rejection of switching based on histories generated under different rules was unjustified. A late switch remains untested. Keep step 406's closure. Defer new divergence scores, queue shortening, additional forgetting and KV timing experiments.

No owed item blocks this four-arm diagnosis. Owed 83 applies above four counter arms, 93 before a new allocation score, 106–107 before KV timing claims. Keep 25, 26, 35, 44, 49 and 58 conditional on their original claims. Owed 97 remains necessary only to reject reverse KL itself.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the dynamic joint schedule and fixed memory.
- 2026-12-28 — “dynamic state mixed precision 만의 보정식이 기여점이 될건데 휴리스틱 베재하고 논의해서 프로세스 밟아봐 기존 연구도 참고하고” — Test a causal head distinction using existing interventions and published controls.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — No benchmark accuracy enters the assignment.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Address contribution 2 directly and keep contribution 1 open.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Keep queue capacity unchanged.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Test functional specialization without a divergence objective.
- 2027-01-02 — “그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아” — Identify the published gap, competing explanations, intervention and stopping rule.