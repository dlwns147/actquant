## Recommendation

**Use interleaved counters to test the allocation score directly, with identical output histories across arms.** Keep KOR-Bench Logic as an independent, published end-to-end evaluation. Stop searching for another benchmark until we know whether changing the state–KV decision can improve recall at all.

### What is blocking progress

The user wants a principled way to decide which state or KV head should surrender memory as generation progresses. A gain from fitting more tokens, encouraging earlier termination, or combining existing quantizers does not establish that contribution.

Three results matter especially.

- Step 295 establishes that gradual allocation preserves content. At .60, X gets 70.6% of counter lines right against 48.1% with its own final widths throughout.
- Step 305b establishes that the write rule matters. G gains 3.8 points over X, but only 1.3 [−0.3, 2.9] on lines both write. Format failures fall from 77 to 8 texts.
- Step 273 challenges the assumption that protecting KV improves recall. Multiplying its price by eight **increased** recall errors by 2.20 [0.83, 3.57] per hundred lines. Making KV four times cheaper produced no clear gain either.

KOR Logic's −1.1 [−7.0, 4.3] among mutually completed answers fails its five-point gate. Conditioning on completion also changes which items are compared. It cannot establish that compression preserves content generally.

### Competing explanations

1. **X prices the wrong outcome.** Its squared log-probability change treats damage to punctuation and damage to a remembered number alike. A different allocation should improve recall despite worse overall KL.
2. **State damage impairs retrieval itself.** Protecting stored KV at the expense of recurrent computation can corrupt the query needed to retrieve it. Recall should deteriorate even with identical prefixes.
3. **Most apparent recall damage comes through generation history.** Earlier mistakes and malformed lines create later errors. Differences should shrink sharply when every arm reads the same history.

The evidence favors a combination of the second and third. Step 268 shows that KV precision matters independently, while steps 273 and 305b show why that observation alone cannot determine the joint allocation.

### One test to run first

Use the existing 720-line counter generator, 100 fresh programs, Qwen3.5-4B W4, and step 305b's .50 memory calculation. Replay each program's mechanically correct transcript through the actual gradual engine. Every arm receives exactly the same preceding tokens.

Run four arms.

- Uncut 8-bit state and 4-bit KV.
- X unchanged.
- X with KV prices multiplied by 0.25.
- X with KV prices multiplied by 4.

These are existing step 273 interventions, used to diagnose the score. Keep X's write rule and all other settings identical. Verify packed bytes at every cut. The uncut arm is a diagnostic reference outside the cap.

At every repeated counter access within all compressed arms' common physical reach, record the probability of each possible present value, 10 through 99, immediately before the left-hand number. Score complete numeral strings including the following space. Record whether the correct number wins and its log-probability margin over the strongest wrong number. Exclude first accesses because they read the prompt. Report operation and arithmetic errors separately.

Average recall accuracy within programs. Bootstrap whole paired programs 4,000 times as in step 268. Use simultaneous 95% intervals for the two alternatives against X.

**Advance if either alternative gains at least three percentage points with its lower bound above zero.** Three points is the existing step 305 practical threshold and the independently measured KV-induced recall loss in step 268. Kill this proposed allocation improvement if both upper bounds are below three. Otherwise report uncertainty.

Forecast unknown. Step 273 makes a large gain unlikely. Budget approximately 1.2–1.6 GPU-hours from existing arm timings, subject to a one-program replay timing check. Shard the four arms across eight gs14 cards, with Slurm handling independent baseline work.

### What follows

- **A different split wins.** Develop a price from the signed change in the margin between competing remembered values under actual state or KV cuts. Estimate it on separate calibration programs, then test its locked queue on fresh free generation. Require a gain over X and the settled PM-KVQ rivals at equal measured peak.
- **X wins but the uncut reference retains substantial recall headroom.** Test individual equal-byte state–KV exchanges before learning a whole-plan predictor. A global price multiplier may conceal opposing head-level errors.
- **Little recall headroom remains.** Move to the mechanism by which recurrent write errors break output structure. Retain counters as a diagnostic and ask the user before making them the primary evaluation.

The earlier decision to require another published benchmark before testing the score has lost its reason. The decision to stop whole-plan KL search stands. Step 294's best directions disappeared on fresh texts, and step 301's learned queues lost again. Leave pruning, additional forgetting, tighter caps, and 9B aside.

### Closest published work

[Positions Are Not Facts](https://arxiv.org/abs/2609.33759) separates preference for an updated value from complete-answer success, directly supporting this measurement distinction. [GGA+PW](https://arxiv.org/abs/2610.39931) prices state precision through future prediction sensitivity. [PM-KVQ](https://arxiv.org/abs/2505.18610) progressively lowers KV precision. None establishes which memory should surrender the next byte to preserve retrieval during joint gradual compression.

**Should interleaved counters become the primary content evaluation, with published tasks retained for independent end-to-end validation?**

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve fixed-memory, irreversible joint allocation.
- 2026-12-28 — “단계적으로 낮추는게 의미가 있는게 아니라 어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점이라니까?” — Test the allocation criterion directly.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Separate recall from termination and withhold general claims.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain head-level allocation exclusively.
- 2026-12-29 — “GGAPW 4/6 + PMKVQ랑도 재고있지?” — Retain the settled fixed-state rivals for validation.
- 2026-12-30 — “이전 score 관련 실험들과 관련 연구들을 참고해서 근본적인 gap, solution 에 대한 프로세스 밟아봐” — Use previous failures and published mechanisms to define the deciding experiment.
- 2026-12-30 — “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼” — Require a predictive content objective before fitting another surrogate.
- 2026-12-30 — “여러가지 테스트 해서 뭘로 사용할지 제안해” — Recommend counters and KOR Logic for distinct evaluation purposes after the multi-task screening.
- 2026-12-30 — “굳이? 왜 오래걸릴 만한 태스크를 쓰는거지” — Use mechanical grading without a judge model.
- 2026-12-30 — “GS14 는 왜 다안쓰고 있는거지?” “slurm 도 잘 안쓰고 GPU utilization 도 낮고 뭐하는거지?” — Specify parallel execution across available resources. No experiment was launched in this read-only review.