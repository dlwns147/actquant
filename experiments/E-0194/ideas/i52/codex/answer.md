## Recommendation

**Continue contribution 2 with one causal test of rounding error after a head loses precision.** Keep the present allocation, KV compression and generation limit identical. Establish whether correcting those errors actually earns answers before designing a cheaper correction.

### What the evidence says

The user wants a defensible rule for allocating bits and a state quantizer suited to falling widths. The existing method beats PM-KVQ on a five-bit GGA+PW state by 5.53 points [2.52, 8.62] across three tasks at equal measured peak memory (r5372). Its advantage comes from accommodating longer generations. That establishes the value of the setting. It leaves the requested methodological contribution open.

Three findings matter.

- Step 427 bounds the content gain from choosing among four saved orders at 1.50 points at the upper confidence limit. Even the apparent 10.6-point advantage of choosing by individual answers becomes −0.50 on another draw. Agreement at a common deadline remains unresolved. There is little reason to build another selector over those orders.
- Step 431 establishes a real numerical failure. Every-write rounding loses 47%, 62% and 66% of net updates in slow heads at four, three and two bits. Yet stochastic rounding increases stored-state read error. Removing bias while adding noise can make matters worse.
- The exact-state comparison in `ceil432.txt` changed KV precision, batch size and the entire history before the first cut. Its aggregate +0.12 [−3.00, 3.25] also conceals opposite estimates on puzzles (+3.67) and maths (−4.12). It cannot isolate damage introduced by falling widths.

The best-supported explanation is **insufficient exposure to damaging precision**. Of 77 slow heads, 72 still have eight bits at token 6,656. None reaches three before 10,880, near the 11,300 wall. Fixed-width replay greatly exaggerates their time at low precision.

The competing explanation is that a small number of irreversible conversions damage useful state immediately. A third is that repeated rounding after conversion destroys information cumulatively. These predict different outcomes below. Step 430 already contradicts a simple retention explanation for W9 versus W1. The counter results likewise show why improved numerical fidelity cannot establish improved reasoning.

### One deciding test

Run Qwen3.5-4B W4, 8K, .50, the existing 200 maths and puzzle items and four draws from step 429. Use the working Og schedule, identical slots, sampling streams, FP8 waiting writes, KV operations and individual memory walls in every arm. Fork from identical stored states before the first state cut. Verify identical prefixes.

1. **A** uses ordinary W1.
2. **B** carries only the rounding remainder from each downward matrix conversion into that head’s next matrix write, then discards it.
3. **C** starts carrying at each head’s first downward conversion and continues at every matrix write thereafter, including subsequent conversions.

For each eligible store with unrounded matrix \(X\), use \(Y=X+r\), store \(Q_b(Y)\), and set \(r=Y-Q_b(Y)\) in FP32. Initialize \(r=0\). B resets it after consumption except at another conversion. Follow step 431’s carry implementation. The extra buffer is an uncharged diagnostic intervention. It cannot qualify as a deployment result.

**M = 3 accuracy points**, the existing decision threshold. **U is unknown.** Neither exact-state accuracy nor reduced read error bounds this intervention. Before GPU work, use the small grade and cut records to calculate the absolute ceiling \(100\,N(\text{wrong and exposed to a state cut})/800\). Every other draw is unchanged or already correct. Stop if below three. Otherwise the intervention itself is the smallest direct test.

Grade natural correct answers, unfinished wrong. Report paired item-bootstrap simultaneous 95% intervals for B−A, C−A and C−B, retaining all draws per item. Separate jointly finished answers and changed endings descriptively.

- B gaining at least three with its lower bound there supports conversion damage. Pursue a correction computed during conversion alone.
- C clearing three and beating B supports accumulated damage. Investigate a packed carry representation only then.
- Both upper bounds below three retire these two interventions here. Exposure is the leading explanation if replay also confirms little accumulated error under actual cuts.
- Otherwise double draws once, then park unresolved results. Gains confined to endings establish no content mechanism.

### What waits

The 11:58 decision to test ideal carry is sound. Calling it a ceiling for every cheaper codec would be wrong. The earlier proposal to widen the bit menu has lost its reason. Avoid another KL score, added forgetting, and the rolling-code factorial.

No outstanding obligation precedes this diagnostic. Owed 93 precedes any new score in answers, 25 precedes a general head-order claim, and 97 precedes dismissing reverse KL itself. The remaining obligations concern other models, counter throughput or deferred baseline cells.

[Shin](https://arxiv.org/html/2611.38968v1) already carries a full residual at fixed precision. [GGA+PW](https://arxiv.org/abs/2610.39931) supplies the state representation and [PM-KVQ](https://arxiv.org/abs/2505.18610) progressive KV. The missing comparison isolates conversion from subsequent accumulation under falling head widths. The strongest measured practical baseline is already in step 420. Shin’s buffered form needs 16 additional bits per state entry and cannot serve as an equal-budget repair here.

Requirements:

- 2026-12-30 20:29 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Isolate a failure specific to contribution 2.
- 2027-01-01 00:58 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-allocation baseline.
- 2027-01-02 02:05 — “왜 내가 설정한 기여에 대해 회피하는 거지? 안되는 근본적인 원인이 뭔데?” — Test competing causes against actual answers.
- 2027-01-02 02:10 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Preserve the existing widths and caps.
- 2027-01-02 04:24 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Assess previous non-KL attempts and propose a direct causal comparison for joint review.
- 2027-01-02 07:37 — “다시 진행” · “왜 실험 결과를 읽는데 메모리 3GB나 쓰는거지? 로그인 노드 메모리 다써서 접속이 끊겼잖아” — Use small grade records for the preliminary bound.