# 재게이트 결과: K1과 K2 수정안 (마지막 수정)

- **K1:** PARK, 등급 moderate. GPU 없이 계산하는 수용량 상한 하나가 이 경로를 계속할지 정합니다.
- **K2:** REJECT, 등급 moderate. 같은 팔 안에서 고칠 수 있는 결함이라 `accept_if`에 수정문을 적었습니다.

## K1 (질문이 바뀜: 연속 배치에서 초기 상태 압축 → 전환 시 KV 재작성)

**1. 이전 기각 사유가 해소되었는가**
- 이전 사유: "KV3+fp32 from step 0 fits the same 16K peak… WIN and KILL both lead to 'fp32 state from the start'."
- 수정안은 단일 시퀀스 조건의 질문을 스스로 기각했습니다("원래 K1은 단일 시퀀스 피크 조건에서 기각한다"). 대신 연속 배치에서 재실행 비용을 0으로 둔 낙관적 수용량 상한을 첫 판정으로 세웠습니다("이 상한으로도 … 추가 수용할 수 없다면 그 구간에서 전환 경로를 폐기").
- 이제 결과마다 결정이 달라집니다. 상한이 0이면 경로를 폐기하고, 0보다 크면 방법 비교로 갑니다. 그래서 `cannot-fail` 사유는 해소되었습니다.
- 경쟁 방식도 넓어졌습니다. 상태만 복구, 단순 형변환, 전환 없이 압축 상태를 계속 쓰는 방식(LeapQuant·GGA+PW), 상시 FP32, PM-KVQ+FP32가 모두 들어갔고, 채택 조건에서 원인 주장도 뺐습니다. "더 싼 방식이 같은 WIN을 낸다"는 반례는 동시 하한 규칙으로 막혔습니다.

**2. 수정안이 새로 들인 것: StateTier 원문(2612.07603v2) 확인**
- 실행 중인 상태는 늘 정확합니다: "Each running request owns exactly one fp32 state". 압축하는 것은 쉬고 있는 사본뿐입니다(int8).
- 실행 중 정밀도를 바꾸거나 KV를 다시 쓰는 실험은 없습니다. 오늘 기록된 검색(1018, 1019, 1025)과도 맞습니다. 따라서 "초기에는 압축 상태로 실행하고 8K에서 승격한다"는 정책은 새롭습니다.
- 다만 StateTier는 "the slot reservation, not memory, caps concurrency"라고 씁니다. 실행 상태 압축이 동시 처리 수를 늘리지 못할 수 있다는 직접 증거이며, 수정안의 첫 판정이 바로 이 점을 묻습니다.

**3. 판정을 가르는 반대 사유**
- **(a) 수용량 상한이 0일 수 있음 — `created by this revision`.**
  - 수정 문구: "같은 실측 피크와 지연 한도"에서 "최대 배치 슬롯"을 고정한다.
  - 슬롯이 먼저 차면 상한은 0입니다(StateTier 인용 참조). 이 경우 채택 결정이 "전환 경로 폐기"로 뒤집힙니다.
  - 이것이 PARK의 근거입니다.
- **(b) 주 판정값인 처리량을 지금 도구로 잴 수 없음 — `created by this revision`.**
  - 수정 문구: "단위 시간당 정답으로 완료한 요청 수", 그리고 "이전 엔진의 3,500 tok/s … 계획값".
  - D-088·D-090에 따라 연구 측정은 vLLM fake quant로 합니다. fake quant에서는 압축 상태가 대역폭도 메모리도 줄이지 않습니다. 패킹 엔진에서도 PACE 상태는 아직 fake입니다(outcomes 100행: "PACE state still fake").
  - 압축 상태 실행, 전환, 재작성 경로를 가진 실제 커널이 없으면 처리량 WIN은 정의되지 않습니다. 이것은 (a)가 양수일 때만 다음 조건이 됩니다.
- **(c) 공동 재작성 팔의 사전 기대값은 낮음 — `present earlier, first raised now`.**
  - E-0082에서 KV로 제거할 수 있는 잔차는 약 0이었습니다. StateTier §3도 한 번만 반올림된 오차는 재귀가 수축시킨다고 씁니다.
  - 그래서 상태만 복구하는 팔이 이길 가능성이 높고, 이 경우 수정안의 결과표에 따라 상태 단독이 채택됩니다. 기대값이 낮다는 것은 기각 사유가 아니므로 결정을 가르지 않습니다.
- **Codex 반대 사유:**
  - 2×2의 반폭(784–1,255개 필요)은 2×2를 보조 실험으로 내리면서 주 판정에서 빠졌습니다.
  - "정답 종료와 미종료 감소가 섞임"은 정답 처리량을 주 판정으로 삼고 나머지를 따로 기록하는 방식으로 해소되었습니다.
- **다른 사유를 모두 고쳐도 남는 단 하나:** (a) 수용량 상한.

## K2 (수명 기준 보정 H 대 앞쪽 층 보호 P, GGA@5/6 G, 독립 축 배분 I, 균일 셀 U)

**1. 이전 기각 사유가 해소되었는가**
- "Stage A WIN is predicted by the short-context rival"과 "Stage A is undecidable": Stage A를 없애고 계획 중첩 검사(KILL-1: Spearman ≥0.8이면 폐기)로 바꿨습니다. 해소되었습니다.
- 새 예측은 날카롭습니다. 2611.38968은 4B에서 "the correlation with n1/2 is again absent"라고 보고합니다. 즉 짧은 문맥 민감도는 감쇠를 따르지 않습니다. H는 늦은 위치에서는 감쇠를 따른다고 예측하므로 짧은 문맥 설명과 예측이 갈립니다.
- "Stage B is selection among existing codecs": 이제 새 보정 기준(라벨 없는 A0 궤적, 늦은 위치의 발산)으로 만든 계획을 P·G·I·U와 같은 바이트에서 겨루는 방법 비교입니다. 부분적으로 해소되었습니다.
- D-005 위반: 벤치마크와 겹치지 않는 출처의 라벨 없는 자료로 바꿔 해소되었습니다.
- Codex의 `strawman-rival` 지적(앞쪽 층 보호 P)과 지나치게 강한 KILL: P를 팔로 넣고 KILL을 동등성 기준으로 바꿔 해소되었습니다.

**2. 수정안이 새로 들인 것**
- 감쇠 기반 배분 원리는 DAMP(2608.27513)가 이미 씁니다. 다만 약 9.9비트, 상태만 대상, 다른 모델이라 이 예산에서는 경쟁 자격이 없다는 판단에 동의합니다.
- StateTier의 같은 원문에 "fp16 running state 2.1-point loss"(9B), "bf16 state costs Qwen3.5-9B 11 points"가 있습니다. 아래 (a)에서 씁니다.

**3. 판정을 가르는 반대 사유**
- **(a) B_mid에서 G가 같은 바이트가 아니고, 가장 강한 균일 대안이 빠짐 — `present earlier, first raised now`.**
  - 근거 문구: "G: GGA@5/6+PW at KV3", "U and G: Reuse the E-0108 and E-0109 rows", 그리고 "P, G and I are measured at B_mid". 앞 두 문구와 셋째 문구가 서로 맞지 않습니다.
  - E-0109의 G 상태는 10.0–11.4 MB입니다. B_mid는 16K에서 약 125 MiB(K3S5 약 105와 KV3+fp32 144의 중간)이고, 상태 몫은 약 28 MiB, 즉 상태값당 약 18.7비트입니다.
  - 이 바이트에는 이미 균일 셀이 있습니다. KV3+FP16 상태(24 MiB, 121 MiB)입니다. StateTier에서 FP16 실행 상태의 손실은 2.1점입니다(9B). E-0100의 bf16 패배(.542 대 .780)는 fp16에 적용되지 않습니다.
  - 따라서 H가 보간선과 바이트가 적은 G를 이겨 WIN이 나와도, 보정이 필요 없는 KV3+FP16이 같거나 더 나을 수 있습니다. 그러면 출시할 레시피가 H에서 균일 FP16으로 뒤집힙니다.
- **(b) EOS 확률 변화는 맞지 않는 기준 — `created by this revision`.**
  - 근거 문구: "late-position divergence and the shift in end-of-sequence probability".
  - 내부 결과(outcomes 71행)에서 종료 점수는 상한 도달률 순위를 잘 맞추지 못했습니다(ρ .37/−.03/.41). 반면 전체 궤적의 teacher-forced dNLL은 .77/.89/.93이었고, "Termination failure = accumulated drift"로 정리되었습니다.
  - EOS 항이 계획을 바꾸면 H의 선택이 뒤집힐 수 있습니다.
- **(c) 계획 점수의 가산성 — `created by this revision`.**
  - 근거 문구: "Teacher-force … with one group … quantized"와 "NSGA2 … scored on the criterion".
  - 그룹 하나씩 잰 효과를 합쳐 계획을 매기면 D-008이 금지한 가산 추론입니다. 후보 계획마다 계획 전체를 적용한 채 teacher-forced로 재야 합니다.
- **(d) 감쇠만으로 정한 계획이 더 싼 대안일 수 있음 — `created by this revision`.**
  - 근거 문구: "The decay is readable from the gate parameters at no cost".
  - H의 계획이 감쇠 순위 계획과 같다면 보정은 아무것도 더하지 않습니다. 이 확인은 KILL-1 단계에서 GPU 없이 할 수 있습니다.
- **8–16K 문항 수와 불일치율:** 1단계에서 GPU 없이 계산하고, 결과별 처리(보충 또는 `dropped`)가 미리 정해져 있어 판정 조건이 아닙니다.
- **다른 사유를 모두 고쳐도 남는 단 하나:** (a) B_mid에서 같은 바이트의 균일 FP16 상태 대안.

**등급.** moderate입니다. 이기면 하이브리드 장기 생성에서 상태 비트 배분의 보정 기준이 짧은 문맥 기울기(GGA)에서 수명 기준으로 바뀝니다. 지면 이 모델에서 층별 공동 배분이 폐기됩니다. 단일 모델이고 기존 코덱 위의 배분이라 strong은 아닙니다.

```gate
gate:
- {id: "K1", verdict: PARK, class: moderate, pattern: "", parent: "", missing: "fact: zero-GPU optimistic admission upper bound (switch cost 0) for early GGA+PW running state vs always-fp32+KV3 and PM-KVQ+fp32 under the charter's (batch, seqlen) cap with fixed batch slots, from E-0108/E-0109 per-request lengths and codec bytes; cheapest measurement: byte replay on those length records (CPU); if no extra admitted request at any pressure -> REJECT, switch path retired, repair: settled; if extra admission -> build the packed running-state GGA+PW + switch/rewrite path (fake quant cannot measure throughput, D-088/D-090), then re-gate the throughput contest", searched: "2026-12-13 reused: searches.jsonl 1018 'GDN delayed state quantization active state switch...StateTier', 1019, 1025 'time-varying precision schedule recurrent state', 1029-1034; read arXiv:2612.07603v2 (StateTier) html", nearest: "arXiv:2612.07603v2: 'Each running request owns exactly one fp32 state'; resting copies int8; 'the slot reservation, not memory, caps concurrency'; no mid-run precision switch or KV rewrite; E-0082 done (KV-removable tail ~0 at GGA widths); E-0100 hold; E-0108/E-0109 running", shown: "exact running state + compressed resting copies gives up to 2.2x throughput with slots, not memory, binding; low-precision running state accumulates error (bf16 -11 pts on 9B)", open: "whether compressed-early / fp32-late running state (with or without KV rewrite) raises correct-request throughput >= 5% over always-fp32+KV3, PM-KVQ+fp32 and persistent compressed state at matched measured peak and latency", reason: "Revision removes cannot-fail: the zero-cost upper bound now decides retire vs run, and the rivals (state-only, cast, persistent compressed, always-fp32, PM-KVQ) block a cheaper recipe from passing as WIN. Blocking fact (created by this revision): StateTier finds slot reservation, not memory, caps concurrency, so the admission gain may be 0. Second condition (created by this revision): the throughput estimand needs real compressed-state kernels, which do not exist under D-088/D-090. The joint-rewrite arm's prior is low (E-0082; StateTier §3 one-shot error contracts); not decisive. Codex's 2x2 precision objection is moot (2x2 is secondary).", contribution: "Shows whether a length-scheduled running-state precision (compressed early, exact after 8K) beats exact-running serving at matched peak on a hybrid, and whether the upgrade must also rewrite the KV written so far.", repair: "", accept_if: ""}
- {id: "K2", verdict: REJECT, class: moderate, pattern: "strawman-rival", parent: "", missing: "", searched: "2026-12-13 reused: web(extended) 'per-layer mixed precision recurrent state and KV cache joint bit allocation hybrid Gated DeltaNet long generation reasoning 2026'; arXiv:2611.38968 §7.1-7.2 read; read arXiv:2612.07603v2 (fp16/bf16 running-state costs); DAMP 2608.27513 abstract (candidate's search)", nearest: "arXiv:2611.38968 §7.2 (4B layer 0 = 80% of summed single-layer effects; 'correlation with n1/2 is again absent'; mixed precision left to future work); arXiv:2610.15139 (learned allocation collapses to front layers); arXiv:2608.27513 DAMP (decay-aware, ~9.9 b, state only); arXiv:2612.07603v2 (fp16 running state -2.1 pts, bf16 -11 pts, 9B); E-0082, G-0165, E-0100 (bf16 state .542 vs fp32 .780), E-0109 (GGA@5/6 still -0.11/-0.12 ZebraLogic), outcomes l.71 (EOS stop score rho .37/-.03/.41 vs whole-trace dNLL .77-.93)", shown: "short-context state sensitivity is front-concentrated and not predicted by decay; front protection matches learned allocation at short context; more GGA bits (5/6) do not close the long-output gap; fp16 running state is far less lossy than bf16", open: "whether a late-position, label-free, decay-predicted plan departs from GGA's plan (Spearman < 0.6) and beats front protection, independent axes and the best equal-byte uniform cell at B_mid on held-out 8-16K items", reason: "Revision fixes Stage A (now a plan-overlap KILL with a prediction that contradicts the short-context account), D-005 and the strawman P. Decisive (present earlier, first raised now): arm G is reused from E-0109 at 10-11.4 MB state while B_mid needs ~28 MiB state, so G is not byte-matched; the uniform cell at B_mid is KV3+FP16 state (24 MiB; StateTier fp16 running state -2.1 pts), which the U/G definitions omit. H can win against interpolation and an under-budget G while uniform FP16 ties, reversing the recipe shipped. Also created by this revision: the EOS-shift term conflicts with outcomes l.71; single-group teacher forcing summed into a plan score is D-008 additivity; the decay-only plan is a zero-cost check against calibration. Codex's strawman, KILL and cost objections are met.", contribution: "If H wins: allocating hybrid state/KV bits for long generation should be calibrated on long-horizon, decay-driven sensitivity rather than short-context gradients (GGA) or front-layer protection, at matched bytes; if it loses: per-layer joint allocation is retired for Qwen3.5-4B in favour of one uniform cell per length.", repair: "G at B_mid = KV3 + FP16 running state measured on the same items; whole-plan teacher-forced dNLL as the only criterion; add the decay-rank plan to KILL-1", accept_if: "At B_mid, arm G is KV3 + FP16 running state (uniform, byte-matched within 1%), run on the same held-out items in place of the E-0109 reuse; E-0109 rows are used only at their own bytes. The criterion is whole-trace teacher-forced dNLL on the label-free A0 trajectories with the whole candidate plan applied (no EOS term, no sum of single-group effects). Stage 2 also reports the overlap with the zero-cost decay-rank plan: if Spearman >= 0.8 the decay-rank plan is the shipped recipe when H wins."}
```

```searches
searches:
- {query: "arXiv:2612.07603v2 StateTier full text: running vs resting state precision, mid-run switch, concurrency limit, fp16/bf16 running-state accuracy", where: "arxiv.org/html", purpose: "K1 revision comparator; K2 uniform FP16-state rival at B_mid", found: ["arXiv:2612.07603"], conclusion: "Running state always fp32, resting copies int8; no mid-run precision switch or KV rewrite; 'the slot reservation, not memory, caps concurrency'; fp16 running state -2.1 pts, bf16 -11 pts on Qwen3.5-9B MATH-500.", date: "2026-12-13"}
refs:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v2", verified: true, checked_at: "2026-12-13"}
papers:
- {id: "arXiv:2612.07603", passage: "'Each running request owns exactly one fp32 state'; 'every resting copy is an int8 checkpoint'; 'the slot reservation, not memory, caps concurrency'; 'a bf16 state costs Qwen3.5-9B 11 points'; fp16 running state 2.1-point loss", used_for: "K1 admission fact; K2 FP16 uniform rival"}
```

Sources:
- [StateTier (arXiv:2612.07603v2)](https://arxiv.org/html/2612.07603v2)
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/html/2611.38968)
