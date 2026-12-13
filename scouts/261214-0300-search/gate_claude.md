# K2 게이트 결과: REJECT, class incremental

후보는 K2 하나입니다. 공격 논거, 판정, 게이트 블록 순으로 적습니다.

## 1. 전제와 설계 반박

**적격 단위 정의가 결정을 측정하지 못합니다.** PoC는 두 경로를 비교할 수 있는 지점(fork)을 이렇게 정의합니다. 두 경로가 같은 출력 토큰, 위치, KV 그룹·형식, state 형식에 도달한 지점입니다. 여기에는 두 가지 문제가 있습니다.

- **표본이 null 쪽으로 기웁니다.** 샘플링 디코딩에서 per-item seed가 같아도 GGA+PW 창 안에서는 state 오차가 샘플 토큰을 바꿉니다. 토큰당 뒤집힘 확률을 p, 창 길이를 W라 하면 fork에 남을 확률은 약 (1−p)^W입니다. 그래서 남는 fork는 바로 "이력 차이가 출력을 바꾸지 않은" 경로들이고, 측정하려는 효과와 정반대 쪽으로 선택된 표본이 됩니다.
- **결정에 필요 없는 측정입니다.** 배포된 allocator는 자기 경로 하나와 자기 전이 기록만 봅니다. "직전 codec 전이를 조건으로 쓰는가"를 판정하는 데 토큰 충돌은 필요 없습니다. 이력을 쓰는 탐색과 현재 형식(Markov)만 보는 탐색을 잠근 레시피로 직접 맞붙이면 됩니다.
- 규칙상 설계 결함은 PARK가 아니라 REJECT+repair입니다.

**헤드룸 근거가 기록과 반대 방향입니다.**

- E-0111 cross-fit per-item oracle({PK, LS, LSP, K3S5, K2})은 PK 대비 −0.002 [−0.012, +0.010]입니다(HISTORY:285).
- 후보가 상정한 "압축 후 FP32 복원" 경로는 LS→PK 순서의 전체 스케줄입니다. E-0111에서 이 조합 스케줄은 55.3%로 PK 60.3%보다 5.0pp 낮았습니다.
- KV는 길이에 따라 단조 증가하므로 hard cap의 가용 영역은 시간이 갈수록 줄어듭니다. 따라서 state를 다시 넓히려면 KV를 강등해야 합니다. 그런데 "FP32 state + 단계적 KV 강등"이 바로 PK입니다.

**정밀도 계산.** 후보의 계획대로 1,200 cluster, 대비 8개면 반폭이 약 2.8pp입니다. 그러면 WIN(하한 > +3pp)에 필요한 실제 효과는 약 5.8pp 이상입니다. 이 효과는 복원 전이에 도달한 요청에서만 생기므로 `fork 도달률 × fork당 차이 ≥ 5.8pp`여야 합니다. 도달률이 10%라면 fork당 58pp가 필요한데, 이는 비현실적입니다.

## 2. 가치 반박

- **이름 붙인 결정이 탐색 내부의 노브입니다.** 결정은 "탐색이 경로를 현재 할당으로 병합할지"입니다. 이는 아직 존재하지 않는 우리 스케줄 탐색의 상태 정의이고, CHARTER D1에는 여전히 "missing: the method"로 남아 있습니다. frontier의 HybridQuant, GGA+PW, PM-KVQ는 정적이거나 고정된 단계형이라 이런 병합을 하지 않습니다.
- **"손실 state 반올림은 경로 의존적"이라는 사실은 이미 알려져 있습니다.**
  - HISTORY:303: "compressed → fp32 cannot restore lost precision".
  - StateTier §3.1: running state와 저장 사본의 구분.
  - ReplaySSM(2026-10): Qwen3.5-4B 128K에서 공유 저정밀 checkpoint의 KL은 0.136이고, FP32 재귀를 쓰면 0.0038입니다.
- 이기면 "allocator가 전이 이력을 조건으로 쓰면 +3pp"가 되는데, 이는 주요 학회에서 incremental로 볼 결과입니다. 지면 탐색 내부의 옵션 하나만 폐기됩니다.

```gate
gate:
- {id: "K2", verdict: REJECT, class: incremental, pattern: "knob", parent: "", missing: "", searched: "2026-12-14 web: 'history-dependent precision schedule recurrent state KV cache hybrid decode path dependence quantization 2026'; reused searches.jsonl 2026-12-14 'StateTier running-state versus checkpoint compression' (codex), 2026-12-13 'time-varying precision schedule recurrent state KV hybrid' (claude), 2026-12-13 StateCake/dynalloc", nearest: "StateTier arXiv:2612.07603 §3.1 (run exact, rest compressed); ReplaySSM (NVIDIA, 2026-10: high-precision recurrence + low-precision read copy, Qwen3.5-4B 128K KL 0.136 -> 0.0038); StateCake arXiv:2612.14411 (branch storage only); internal E-0111 (running, locked over open reviews): PK .603 / LS .607 / combined .553, cross-fit oracle -0.002 [-0.012,+0.010] vs PK; E-0118 p3 running", shown: "lossy recurrent rounding is path-dependent and widening does not restore it (HISTORY:303, StateTier, ReplaySSM); per-item choice among existing whole recipes has no headroom over PK at 144.83 MB (E-0111 oracle); the compress-then-widen schedule order loses 5.0 pp to PK (E-0111)", open: "whether a schedule search that conditions on its own codec-transition log beats the same search over current formats only and beats PK/LS/PM-KVQ/GGA+PW at matched peak — no one has tested it, but the candidate's design does not test it either", reason: "(1) Design: eligible units = native forks with identical tokens/position/formats. Under sampled decoding a GGA+PW window flips sampled tokens, so the surviving forks are selected for histories that did not change outputs (biased toward null), and a deployed allocator never sees two paths: the decision (condition the policy on its own transition log or not) needs no collision. The PoC measures neither the decision nor its feasibility. (2) Headroom: WIN needs LB > +3 pp with the candidate's own ~2.8 pp half-width (true effect >= ~5.8 pp), produced only on requests that reach a widen-back transition: coverage x per-fork swing >= 5.8 pp. The records point the other way: E-0111 recipe oracle -0.002 vs PK; the widen-back path class (LS then PK) scored 55.3 vs 60.3; monotone KV growth makes widening possible only by KV demotion, i.e. PK's regime. (3) Value: the named decision is the state abstraction of a schedule search that does not exist yet (D1 'missing: the method'); no frontier method merges paths, so a loss retires only an internal option and a win reads as a search-design knob.", contribution: "If it wins: 'a joint KV x state schedule search should condition on codec-transition history because recurrent rounding is path-dependent' — the path dependence is already known; the +3 pp is a design detail of our own search, which reviewers would call incremental.", repair: "Recast as the D1 method contest: a locked joint KV x state schedule search (any state definition) vs PK, LS, eligible SPK, faithful PM-KVQ and GGA+PW at 144.83 and 150 MB, matched measured peak, with 'history-conditioned vs current-format-only' as a secondary ablation, not the WIN. Drop the identical-token fork as the eligibility unit. Before any build (D-009), show on non-verdict rollouts a retrospective upper bound for transition-conditioned selection inside the legal library that beats PK by >= 6 pp, to overturn the E-0111 oracle (-0.002) and the combined-schedule loss (-5.0 pp).", accept_if: "", design: ""}
```

```searches
searches:
- {query: "history-dependent precision schedule recurrent state KV cache hybrid model decode path dependence quantization 2026", where: "web / arXiv / NVIDIA blog", hits: ["arXiv:2611.01864 Quantizing Recurrent Language Models Is Easier Than You Think", "ReplaySSM (NVIDIA developer blog, 2026-10)", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization", "arXiv:2603.08727 ARKV"], open: "no named history-conditioned (non-Markov) joint KV x state precision schedule; ReplaySSM uses fixed precisions, with no mid-decode switching"}
```

Sources:
- [ReplaySSM: Rethinking State Storage for Faster Hybrid Model Decoding (NVIDIA)](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
- [Quantizing Recurrent Language Models Is Easier Than You Think](https://arxiv.org/pdf/2611.01864)
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/pdf/2611.38968)
- [ARKV](https://arxiv.org/html/2603.08727v1)
- [HyQuant](https://arxiv.org/pdf/2608.27875)
