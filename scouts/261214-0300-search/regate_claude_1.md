# K2 재게이트: REJECT 유지, 가치 등급은 incremental에서 moderate로 올림

이번 라운드는 후보 문구 변경 없이 Codex 게이트의 가치 판정(PARK strong)에 직접 답하는 라운드입니다. 새로 추가된 구성요소가 없어 웹 검색은 하지 않았습니다. 첫 게이트에서 연 기록과 검색을 그대로 썼습니다.

## 1. 가치 판정 충돌: Codex strong, 이전 판정 incremental

**Codex가 내세운 결정**은 이렇습니다. "같은 현재 배분에 도달한 실제 생성 경로를 합치는 탐색이 장문 정확도를 잃는 조건을 밝히고, 유효한 패배에서는 … 이력 추적을 생략해 탐색 비용을 다른 선택에 쓸 수 있다."

**제가 앞서 내세운 근거**는 둘이었습니다.

- "the named decision is the state abstraction of a schedule search that does not exist yet": 아직 없는 탐색의 내부 설계라는 주장.
- "the path dependence is already known": 경로 의존성은 이미 알려져 있다는 주장.

**이 근거들을 이 후보의 단위·비교군·비용·결과에 맞춰 다시 따져 봤습니다.**

- **앞으로 만들 방법도 결정입니다.** PROMPT 규칙상 "a prospective method … is a decision"입니다. 따라서 "아직 없는 탐색"이라는 이유는 가치 거부 사유가 될 수 없습니다.
- **중복이라는 증거가 없습니다.** HISTORY:303, StateTier §3.1, ReplaySSM이 보여 준 것은 "넓혀도 잃은 정밀도는 돌아오지 않는다"는 사실까지입니다. 그 사실이 다음 KV·state 배분의 가치를 바꿔 MATH 16K 정확도를 3pp 움직이는지는 어느 출처도 답하지 않습니다.
- **E-0111 기록도 이 질문의 단위가 아닙니다.** oracle −0.002와 결합 스케줄 −5.0pp는 전체 레시피 단위의 결과입니다. 경로 중간에 이력별로 이어갈 선택을 다르게 하는 이득을 정하지 못합니다.
- 결론: 중복도, "어느 결과도 결정을 바꾸지 않음"도 보이지 못했습니다. 규칙대로 **class를 moderate로 올립니다(value cleared).** strong까지는 아닙니다. 이기면 hybrid 스케줄 탐색이 이력을 상태에 포함해야 하는지가 정해지지만, 한 모델·두 상한에서의 탐색 설계 결정에 그칩니다.

## 2. 판정을 정하는 설계 반론

**막는 단일 반론: Codex PARK의 상한 논리가 성립하지 않습니다.** (present earlier, first raised now)

Codex의 근거는 "일치하지 않는 요청에서 행동이 같으면 전체 이득은 일치율을 넘을 수 없다"입니다. 그런데 후보 가설은 이렇게 말합니다. "It conditions the compiled choice on the preceding codec transition, recorded during decoding."

- 이력 조건부 정책은 그 전이를 겪은 **모든** 요청에서 다르게 행동합니다. 토큰까지 일치한 요청에서만이 아닙니다. 따라서 "불일치 요청에서는 행동이 같다"는 전제가 깨지고, 토큰 일치율은 전체 이득의 상한이 되지 못합니다.
- 실제 탐색이 경로를 합치는 기준도 (위치, 현재 형식, 상한)입니다. 그 기준으로는 rollout마다 토큰이 달라도 경로가 합쳐집니다.
- **뒤집히는 결정:** 0/200(상한 1.49%)이 나오면 Codex 규칙은 "이 경로 분리를 중단"합니다. 하지만 같은 형식에 도달한 서로 다른 토큰 경로에서 이력별 선택이 이길 수 있으므로, 이 중단은 근거 없는 폐기입니다.
- 첫 게이트에서 이미 노출된 지점입니다: "a deployed allocator never sees two paths: the decision … needs no collision."

**선별 편향.** (still open) 토큰까지 일치한 fork는 "이력 차이가 출력을 바꾸지 않은" 경로로 선별된 표본입니다. 그래서 fork당 회복 이득 추정도 null 쪽으로 기웁니다. 위 반론과 같은 수리로 해결됩니다.

**해소되어 판정을 정하지 않는 것들.**

- 최종 판정은 원래 프롬프트에서 시작한 전체 패널, 같은 예산의 공유 탐색, full-schedule 탐색과의 비교입니다. 따라서 이력을 보지 않는 rival이 WIN을 차지할 수 있다는 문제는 비교군으로 막혀 있습니다.
- E-0111 헤드룸 근거는 다른 단위의 결과라서 판정 사유에서 뺍니다(evidence standard).

**판정: REJECT + repair.** 선별 규칙이 틀린 것은 PARK가 아니라 설계 결함입니다. 다만 질문 자체는 통과했고 남은 반론은 모두 시험 설계에 관한 것이므로 `design`을 채웁니다.

```gate
gate:
- {id: "K2", verdict: REJECT, class: moderate, pattern: "", parent: "", missing: "", searched: "2026-12-14 reuse (this conversation): web 'history-dependent precision schedule recurrent state KV cache hybrid decode path dependence quantization 2026' (ReplaySSM, 2611.01864, 2611.38968, ARKV); searches.jsonl 2026-12-14 'StateTier running-state versus checkpoint compression'; 2026-12-13 'time-varying precision schedule recurrent state KV hybrid'; Codex re-gate 1: StateCake §6.4, Stage-Replay §4. No new component in this revision, so no new search.", nearest: "arXiv:2612.07603v2 §§3.1, 5.2; ReplaySSM (NVIDIA 2026-10, fixed precisions, no mid-decode switching); arXiv:2612.14411 §6.4 (branch storage, no allocation policy); internal E-0111 running (recipe-level oracle -0.002, combined -5.0 pp), E-0118 p3 running", shown: "Widening does not restore lost state precision (HISTORY:303, StateTier, ReplaySSM). No source tests whether that history changes the value of the next KV x state allocation on MATH 16K at 144.83 / 150 MB. E-0111 rows are recipe-level and cannot settle continuation-level gain.", open: "whether a schedule search that conditions its continuation on its own codec-transition log beats the same search merged on (position, formats, cap), PK, LS, SPK and faithful PM-KVQ / GGA+PW by > 3 pp at matched measured peak", reason: "Value split answered: Codex's decision (whether the search should merge paths by current allocation) is a prospective method decision. I cannot show it is settled (path dependence is known, its allocation value on these units is not) or that neither outcome changes it, so class becomes moderate. Blocking objection (present earlier, first raised now): the PARK screen counts token-identical collisions and assumes 'actions are the same outside matched paths' as an upper bound. But the hypothesis's own clause 'conditions the compiled choice on the preceding codec transition, recorded during decoding' changes actions on every request that made the transition, and the search merges on (position, formats, cap), not on tokens. So token coverage does not bound the gain, and a 0/200 result would retire the history split without evidence (the decision it reverses). Still open: token-identical forks are selected for histories that left outputs unchanged, so the per-fork recoverable gain is biased toward null. The WIN rule and comparator set are adequate; the E-0111 headroom argument is withdrawn as deciding (different units).", contribution: "Shows whether a joint KV x recurrent-state schedule search on a hybrid must carry codec-transition history in its search state, or can merge by current formats, at hard per-sequence caps on long-output reasoning.", repair: "Redefine the eligible unit and the screen at the search's merge key: on non-verdict rollouts at 144.83 MB, find every request that passes a state widen-back (or any state-codec) transition. Compute the D-009 retrospective upper bound: best history-conditioned continuation per transition class minus the best single continuation shared across classes at the same (position, formats, cap), within the same legal library and rollout budget, scored end-to-end with finalize87. Stop if that bound's one-sided 95% upper limit is below +3 pp end-to-end; proceed to the locked contest otherwise. Keep token-identical native forks only as the secondary mechanism read, with the KV-transplant control.", accept_if: "", design: "decision: whether a joint KV x recurrent-state schedule search on Qwen3.5-4B W4 must condition on codec-transition history or can merge paths by (position, current KV/state formats, cap); rival: the same search merged on current formats, with equal non-verdict rollout budget and continuation library including a third shared continuation, plus PK, LS, eligible SPK, best static cell, faithful PM-KVQ and GGA+PW; estimand: per cap, paired item-clustered difference in end-to-end MATH correct rate within 16,384 tokens (finalize87, capped = 0), history-conditioned search minus the strongest eligible comparator, on fresh held-out clusters, with simultaneous one-sided 95% bounds; contrast: 144.83 MB first, then 150 MB, every arm under the hard cap at every step with physical peak within 1% (packed engine), preceded by the merge-key retrospective upper bound on non-verdict rollouts as the go/no-go."}
```

```searches
searches: []
refs: []
papers: []
```
