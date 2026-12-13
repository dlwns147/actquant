## Re-gate 결과

| 후보 | 판정 | 가치 | 결정적 이유 |
|---|---|---|---|
| K1 | **PARK** | strong | 공동 점수의 필요성을 직접 검증하는 비교가 성립한다. 실제 실행 가능한 조치의 불일치율과 비용은 아직 측정되지 않았다. |
| K2 | **REJECT** | moderate | 미래 출력 길이를 아는 선택기의 승리만으로 온라인 정책의 채택을 결정할 수 없다. |

### K1

**이전 반론은 설계상 해결됐다.**

- 이전 지적은 “if one action changes only q and the other only K, each action has one zero perturbation”이었다. 수정안의 “두 후보 조치가 모두 상태와 키를 함께 내리도록”과 “변환 직전의 현재 디코딩 가능 코드”가 이를 해결한다. 개별 손실 합이 같아도 오차의 부호와 발생 위치에 따라 공동 손실 순위가 달라질 수 있다.
- 다른 게이트의 “WIN can occur under the strongest rival”도 수정됐다. “두 대조 모두에 대해 동시 신뢰구간 하한이 +2%p 이상”이라는 조건에서는 같은 배치 형식만으로 얻은 개선이 WIN을 만들 수 없다.
- E-0096의 약 0.0004 nats와 [HybridQuant §7.1](https://arxiv.org/html/2611.38968v1)의 0.003 nats는 불리한 선행 증거다. 그러나 전역 평균 교차 효과가 작다는 사실에서 조건부 조치 순위가 동일하다는 결론은 나오지 않는다. 서로 다른 접두사에서 반대 부호의 교차 효과가 상쇄될 수 있다. E-0075와 E-0097도 이번 동시 하향 조치의 비교를 수행하지 않았다. 따라서 가치에 대한 반론은 기각한다.
- [CLADO §4](https://arxiv.org/pdf/2307.05657)는 이미 쌍별 양자화 효과를 이용한 배분을 제시했다. 이번 기여는 실행 중 활성 상태와 저장된 키를 동시에 변경하는 결정이다. [ReadKV](https://arxiv.org/html/2610.11245v1)의 저장 정밀도와 읽기 정밀도 구분도 수정안이 올바르게 반영했다.

**남은 결정적 반론 — still open.** 실행 가능한 조치에서 실제로 얼마나 자주 두 정책이 달라지는가?

192문항에서 불일치가 없을 때 단측 95% 상한은 \(1-0.05^{1/192}=1.55\%\)다. 동일한 난수와 실행 이력을 보장한다면 이 종료 기준은 타당하다. 반면 불일치가 몇 건 관측됐다는 사실만으로 최종 비교의 실행 가능성이 확보되지는 않는다.

| 검정 조건 | 재계산 |
|---|---:|
| 두 대조 동시 구간에서 반폭 2%p에 필요한 공통 짝차 분산 | ≤0.174 |
| 분산 0.20일 때 반폭 | 2.15%p |
| 해당 반폭에서 WIN에 필요한 관측 개선 | ≥4.15%p |
| 최종 생성 비용 가정 | 51.5 GPU-h |
| 검색 프리필 비용 가정 | 5.2 GPU-h |
| 나머지 전체 비용 한도 | 약 7.3 GPU-h |

검색 360쌍에서 손실이 0건이면 36개 비교를 보정한 상한 1.81%도 맞다. 다만 실제 검색 손실, packed 처리율, 신규 문항 수는 확인되지 않았다. 수정안이 제안한 저비용 측정으로 진행 여부를 결정할 수 있으므로 PARK가 적절하다.

### K2

**이전 반론은 일부 해결됐고, 질문 자체가 달라졌다.**

이전 지적 “A is the wrong MATH incumbent at both 60 and 80 MB”에 대해 수정안은 “K3S5 (static, E-0108 front on MATH at 60-150 MB)”를 포함했다. 상태를 고정하던 문제도 “at the moment the cap binds”라는 개입으로 바꿨다. BF16 창과 프롬프트 비용을 명시하고, 장문 입력에 대한 주장을 철회한 것도 타당하다.

새 질문에는 가치가 있다. [Fuel Gauge §§5.1, 6.4](https://arxiv.org/html/2603.10335v1)는 Qwen3VL-2B MathVision-m에서 길이 예측으로 메모리 할당 빈도를 9.8배 줄였다. [ReasonAlloc](https://arxiv.org/html/2606.11164v1)은 추론 모델의 층별 KV 수요에 따라 예산을 배분한다. 어느 결과도 하이브리드의 상태 정밀도와 KV 보존 사이에서 남은 생성 길이를 이용한 선택이 정답률을 개선하는지 결정하지 않는다.

**결정적 반론 — created by this revision.** “WIN (selector oracle = retrospective upper bound)”와 “Then build HP … and ship the horizon-priced policy” 사이에 검증되지 않은 추론이 있다.

다음은 가능한 반례다. 수치는 설명용이다.

| A0 길이 | LS | EV |
|---|---:|---:|
| 짧은 절반 | 80% | 70% |
| 긴 절반 | 60% | 70% |
| 전체 | 70% | 70% |

사후 선택기는 75%로 5%p 이긴다. 그러나 cap 도달 시점까지 관측 가능한 정보에서 두 집단을 구분할 수 없다면 온라인 선택기의 기대 정확도는 70%다. 교차검증을 해도 미래 길이 정보의 가용성은 달라지지 않는다. 이 반례 하나만으로도 채택 결정이 뒤집힌다.

**다른 반론도 남는다.**

- **Still open.** “BreadthKV with GGA+PW state”는 rival에 있으나 등록된 다섯 선택지에는 없다. 기존 게이트가 요청한 동일 eviction 조건의 LS/PK 비교도 명시되지 않았다. 이들 정책이 선택기를 이기면 배포 결정이 달라진다.
- **Created by this revision.** “arm chosen on 2 seeds, scored on the held-out seed”는 두 단계 모두의 “1 seed”와 양립하지 않는다. 현재 등록한 추정량을 계산할 수 없다.
- **Created by this revision.** “Retire horizon-conditioned binding-action choice”는 네 개 A0 분위수 선택기의 실패에서 도출할 수 없다. 특히 같은 분위수 내부에서도 현재 접두사에 따라 최선의 행동이 달라질 수 있다.
- **Still open.** E-0115의 분산은 이 비교의 분산을 제공하지 않는다. 271개 독립 문항에서 SE 1.5%p를 얻으려면 짝차 분산이 0.061 이하여야 한다. 세 상한의 양측 95% 동시 구간에서 3%p 반폭을 얻으려면 약 0.043 이하여야 한다. 905 tok/s/GPU는 앞선 설계에서 산출한 필요 처리율이며 실측값이 아니다. 결정 단계의 ZebraLogic과 모든 적격 정책의 비용도 미확정이다.

새 질문은 실제 온라인 선택기를 평가해야 유지된다. 이는 같은 실행 결과의 판정 규칙만 고쳐서는 해결되지 않으므로 `accept_if`를 비운다.

```gate
gate:
- id: "K1"
  verdict: PARK
  class: strong
  pattern: ""
  parent: ""
  missing: "Still open. Whether jointly demoting state heads and key blocks produces enough feasible action disagreements at affordable measured cost. Run the proposed packed-slot check, 96-prefix replay and 192-item paired decision screen. Zero disagreements gives a 1.55% one-sided upper bound and retires this implementation. Advance only if attainable action disagreement, paired precision, eligible IDs and measured complete cost support the decisive contest within 64 GPU-h."
  searched: "2026-12-13. Reused searches 1011, 1012, 1082, 1085, 1088 on hybrid query construction, joint query-key perturbations and recurrent-state/KV allocation. Reused search 459 on mixed-precision optimization and map 57 on ReadKV. Revision extension: hybrid recurrent state KV simultaneous pairwise interaction precision allocation CLADO online demotion. Checked E-0069, E-0075, E-0096 and E-0097 records and the previously inspected graveyard, claims and outcomes."
  nearest: "arXiv:2611.38968 §7.1 and Appendix B; arXiv:2610.19605 Eq.4 and separable approximation; arXiv:2307.05657 §4 cross-layer sensitivities; arXiv:2610.11245 stored versus fetched precision. E-0075 done, E-0082 done / C-0154 parked, E-0096 audited hold, E-0097 audited kill / G-0171, G-0170 killed, E-0111 closed kill with audit pass."
  shown: "HybridQuant reports +.003 nats at 4B KV4/S6. E-0096 p5 gives approximately +.0004 nats for KIVI4 x PACE48. E-0075 and E-0097 provide negative evidence on elaborate sensitivity scores. CLADO already models pairwise weight-quantization interactions offline. None establishes equality of conditional head/page demotion rankings or generated accuracy on the revised common action set. E-0111 rules against selecting among its five existing policies at 144.83 MB."
  open: "Does online joint scoring of simultaneous state-head and key-page demotions beat both the identical-action separable policy and the strongest eligible independently selected policy by a simultaneous lower bound of two macro accuracy points across six caps, while preserving retrieval and measured runtime cost?"
  reason: "The earlier objection that each action has one zero perturbation is resolved by '두 후보 조치가 모두 상태와 키를 함께 내리도록'. The other gate's placement-only rival is excluded by '두 대조 모두에 대해 동시 신뢰구간 하한이 +2%p 이상'. Near-zero aggregate excess does not imply identical conditional rankings. The 96-prefix replay now tests the relevant contrasts without claiming accuracy precision. The single remaining blocker is measured feasibility. At the proposed sample sizes, simultaneous two-point half-width requires common variance <=.174. Variance .20 gives 2.15 points and requires an observed gain of approximately 4.15 points for WIN. Projected final generation and retrieval prefill consume 56.7 GPU-h, leaving 7.3 GPU-h for outstanding charges. Actual packed throughput, eligibility, disagreements and retrieval losses are missing in packet."
  contribution: "A win would establish that conditional joint read-error pricing improves online hybrid memory allocation beyond equally expressive separable placement and established policies. A precise loss retires this scoring rule on the tested codec and cap family."
  repair: "Complete the registered inexpensive feasibility screen. Preserve the same-action separable contrast, charge every eligible comparator and selection stage, and verify that measured disagreement, uncertainty and cost support the revised lower-bound decision."
  accept_if: ""
  design: ""
- id: "K2"
  verdict: REJECT
  class: moderate
  pattern: "strawman-rival; cannot-fail"
  parent: ""
  missing: ""
  searched: "2026-12-13. Reused searches 1064, 1067, 1075, 1077 and 1090 on hybrid eviction, future KV usage and memory-bounded reasoning. Revision extension: hybrid recurrent state KV remaining length decode horizon eviction choice, ReasonAlloc lifetime output prediction, Fuel Gauge KV allocation and remaining-lifetime prediction. Reused E-0100, E-0108, E-0110, E-0111, E-0113, E-0115 and E-0116, with E-0069 and HISTORY remaining-horizon records."
  nearest: "arXiv:2603.10335 §§4.3, 5.1, 6.4 and Table 3; arXiv:2606.11164 normalized layer-wise KV demand and efficiency evaluation; arXiv:2610.05685 §3 and Table 2. E-0100 audited hold, E-0108 running, E-0110 running, E-0111 closed kill with audit pass, C-0165 / E-0116 provisional."
  shown: "Fuel Gauge reduces allocation frequency 9.8-fold on Qwen3VL-2B MathVision-m against incremental HF allocation. ReasonAlloc allocates KV by architecture-dependent layer demand. BreadthKV establishes a dense precision-count trade. E-0111 finds essentially no A0-length selector headroom at 144.83 MB. These leave the low-cap hybrid binding-time decision open. The revision correctly restores K3S5 as the MATH incumbent."
  open: "Can information observable when the cap binds predict a useful remaining horizon and improve the actual binding action over the best eligible fixed policy at 60, 80 and 100 MB?"
  reason: "Created by this revision and independently decisive: 'WIN (selector oracle = retrospective upper bound)' followed by 'Then build HP ... and ship' permits an unavailable-information win. Equal-sized short/long groups with LS .80/.60 and EV .70/.70 give the retrospective selector .75 versus .70 for either fixed policy. If observable prefixes cannot distinguish the groups, every online selector remains at .70. Cross-fitting does not remove future-length information. Still open: BreadthKV with compressed state is named but omitted from the estimand, and equivalent eviction-enabled LS/PK comparisons remain unspecified. Created by this revision: 'arm chosen on 2 seeds, scored on the held-out seed' cannot be computed from either registered one-seed stage. A negative quartile result cannot retire all observable horizon policies. Still open: 271 items require paired variance <=.061 for 1.5-point SE or approximately .043 for a three-point two-sided simultaneous half-width across three caps. Low-cap variance and complete measured runtime are missing in packet. The 905 tok/s/GPU figure is a derived requirement from the former design."
  contribution: "A successful observable horizon policy would justify pricing future recurrent updates when choosing between state compression, KV demotion and eviction. A precise loss would retire that specified predictor and policy on the tested cap family."
  repair: "Make the deployable selector using only information available at binding the decisive arm. Retain the A0-length selector as a diagnostic. Compare against all eligible single policies including calibrated eviction with compressed state, using an executable item-level selection and evaluation split, simultaneous cap inference and measured complete costs. Limit retirement to the actual observable policy tested. This changes the registered contrast and requires new policy execution."
  accept_if: ""
  design: ""
```

```searches
searches:
- date: "2026-12-13"
  query: "hybrid recurrent state KV remaining length decode horizon eviction choice ReasonAlloc lifetime output prediction; Fuel Gauge KV cache reasoning length forecast allocation"
  where: "Web and arXiv full text"
  found: ["arXiv:2603.10335 Fuel Gauge", "arXiv:2606.11164 ReasonAlloc"]
  conclusion: "Length prediction and architecture-dependent KV allocation have published implementations. Neither establishes the value of an observable horizon selector among recurrent compression, KV bit reductions and eviction under a common hybrid cap."
refs:
- id: "arXiv:2603.10335"
  title: "Fuel Gauge: Estimating Chain-of-Thought Length Ahead of Time in Large Multimodal Models"
  url: "https://arxiv.org/html/2603.10335v1"
  verified: true
  checked_at: "2026-12-13"
papers:
- id: "arXiv:2603.10335"
  title: "Fuel Gauge: Estimating Chain-of-Thought Length Ahead of Time in Large Multimodal Models"
  date: "2026-03"
  result: "§6.4 and Table 3 report 9.8-fold fewer memory allocations for Qwen3VL-2B on MathVision-m relative to incremental HF allocation."
  assumption: "Internal model signals predict future reasoning length sufficiently well to reserve KV capacity in advance."
  endpoint: "Length prediction and number of KV allocation operations."
  open: "Whether observable remaining-length estimates improve generated-answer accuracy when allocating a fixed per-sequence budget jointly between recurrent-state precision and attention-KV retention."
```