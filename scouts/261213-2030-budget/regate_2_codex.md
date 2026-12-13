**K2 — REJECT · strong · 설계 단계 이관**

이번 라운드는 후보 내용이 그대로이고 설계 단계 이관 규칙이 추가됐습니다. 연구 질문의 가치는 인정합니다. 남은 반론은 모두 실험 설계에 관한 것이므로 `design`을 채웠습니다.

### 이전 반론 재판정

| 이전 반론 | 수정안의 대응 문구 | 판정 |
|---|---|---|
| 상태 정밀도 혼입 | “all main arms use fp32 state” | 해결 |
| BreadthKV식 중간점 부재 | “Curve arms (1 seed): b∈{16,4,3,2}” | 해결 |
| GateSight까지 과도하게 폐기 | “It does not cover state-signal scorers such as GateSight” | 해결 |
| 프롬프트·버퍼·작업 공간 누락 | “the budget deducts the bf16 window, the 128-step eviction buffer, the score workspace and the prompt” | 회계 원칙 해결. 실제 용량은 검증 대상 |
| 주 비교가 보존량과 정밀도의 방향을 판정하지 못함 | “only the arm picked by calibration enters WIN” | **still open** |
| PK 단독 행에서 대응 반폭 산출 | “From the E-0111 PK per-unit rows compute the paired half-width” | **still open** |
| 시험하지 않은 작동점까지 폐기 | “with calibrated bits” | 보정된 레시피로 폐기 범위를 엄격히 제한하면 해결 |

K1의 상대 로짓 반례와 독립 측정의 의사결정 가치 문제는 이전 라운드에서 처리됐습니다. 이번 후보에는 독립적인 상태 이식 시험이 없습니다.

### Claude의 DISAGREE에 대한 판단

**이전 `accept_if`에서 모든 저정밀 비교군보다 각각 3%p 이상 앞서도록 요구한 부분은 철회합니다.** 그 조건은 원래의 배포 결정에 추가적인 승리 요건을 부과합니다. 다중 비교로 정밀도가 낮아지는 지적도 타당합니다.

다만 두 게이트 사이에 남은 차이는 실제로 어떤 결론을 허용하느냐입니다.

| 가상 결과 | 정답률 |
|---|---:|
| PK | 73.6% |
| 보정된 SnapKV-D 2비트 | 78.0% |
| SnapKV-D 3비트 | 74.0% |
| SnapKV-D 4비트 | 70.0% |
| SnapKV-D 16비트 | 59.0% |

이 경우 저비트로 대부분의 토큰을 유지하면서 초과분만 퇴출하는 정책을 선택하는 것은 합리적입니다. Claude가 지적한 배포 결정은 성립합니다. 그러나 이 결과에서 고정밀 소수 보존의 우위나 하이브리드 순환 상태의 대체 효과를 도출하면 잘못된 방향으로 후속 연구에 투자하게 됩니다.

[​​BreadthKV §3 및 §5.1–5.2](https://arxiv.org/html/2610.05685v1)도 보정된 혼합 방법과 순수 퇴출을 비교했으며 최적 비트 폭이 모델 및 예산에 따라 달라짐을 보고했습니다. 따라서 보정된 혼합 방법 자체가 PK를 이기는 관측은 이 논문과 양립합니다.

**단독으로도 채택을 막는 반론은 배포 레시피의 승리와 보존량·정밀도 배정 방향의 승리를 동일한 사건으로 처리하는 것입니다.** 이 문제는 사전등록에서 두 결론의 판정 조건을 분리하면 해결할 수 있습니다.

### 정밀도와 비용

- **still open** — PK 단독 결과에서는 신규 군과의 공분산을 알 수 없습니다. 1,086문항 전체를 유지하고 예정된 Stage 1 이후 실제 대응차로 반폭을 계산해야 합니다. 단일 대비의 3%p 반폭에는 문항별 대응차 표준편차 약 0.504 이하가 필요합니다.
- 이전의 ±1.72–2.97%p는 불일치율 25%를 가정한 투영치입니다. 실제 대응 자료는 **missing in packet**입니다. 이 수치로 KILL이 거의 불가능하다고 단정할 근거도 없습니다.
- 3,000 tok/s 가정에서 보정과 조건부 상태군을 포함한 명시된 생성량은 약 22.5 GPU-h입니다. 하드캡을 넘는다는 증거는 없습니다.
- ZebraLogic과 장입력 검증은 실제 채택 조건으로 유지합니다. 이번 주 비교의 모집단은 E-0111의 전체 1,086문항입니다.

기존 [GateSight 표 3](https://arxiv.org/html/2610.14754v2), BreadthKV 및 E-0111에서는 이 모델·상태·예산·평가 단위의 결정이 내려지지 않았습니다. 신규 구성이나 비교군이 추가되지 않아 이번 라운드에서는 이전 문헌 검색을 재사용했습니다.

```gate
gate:
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 재사용: searches.jsonl 1054 'arxiv R-KV 2505.24133 LazyEviction 2506.15969 Random Attention 2609.03430 long reasoning cache eviction KV output accuracy', 1066 'R-KV redundancy-aware KV eviction reasoning hybrid Qwen3.5 Gated DeltaNet decode eviction long chain-of-thought', 1067 'KV cache eviction hybrid linear attention model recurrent state compensates evicted tokens reasoning decode 2026', 1068 'arXiv 2610.14754 abstract (GateSight)'. 이전 재심 검색 'SnapKV-D Qwen3.5 calibrated 2 bits hybrid progressive decode KIVI eviction', 'GateSight KV eviction github release GDN hybrid code' 및 HISTORY, experiments/index, claims, graveyard, outcomes, literature 검색 재사용. revise_2는 신규 방법·비교군·설정 없음."
  nearest: "arXiv:2610.05685 §3 Eq.(1), §5.1 Table 2, §5.2, arXiv:2610.14754v2 Table 3, arXiv:2505.24133v4 §3.4 및 Fig.4. 내부 E-0111 closed kill audit pass, O-new-1~3, E-0100 audited hold, E-0097 audited kill / G-0171, E-0079 done / G-0170."
  shown: "BreadthKV는 세 dense 모델에서 보정된 저비트 양자화와 퇴출의 결합이 순수 퇴출보다 17/18 조건에서 우수함을 보였다. 최적 비트 폭은 모델과 예산에 따라 달랐다. GateSight는 Qwen3.8-27B의 32K AIME 생성에서 4K/3K/2K 보존 시 93.3/91.7/86.7%, 전체 KV 95%를 보고했지만 동일 바이트 정밀도 비교는 없다. E-0111은 144.83 MB에서 후기 상태 전환을 FP32 상태의 PK에 맞서 폐기했다. 기존 기록은 생성 KV 퇴출과 동일 상태의 보존량·정밀도 배정을 직접 비교하지 않았다. G-0170과 G-0171의 폐기된 원인설 및 점수 선택을 부활시키는 질문도 아니다."
  open: "Qwen3.5-4B W4, FP32 상태, 144.83 MB에서 생성 KV 전체를 점진적으로 양자화하는 PK보다 일부 위치를 퇴출해 남은 위치의 정밀도를 높이는 배정이 16K MATH 정확도를 3%p 이상 개선하는가. 향상이 관측되면 실제로 어느 보존량·정밀도 방향에 후속 개발 자원을 배정할 것인가."
  reason: "still open — 단독으로 채택을 막는 반론은 보정된 혼합 레시피의 승리가 보존량·정밀도의 방향까지 결정한다고 보는 판정이다. 'only the arm picked by calibration enters WIN'에서 PK 73.6%, 보정된 b2 78%, b3 74%, b4 70%, b16 59%이면 WIN과 저정밀 다수 보존 우위가 동시에 성립한다. 초과분만 퇴출하는 레시피의 채택은 유효하지만 고정밀 소수 보존으로의 전환이나 dense 결과 역전은 성립하지 않는다. still open — 'From the E-0111 PK per-unit rows compute the paired half-width'는 신규 군과의 공분산이 없어 계산할 수 없다. 8K 이상으로 주 모집단을 변경하면 전체 배포 결정을 바꾼다. 기존 추정 반폭 ±1.72–2.97%p는 불일치율 25% 가정의 투영치이며 실제 대응 행은 missing in packet이다. 단일 대비 3%p 반폭에는 문항별 대응차 SD≤0.504가 필요하다. 상태 혼입, 중간점 부재, GateSight까지의 폐기는 해결됐다. KILL은 실제 평가한 보정 레시피에 한정하면 허용한다. 기존 accept_if의 모든 저정밀 팔 대비 각각 3%p 요구는 배포 결정에 불필요한 추가 조건이므로 철회한다. 3000 tok/s에서 명시된 생성량 약 22.5 GPU-h는 투영치이며 비용 기각은 아니다. 남은 문제는 모두 시험 설계에 해당한다."
  contribution: "고정된 활성 상태와 메모리 예산에서 장추론의 생성 KV를 전체 보존할지 일부를 퇴출해 정밀도를 확보할지 결정한다. 유효한 승리는 D1의 KV 배정 방향을 바꾸고 유효한 패배는 해당 모델·예산에서 시험한 보정 퇴출 레시피로의 전환을 폐기한다."
  repair: "보정된 SnapKV-D 대 PK의 배포 판정과 보존량·정밀도 방향의 판정을 분리하라. 보정된 저비트 초과분 퇴출만 이기면 해당 레시피의 채택을 허용하되 고정밀 소수 보존의 우위는 선언하지 않는다. KILL은 평가한 보정 레시피에 한정한다. 전체 1086문항을 고정하고 예정된 Stage 1에서 실제 대응 분산을 계산한다. 독립 바이트 감사와 장입력·ZebraLogic 채택 조건을 유지한다."
  accept_if: ""
  design: "decision: Qwen3.5-4B W4의 FP32 순환 상태를 유지하면서 144.83 MB에서 16K 장추론의 생성 KV를 전체 보존하는 점진적 양자화에 배정할지 일부를 퇴출하여 남은 위치의 정밀도를 확보할지 결정한다. rival: BreadthKV가 지지하는 저정밀 다수 보존이 우세하며, 일부 퇴출의 이득이 관측돼도 초과분 처리만으로 설명될 수 있다. estimand: E-0111 pm 전체 1086문항에서 동일 시드의 16,384토큰 이내 정답률에 대한 보정된 SnapKV-D와 PK의 문항 군집 대응차 및 상한 도달률 차이, 그리고 동일 시드의 보존량·정밀도 곡선에서 실제 보존 폭에 따른 정확도 순서. contrast: FP32 상태와 144.83 MB를 고정한 PK, 60문항으로 보정한 SnapKV-D, 기존 b=2/3/4/16 SnapKV-D 곡선 및 보정된 폭의 R-KV. 프롬프트·g128 코드와 메타데이터·최근 창·퇴출 버퍼·점수 작업 공간을 공통 피크에 포함한다. 사전등록은 레시피 채택과 배정 방향의 판정을 각각 명시하고, 부분 퇴출만 이기는 경우와 다른 폭이 보정된 폭을 이기는 경우를 구별하며, 실제 대응 분산과 각 판정의 오류율을 제시해야 한다. 조건부 GGA+PW 비교는 주 판정에서 분리한다."
```

```searches
searches: []
refs: []
papers: []
```