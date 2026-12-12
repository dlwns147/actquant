| 후보 | 판정 | 가치 | 결정적 이유 |
|---|---|---|---|
| K1 | **PARK** | strong | 연속 배치에서 실제로 수용량과 처리 여유가 생기는지 미측정 |
| K2 | **REJECT** | strong | 장기 보정의 필요성을 판별할 단기 보정 경쟁군이 빠졌고, 메모리 기준에 맞는 경쟁 방식도 잘못 제외함 |

두 후보 모두 기존 연구가 답하지 않은 질문을 남겼습니다. K1은 현장 결정 자체가 달라졌고, K2는 새로운 보정 원리를 제시했습니다. 연구 가치와 현재 실행 여부를 분리해 판정했습니다.

## K1 — PARK · strong

### 이전 반론의 해소 여부

| 이전 반론 | 수정안의 대응 | 판정 |
|---|---|---|
| “단일 피크에서는 처음부터 FP32도 가능하므로 배포 우위는 미확정이다.” | “실제로 동시에 수용한 요청 수가 배분에 따라 달라진다.” | 해소. 메모리 절약이 서비스 성과로 이어질 수 있는 새로운 조건이다. |
| “실제 적격 수와 분기별 단위 기록은 missing in packet.” | “16개 독립 도착 블록에 블록당 192건” | 기존 문항 단위 정밀도 문제는 폐기했다. 새 단위의 실행 가능성은 미확인이다. |
| “WIN과 KILL 모두 처음부터 FP32를 선택한다.” | “모든 적격 경쟁 방식 대비 상대 정답 처리량 이득의 동시 95% 하한 +5%” | 해소. 공동 복구, 상태 단독 복구, 상시 FP32, 지속 압축에서 서로 다른 선택이 가능하다. |
| E-0082에서 실제 GGA 폭의 KV 복구 효과가 거의 없었다. | “채택은 원인 해석과 독립적으로 서비스 결과로 결정한다.” | 해소. 상태 단독 복구를 직접 경쟁시킨다. |
| 정답 개선과 종료 개선의 혼동, D-008의 가산성 문제 | 정답 처리량과 긴 난도 층의 비열등성, 정책 전체의 실측 비교 | 해소. 원래 2×2는 보조 진단으로 한정했다. |

### 새로운 질문의 가치

[StateTier §§4.1–4.2](https://arxiv.org/html/2612.07603v2)는 실행 상태·휴면 체크포인트·KV를 탄력적으로 공유합니다. 특히 접두부 재사용이 없는 부하에서도 실행 상태와 KV가 전체 버퍼를 사용할 수 있다고 명시합니다. 따라서 고정된 상태 슬롯 때문에 생긴 인위적인 수용량 차이를 경쟁 기준으로 삼을 수 없습니다. 수정안은 이 대안을 포함했습니다.

[Allotrope의 서비스 평가](https://arxiv.org/html/2612.14202v1)는 혼합 정밀도 KV 관리로 동일한 지연 목표에서 최대 1.84배의 도착률을 처리했습니다. [LeapQuant 공개 구현](https://github.com/leapquant/LeapQuant)은 Qwen GDN에서 실행 중인 8비트 상태를 지원합니다. [DASC](https://arxiv.org/pdf/2608.30386)는 압축된 휴면 체크포인트를 일부 재실행으로 복구합니다.

어느 결과도 **실행 중인 상태를 압축해 얻은 수용량을, 긴 요청의 상태와 KV 재실행에 다시 지출했을 때의 정답 처리량**을 판정하지 않았습니다. E-0100의 FP32 유지 권고 역시 고정된 문항의 정확도와 메모리 비교에서 나온 결과입니다.

이전 두 심사의 가치 의견이 갈렸던 이유는 해소됐습니다. 수정안의 승리는 서비스 엔진의 메모리 배분과 복구 방식을 바꾸고, 유효한 패배는 해당 부하에서 공동 재실행 경로를 폐기합니다.

### 남은 결정적 반론

**`still open` — 실제 메모리 압박 아래에서 전환 비용을 부담할 처리 여유가 있는가.**

수정안은 “수용량 증가만으로 본 비교에 진입하지 않는다”고 정확히 제한했습니다. 다만 아직 해당 측정 결과가 없습니다.

초기 절약은 요청당 최대 39.32 MiB입니다. 기존 KV를 유지하면서 새로운 8K KV를 작성하면 코드만 최대 48 MiB가 추가됩니다. 복구 요청이 동시에 몰리면 초기 절약을 넘어설 수 있습니다. 대기 시간을 포함한 실측이 필요한 이유입니다.

비용과 정밀도도 이 측정에서 함께 확인해야 합니다.

- 10개 방식과 두 재실행 방식의 최악 길이 계산은 약 5.54억 토큰 위치이며, 3,500 tok/s 가정에서 약 44 GPU-h입니다.
- 같은 가정에서 64 GPU-h를 지키려면 본 평가만으로 평균 약 2,400 tok/s가 필요합니다. 보정과 개발 실행을 포함하면 요구 속도는 더 높습니다.
- 4시간 안에 44 GPU-h를 처리하려면 이상적인 병렬화에서도 같은 종류의 GPU가 11장 필요합니다.
- 독립 블록 16개, 짝지은 표준편차 5.5%p, 동시 임계값 2.8이라는 가정에서 반폭은 3.85%p입니다. 실제 분산과 적격 요청 수는 패킷에 없습니다. 저압·고압을 나눠 각각 8개 블록으로 판정한다면 같은 가정의 반폭은 5.44%p입니다.

따라서 가장 싼 판정은 제안한 개발 블록에서 **재실행을 실제로 포함한 서비스 비교가 허용 자원 안에서 판정 가능한지** 확인하는 것입니다. 메모리 재생만으로도 추가 수용이 불가능하면 그 부하에서는 바로 폐기할 수 있습니다.

이 사실은 문구 수정으로 해결되지 않습니다. 마지막 수정이므로 `accept_if`는 비웁니다.

## K2 — REJECT · strong

### 이전 반론의 해소 여부

| 이전 반론 | 수정안의 대응 | 판정 |
|---|---|---|
| “기존의 앞쪽 층 보호 방법만으로도 제안한 승리 조건을 충족할 수 있다.” | “P: front protection”, “H minus max(P, I, G, interpolation)” | 해소. 기존 반례로는 WIN이 불가능하다. |
| Stage A의 집중도는 단기 민감도 경쟁 설명도 예측하며 120개로 구별하기 어렵다. | “Stage A removed as a gate” | 해소. 이전 980개 추정은 새 비교의 요구 표본이 아니다. |
| MATH·ZebraLogic 보정은 D-005 위반이다. | “unlabeled long prompts from outside MATH, ZebraLogic and HELMET” | 해소. |
| 기존 코덱 조합을 고르는 질문에 그친다. | 후기 위치의 발산과 종료 확률 변화로 배분을 정하고 느린 헤드로의 이동을 예측한다. | 해소. 검증 가능한 보정 원리가 추가됐다. |
| 단일 그룹 집중도가 없다는 이유로 공동 탐색 전체를 폐기할 수 없다. | “KILL-1 is the plan overlap” | 일부 미해소. 상태 계획 중복만으로 공동 계획의 효과를 배제할 수 없다. |
| 동일 공간의 단기 보정 및 독립 배분을 이겨야 한다. | I는 PM-KVQ×GGA, G는 GGA@5/6이다. | 독립 배분은 추가했지만, 동일 공간의 단기 보정이 빠져 있다. |
| 적격 문항과 전체 비교 비용이 확인되지 않았다. | E-0108 문항 확인 및 약 10 GPU-h 계획 | 실제 확인 결과가 없다. 다른 설계 결함이 먼저 판정을 결정한다. |
| 70% 회복과 40% 비용 조건이 WIN에 연결되지 않았다. | 기존 가설을 폐기하고 동일 메모리의 방법 비교로 변경했다. | 해소. |

### 가치의 재판정

[HybridQuant §7.2](https://arxiv.org/html/2611.38968v1)는 4B의 짧은 조건에서 첫 층에 손상이 집중된다고 보고했고, [When Dynamic Scaling Fails §8](https://arxiv.org/html/2610.15139v1)은 학습한 배분과 앞쪽 세 층 보호가 일치하는 조건을 보였습니다. E-0082에서는 GGA에 첫 층 보호를 추가했을 때 NLL이 오히려 0.0036 증가했습니다.

새롭게 중요한 선행 결과는 [Beyond the Calibration Window §3.3](https://arxiv.org/abs/2612.12939)입니다. 짧은 보정 창이 긴 기억을 갖는 헤드의 중요도를 과소평가한다는 설명을 이미 제시했습니다. Gated DeltaNet 1.3B의 상태 가지치기에서 기억 길이로 Fisher를 보정하면 512토큰 보정으로 검색 정확도 38.57을 얻었고, 32K 일반 Fisher는 38.86이었습니다.

이 논문은 K2의 핵심 예측과 겹치지만, 대상은 상태 채널 가지치기이고 결과는 검색 정확도입니다. 4B W4의 KV·상태 공동 정밀도 배분과 긴 추론 결과를 결정하지는 않습니다. 따라서 중복으로 폐기하지 않습니다.

### 판정을 결정하는 반론

**① `still open` — 동일한 배분 공간에서 짧은 보정으로도 같은 결과를 얻는 경쟁 설명이 남는다. 가장 결정적인 결함이다.**

이전 수정 요구는 “동일 공간의 단기 보정 및 독립 배분을 직접 이겨야 하는 방법 비교”였습니다. 수정안의 I와 G는 H와 배분 가능한 공간이 다릅니다.

다음은 가능한 반례입니다.

| 정책 | 동일 상한에서 긴 출력 정답률 |
|---|---:|
| P, I, G, 균일 기준 중 최선 | 60% |
| H | 70% |
| 동일 탐색 공간에서 2K 보정과 기억 길이 보정을 사용한 계획 | 71% |

H의 계획이 기존 GGA와 다르고 느린 헤드로 30% 이상의 비트가 이동해도 이 반례는 성립합니다. 긴 생성 보정 없이 같은 효과가 생깁니다. 실제 선택은 더 싼 단기 보정입니다.

기존 GGA와의 계획 상관이나 P와의 비교만으로는 이 경쟁 설명을 제거할 수 없습니다. 이 반론 하나만으로도 기각입니다.

**② `created by this revision` — 공동 메모리 상한과 상태 단독 비트 제한을 혼동했다.**

수정안은 “DAMP ... Ineligible at this budget ... against our 4-6 bit regime”이라고 명시합니다.

그러나 B_mid는 K3S5와 KV3+FP32의 중간입니다. 동일 KV3를 전제로 상태 예산을 계산하면 다음과 같습니다.

| 상태 방식 | 상태 메모리 |
|---|---:|
| GGA+PW 5.784비트 | 8.68 MiB |
| DAMP 9.9비트 | 14.85 MiB |
| FP16 | 24.00 MiB |
| B_mid에서 사용 가능한 상태 예산 | 28.34 MiB |
| FP32 | 48.00 MiB |

[DAMP §5 및 부록 A](https://arxiv.org/pdf/2608.27513)는 실제 보정 상태와 이후 업데이트를 이용한 감쇠 가중 오차로 채널을 선택합니다. 보정 방법이 공개되지 않았다는 수정안의 설명도 원문과 다릅니다.

DAMP가 해당 모델의 실측 피크와 구현에서 적격인지까지는 확인되지 않았습니다. 다만 9.9비트라는 이유로 제외하는 것은 계산상 성립하지 않습니다. DAMP와 남는 KV 예산을 결합한 정책이 H에 동률 이상이면 배포 결정이 뒤집힙니다.

STEP과 Gramian의 제외 근거 역시 충분하지 않습니다. GGA와 STEP의 공개 비교는 5.784 대 5.790비트 조건입니다. E-0049와 E-0050은 각각 균일 배분과 방향 기반 배분을 비교했습니다. 이 기록으로 B_mid에서 Gramian이나 다른 예산의 경쟁 방식까지 열등하다고 결론지을 수 없습니다.

**③ `created by this revision` — 상태 계획의 유사성이 공동 계획의 무효를 뜻하지 않는다.**

수정안은 “Spearman correlation is ≥0.8, or at least 80% of groups are within ±1 bit”이면 생성 전에 공동 탐색을 폐기합니다.

상태 배분이 GGA와 완전히 같아도 KV를 어느 층에 배분하는지에 따라 H가 I를 이길 수 있습니다. 반대로 상태 배분이 크게 달라도 정확도가 개선된다는 보장은 없습니다. 따라서 이 조건은 느린 헤드로의 이동이라는 특정 예측을 폐기하는 데만 사용할 수 있습니다. 공동 방법의 채택 판단까지 중단하면 유효한 방법을 놓칠 수 있습니다.

**④ `created by this revision` — 단일 그룹 측정에서 전체 계획의 점수가 어떻게 결정되는지 불분명하다.**

수정안은 “Teacher-force the A0 trajectory with one group (or one KV layer) quantized”와 “NSGA2 over the plan, scored on the criterion”을 함께 제시합니다.

단일 그룹 측정값만으로 완성된 계획의 점수를 계산하려면 결합 규칙이 필요합니다. 두 계획이 개별 측정값에서는 같고 동시 양자화에서만 다른 경우, 이 규칙이 배포 후보를 결정합니다. D-008은 가산성에 의존하는 분석을 허용하지 않습니다. 완성된 계획을 직접 교사 강제 평가한다면 그 평가 비용을 포함해야 하며, D-006의 50×200 탐색 예산도 적용해야 합니다.

### 정밀도와 비용

불일치율 0.4와 300개 문항에서 단일 비교의 근사 반폭은 7.16%p입니다. 7%p 이하에는 최소 314개가 필요합니다. ±3%p 이내 동등성을 판정하려면 차이가 0에 가까운 경우에도 단일 비교 기준 약 1,708개가 필요합니다. 실제 H와 경쟁군 사이의 불일치율은 아직 없습니다.

E-0108의 두 균일 셀 간 불일치율은 사전 계획에 사용할 수 있지만 H와 P, I, G의 실측 짝지은 분산을 대신할 수 없습니다. 또한 3개 독립 배분 후보와 3개 H 후보를 두 예산 모두에서 평가한다면 후보만 12개입니다. P와 재사용이 불가능한 U·G, HELMET, 보정 비용은 추가됩니다. 약 10 GPU-h를 전체 비용으로 확정할 수 없습니다.

**64 GPU-h를 넘는다고 단정하지 않습니다.** 기각의 근거는 승리해도 더 싼 단기 보정을 선택할 수 있다는 점입니다. 이를 해결하려면 현재 계획에 없는 경쟁군이 필요하므로 마지막 수정의 `accept_if`는 비웁니다.

```gate
gate:
- id: "K1"
  verdict: PARK
  class: strong
  pattern: ""
  parent: ""
  missing: "연속 배치의 실측 메모리 제한 구간에서 공동 재실행을 부담한 서비스 비교가 허용 자원 안에서 판정 가능한가. 기존 도착·길이 기록으로 재실행 비용 0의 수용량 상한을 계산하고, 상한이 유효하면 제안된 개발 4블록에서 전환 피크·실제 처리 여유·짝지은 블록 분산을 측정한다. 동일 지연에서 추가 수용 여지가 없거나 필요한 정밀도가 자원 상한을 넘으면 해당 부하의 경로를 폐기하고, 가능하면 본 비교에 진입한다. 요청별 길이, 미사용 수, 실측 분기 속도와 분산은 missing in packet."
  searched: "2026-12-13 재사용 'live running recurrent state KV cache joint hybrid quantization long reasoning Qwen3.5 replay regeneration checkpoints StateTier', 'December 2026 hybrid continuous batching recurrent state compression real KV admission mixed precision StateTier LeapQuant Allotrope', 'LeapQuant official github Yi Pan 2609.38166 released code'. 추가 'recurrent state hybrid goodput precision switching re-prefill continuous batching admission GDN before:2026-12-14'. StateTier §§4.1–4.2, Allotrope Fig.8, LeapQuant 공개 구현과 DASC 원문 확인."
  nearest: "arXiv:2612.07603v2 §§4.1–4.2 Fig.4, arXiv:2612.14202 Fig.8, arXiv:2608.30386, LeapQuant README vLLM integration. C-0154 E-0070 hold audit pass, E-0082 done negative, E-0100 hold audit pass, E-0108 running, E-0109 PI 추가 기록."
  shown: "StateTier는 상시 FP32 실행 상태와 KV가 탄력적 풀을 공유한다. Allotrope는 혼합 KV로 지연 목표에서 최대 1.84배 도착률을 지원했다. DASC는 휴면 체크포인트를 압축하고 일부 재실행한다. E-0082의 실제 GGA 폭에서는 KV 복구 가능 잔차가 거의 없었고 E-0100에서는 상시 FP32가 유리했다. E-0109는 ZebraLogic에서 높은 고정 GGA 폭도 손실을 완전히 제거하지 못했다."
  open: "동일한 실측 피크·도착 기록·지연 한도에서 초기 실행 상태 압축 후 8K 공동 복구가 상태 단독 복구, 상시 FP32와 지속 압축을 모두 상대로 제시간에 완료한 정답 처리량을 5% 넘게 높이는가."
  reason: "기존 단일 시퀀스의 양쪽 결과가 같은 결정으로 이어진다는 반론은 연속 배치의 정책 비교로 해소됐다. still open인 유일한 차단 사유는 실제 재실행 비용을 포함한 비교 가능성이다. 초기 절약 39.32 MiB에 비해 복구 중 중복 KV 코드만 최대 48 MiB다. 10개 방식과 두 재실행의 계획값은 5.54억 위치, 44 GPU-h이며 64 GPU-h 안에는 부대 비용을 제외해도 약 2400 tok/s가 필요하다. 블록 16개, 짝 표준편차 5.5%p, 임계값 2.8의 가정에서 반폭 3.85%p이며 압력별 8개라면 5.44%p다. 실측값은 없다."
  contribution: "승리하면 메모리가 제한된 연속 배치에서 단기 요청의 실행 상태를 압축하고 긴 요청에만 공동 복구 비용을 지불하는 정책을 채택한다. 유효한 패배면 해당 모델·부하·메모리 구간에서 공동 재실행을 폐기한다."
  repair: "제안된 수용량 상한과 개발 블록을 이용해 실제 복구 피크, 처리 여유, 블록별 정밀도 및 적격 경쟁 방식 전체의 비용을 확인한다."
  accept_if: ""
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 재사용 'per-layer mixed precision recurrent state and KV cache joint bit allocation hybrid Gated DeltaNet long generation reasoning 2026', 'recurrent state KV hybrid mixed bit allocation per-layer quantization long horizon calibration GDN reasoning arxiv before:2026-12-14', 'arXiv:2608.27513 DAMP decay-aware mixed-precision recurrent-state quantization'. 추가 'Gated DeltaNet long horizon decay mixed precision late token divergence allocation recurrent state calibration EOS before:2026-12-14'. DAMP PDF §5와 부록 A, arXiv:2612.12939 §3.3 원문 확인."
  nearest: "arXiv:2612.12939 §3.3 calibration-window correction, arXiv:2608.27513 §5 Appendix A, arXiv:2611.38968 §7.2, arXiv:2610.15139 §8 Table 4, arXiv:2610.39931 Tables 7–8. E-0049 kill audit pass, E-0050 kill audit pass, G-0165 graveyard, E-0074 done C-0157 parked, E-0082 done negative, E-0108 running, E-0109 PI 추가 기록."
  shown: "짧은 창에서 긴 기억 헤드의 중요도가 과소평가되는 문제는 이미 제시됐다. 1.3B 상태 가지치기에서 보정 Fisher 512토큰의 검색 정확도 38.57은 일반 Fisher 32K의 38.86에 가깝다. DAMP는 감쇠를 반영한 채널 배분을 9.9비트로 구현한다. 내부 E-0074에서는 느린 헤드 보호가 빠른 헤드 보호보다 유리했지만 GGA+PW가 두 방식보다 강했다. 이 결과들은 4B W4 공동 정밀도 배분의 긴 생성 승리를 결정하지 않았다."
  open: "같은 공동 배분 공간과 실측 피크에서 후기 위치 보정이 단기 기억 길이 보정, 앞쪽 층 보호, 독립 배분, 상한에 들어오는 공개 코덱을 모두 이기는가."
  reason: "still open이며 단독으로 기각을 결정하는 사유는 동일 공간의 단기 보정 경쟁군 부재다. H 70%, 명시한 경쟁군 최선 60%, 같은 공간의 단기 기억 길이 보정 71%이면 WIN이지만 더 싼 단기 보정을 선택한다. created by this revision인 추가 결함은 공동 상한에서 DAMP를 잘못 제외한 점, 상태 계획 중복으로 KV를 포함한 공동 계획을 폐기하는 KILL-1, 단일 그룹 측정에서 완성 계획 점수를 만드는 규칙과 비용의 부재다. B_mid 상태 예산은 동일 KV3 가정에서 28.34 MiB이고 DAMP 9.9비트는 14.85 MiB다. 불일치율 0.4에서 단일 비교 ±3%p에는 약 1708개가 필요하며 실제 단위별 분산은 missing in packet이다. 비용 초과를 기각 사유로 삼지 않았다."
  contribution: "유효한 승리는 긴 생성에 맞춰 KV와 상태를 함께 배분하는 보정 절차를 채택하게 한다. 동등성이 확인되면 해당 메모리 구간에서 장기 보정의 추가 비용을 폐기하고 더 싼 배분법을 채택한다."
  repair: "동일 배분 공간과 계산 예산의 단기 기억 길이 보정 경쟁군을 포함한다. 공동 메모리 상한으로 DAMP 등 공개 방식의 자격을 다시 판정한다. 상태 계획 중복은 상태 이동 예측만 기각하도록 제한하고 완성 계획 점수와 D-006 탐색 비용을 명시한다. 모든 계획·예산의 실제 비교 비용과 동등성 정밀도를 산정한다."
  accept_if: ""
```

```searches
searches:
- date: "2026-12-13"
  query: "Gated DeltaNet long horizon decay mixed precision late token divergence allocation recurrent state calibration EOS before:2026-12-14"
  where: "web, arXiv 원문 §3.3 및 실험 결과"
  purpose: "긴 보정 창이 필요한지와 기억 길이로 짧은 보정 창의 편향을 교정하는 경쟁 방식 확인"
  found: ["arXiv:2612.12939", "arXiv:2608.27513"]
  conclusion: "짧은 보정에서 긴 기억 헤드가 과소평가되는 문제와 보정법이 이미 제시됐다. 동일한 원리가 KV·상태 공동 정밀도 배분에서 긴 생성 보정을 대체하는지는 미결이다."
- date: "2026-12-13"
  query: "recurrent state hybrid goodput precision switching re-prefill continuous batching admission GDN before:2026-12-14"
  where: "web, arXiv PDF"
  purpose: "실행 상태 압축 후 복구와 휴면 체크포인트 복구의 비교"
  found: ["arXiv:2608.30386", "arXiv:2612.07603"]
  conclusion: "DASC는 압축 체크포인트를 부분 재실행으로 복구한다. 생성 중 상태 압축과 과거 KV 재작성의 정답 처리량 비교는 확인되지 않았다."
refs:
- id: "arXiv:2612.12939"
  title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention"
  url: "https://arxiv.org/abs/2612.12939"
  verified: true
  checked_at: "2026-12-13"
- id: "arXiv:2608.30386"
  title: "DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving"
  url: "https://arxiv.org/pdf/2608.30386"
  verified: true
  checked_at: "2026-12-13"
- id: "arXiv:2608.27513"
  title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization"
  url: "https://arxiv.org/pdf/2608.27513"
  verified: true
  checked_at: "2026-12-13"
papers:
- id: "arXiv:2612.12939"
  title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention"
  date: "2026-12"
  result: "Gated DeltaNet 1.3B에서 기억 길이로 Fisher를 보정하면 512토큰 보정으로 검색 정확도 38.57을 얻었다. 일반 Fisher의 32K 보정은 38.86이었다."
  assumption: "보정 창이 포착하는 시간 방향 기여의 비율을 헤드 기억 길이와 창 길이로 근사할 수 있다."
  endpoint: "고정 채널 예산에서 상태 가지치기 후 검색 정확도"
  open: "짧은 창의 기억 길이 보정이 긴 추론용 KV·상태 공동 양자화에서도 장기 보정을 대체하는가."
  added: "2026-12-13"
- id: "arXiv:2608.30386"
  title: "DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving"
  date: "2026-08"
  result: "SGLang에서 상태 체크포인트를 1.32–2.22배 압축하고 평균 TTFT를 16.1–42.0%, 평균 종단 지연을 4.9–10.2% 줄였다."
  assumption: "감쇠 구조로 오래 유지되는 상태를 선택하고 생략한 상태는 필요할 때 접두부의 마지막 구간에서 복구할 수 있다."
  endpoint: "휴면 체크포인트 압축률, 검색 및 추론 품질, 서비스 지연"
  open: "실행 중 상태의 압축과 과거 KV 재작성 비용을 포함한 정답 처리량 개선"
  added: "2026-12-13"
- id: "arXiv:2608.27513"
  title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization"
  date: "2026-08"
  result: "보정 상태의 양자화 오차와 이후 감쇠를 이용해 FP16 보호 채널을 선택하고 나머지를 INT8 확률적 반올림으로 저장한다. 평가한 세 모델에서 9.9비트 상태로 FP32에 가까운 평균 정확도를 보고했다."
  assumption: "국소 양자화 오차와 미래 잔존도를 결합하면 보호할 키 채널을 선정할 수 있다."
  endpoint: "상태당 비트, 추론 및 코드 생성 정확도, 실행 속도"
  open: "Qwen3.5-4B W4의 공동 메모리 상한에서 DAMP와 남는 KV 예산을 결합한 방법이 장기 보정 배분을 이기는가."
  added: "2026-12-13"
```