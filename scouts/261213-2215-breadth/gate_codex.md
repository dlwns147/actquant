## 판정 요약

| 후보 | 가치 | 판정 | 결정적 이유 |
|---|---|---|---|
| K1 | strong | **REJECT** | 두 주장의 분리는 적절하다. 그러나 가장 가까운 논문의 고예산 결과가 이미 고정밀 우위를 예측하며, 그 결과의 최적점인 8비트가 비교에서 빠졌다. |
| K2 | moderate | **PARK** | KV 조회 이력이 FP32 반복 상태를 통해 전달되는지 식별할 수 있다. 신규 적격 문항을 확보하는 비용을 포함한 실행 가능성이 남았다. |

## K1 — 고정 메모리에서 보존량과 정밀도의 선택

**이전 재게이트의 두 판정 사이에 있던 충돌은 해결됐다.** 보정된 방법이 PK를 이기는 것과 고정밀·소수 보존 전략이 이기는 것은 독립적인 결과로 판정할 수 있다. 이번 반대 근거는 원 논문의 추가 확인에서 나왔다.

[BreadthKV §5.1–5.3 및 Appendix B](https://arxiv.org/html/2610.05685v1)는 다음 세 가지를 구분한다.

- 17/18은 보정된 저비트 혼합 방식과 FP16 퇴출 방식의 비교다.
- §5.2는 모델과 예산에 따라 최적 비트가 달라진다고 명시한다.
- Appendix B의 R1-Qwen AIME24 개발 결과에서 최적 비트는 예산 256/512/1024/2048에 따라 2/3/4/8로 상승한다. 2048에서는 8비트가 54.6%다. 별도의 AIME25에서는 4비트가 8비트를 37.9% 대 34.2%로 이긴다.

후보의 FP16 보존량 추정치는 약 2,100토큰이다. 원 논문과 프롬프트 및 메타데이터 회계가 다르므로 동일 예산이라고 단정할 수 없지만, 고예산에서 정밀도를 높이는 경쟁 설명을 배제할 근거도 없다.

**실제로 판정을 뒤집을 수 있는 반례가 있다.** PK 73.6%, 2비트 71%, 3비트 74%, 4비트 78%, 8비트 83%, 16비트 65%라고 하자. 신뢰구간과 구간별 조건까지 통과하면 보정이 4비트를 선택한 경우 두 주장 모두 WIN이다. 그러나 공개된 dense 연구의 예산 의존적 설명과 양립하고, 실제 선택할 방법은 누락된 8비트다. 반대로 2·3·4비트와 16비트가 모두 실패해도 8비트는 살아 있을 수 있다.

이 문제는 단순한 비교군 추가 요구가 아니다. 원 논문에서 해당 예산대의 최적점으로 직접 관측한 선택지이기 때문이다.

**내부 중복 및 비용.** E-0111은 PK 대비 늦은 상태 전환을 폐기했고, E-0097의 G-0171은 같은 예산에서 기존 탐색 점수 교체가 무효였다는 결론이다. 어느 쪽도 퇴출과 정밀도의 결합을 판정하지 않았다. E-0113은 구현 준비 단계다. 따라서 MERGE 근거는 없다.

기존 1,086개 문항의 대응 반폭 1.4–1.7%p는 새 방법의 반폭을 확정하지 않는다. 다만 이를 이유로 기각할 수도 없다. 제시한 처리량에서 8비트 한 팔을 추가해도 중앙 비용 추정은 약 32 GPU-h다. 64 GPU-h 제한과의 충돌은 현재 기각 사유가 아니다.

**수정 방향.** 8비트를 포함한 보정 및 비교를 실시하고, 이 예산에서 최적 보존량이 어디인지와 dense 결과의 예산 의존적 설명을 뒤집었는지를 분리해야 한다. 후자의 주장을 유지하려면 dense 설명이 실제로 다른 방향을 예측하는 조건이 필요하다. 고정 예산에서 PK를 대체할 방법을 선정하는 주장만으로도 독립적인 연구 가치는 남는다.

## K2 — KV 조회 오차가 FP32 반복 상태에 남는가

**기존 연구가 경로의 존재를 설명했지만, 제안한 효과 크기를 판정하지 않았다.**

[HybridQuant §4.2](https://arxiv.org/html/2611.38968v1)는 양자화된 키를 읽은 어텐션 출력이 GDN 입력으로 들어가는 상호작용을 명시한다. §7.1의 공동 손실 측정과 §6.6의 상태 보호 결과에는 장추론 도중 과거 KV 조회 정밀도만 바꾸고 이후 캐시를 일치시키는 개입이 없다.

[What Attention Recalls and Recurrence Controls §3 및 Appendix A](https://aclanthology.org/2026.findings-emnlp.2061.pdf)는 Qwen3.5-4B에서 두 문맥의 KV와 반복 상태를 교환한다. 정확한 값의 회상은 주로 KV를 따르고 언어 및 페르소나는 반복 상태를 따른다. 이 결과는 장추론 종료가 어느 쪽을 따르는지 결정하지 않는다.

내부 C-0154의 E-0069·E-0070은 초기 상태 교란이 이후 KV에 남는 방향을 시험했다. E-0082에서 실제 GGA 정밀도를 적용하면 해당 효과가 거의 사라졌다. K2는 반대 방향의 실제 KV 정책을 사용하므로 기존 방법의 폐기 조건을 우회해 재제안한 경우에 해당하지 않는다.

두 후속 KV 조건에서 반복 상태 출처를 교차하는 설계는 유효하다. 동일한 토큰과 KV 쓰기, 합성곱 캐시 및 위치를 유지한다는 조건에서 직접적인 현재 KV 조회 손실만으로 두 비교의 양의 효과를 설명할 수 없다. 다만 성공해도 저비트 KV의 전체 손실 중 이 경로가 차지하는 비중이나 최적 메모리 배분까지 확정되지는 않는다. 그래서 가치는 moderate로 평가한다.

**남은 문제는 신규 적격 문항당 실효 비용이다.**

256개 독립 문항에서 불일치율을 \(q\), 차이를 \(d\)라 하면 두 대비에 대한 보수적 동시 95% 반폭은 대략

\[
h=2.241\sqrt{\frac{q-d^2}{256}}.
\]

\(d=0.10\)에서 불일치율 30%와 50%의 반폭은 각각 7.5%p와 9.8%p다. 약 52%를 넘으면 정확히 10%p의 관측 효과로 양의 동시 하한을 확보하기 어려워진다. 기존 PK 비교 자료로 새 대비의 불일치율을 추정할 수는 없다.

예산 계산에는 8,192토큰 이전에 종료되어 탈락한 신규 문항의 생성 비용이 빠졌다. 후보의 1,468만 토큰과 점검 4 GPU-h를 그대로 사용하면 다음과 같다.

| 실행 조건 | 150 tok/s에서 탈락 문항 등에 남는 토큰 |
|---|---:|
| 8 GPU × 4시간 | 약 44만 |
| 64 GPU-h 상한 | 약 1,772만 |

예를 들어 탈락 문항이 평균 4,096토큰을 사용한다면 4시간 목표에서는 약 107개까지만 추가로 처리할 수 있다. 이 경우 적격률이 약 70.5% 이상이어야 한다. 64 GPU-h 상한에서는 같은 가정으로 약 5.6%의 적격률이면 된다. 두 수치는 실측치가 아닌 조건부 계산이다.

따라서 **4시간 목표를 넘는다는 이유만으로 폐기하지 않는다.** 신규 문항의 잠금 순서를 이용한 짧은 선별과 기존에 제안한 개발용 재생 점검을 결합해, 탈락 비용까지 포함한 적격 문항당 GPU 시간을 측정하면 된다. 256개를 확보할 수 있고 점검을 제외한 문항당 비용이 843.75 GPU초 이하라면 64 GPU-h 안에서 진행할 수 있다.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 재사용 searches.jsonl 1066 'R-KV redundancy-aware KV eviction reasoning hybrid Qwen3.5 Gated DeltaNet decode eviction long chain-of-thought', 1067 'KV cache eviction hybrid linear attention model recurrent state compensates evicted tokens reasoning decode 2026', 1068 'arXiv 2610.14754 abstract (GateSight)'. 2026-12-13 웹 추가 검색 'BreadthKV hybrid precision count eviction progressive decode Qwen3.5 after:2026-12-12 before:2026-12-14', 'SnapKV-D Qwen3.5 quantization decode token retention matched bytes 8-bit hybrid reasoning'. 원문 §3–5 및 Appendix B 확인."
  nearest: "arXiv:2610.05685v1 BreadthKV §5.1 Table 2, §5.2–5.3, Appendix B Dev results 및 Test results; arXiv:2610.14754v2 GateSight; 내부 E-0111 closed kill audit pass, E-0097 kill G-0171, E-0100 hold, E-0113 running engineering readiness, 261213-2030-budget K2 미채택."
  shown: "Dense 3개 모델의 512/1024 FP16 토큰 상당 예산에서 보정 혼합 방식이 FP16 SnapKV-D보다 17/18 우세했다. R1-Qwen AIME24 개발 최적 폭은 예산 256/512/1024/2048에서 2/3/4/8비트였고 2048의 8비트는 54.6%였다. E-0111은 PK 대비 늦은 상태 전환을 폐기했다. O-new-1·2에서 기존 팔의 항목별·길이별 전환 이득은 없었다. E-0113에는 정확도 판정이 없다."
  open: "Qwen3.5-4B W4와 FP32 상태의 144.83 MB 예산에서 PK를 대체할 최적 보존량 및 정밀도, 특히 8비트를 포함한 퇴출 방식의 대응 정답률과 종료율."
  reason: "두 주장을 분리한 수정은 유효하다. 그러나 dense 결과 자체가 큰 예산에서 더 높은 정밀도를 예측한다. PK/b2/b3/b4/b8/b16 정답률이 73.6/71/74/78/83/65이고 보정이 b4를 선택하면 충분히 좁은 대응구간과 구간별 조건 아래 두 WIN이 성립하지만 dense의 예산 의존적 설명도 성립하며 채택할 최선의 방법은 누락된 b8이다. 원 논문의 17/18은 단조 정렬의 근거가 아니다. 1086개 독립 문항의 기존 대응 반폭 1.4–1.7%p는 새 팔의 정밀도를 결정하지 않는다. 제안 처리량으로 8비트까지 약 32 GPU-h로 추정되어 비용에 의한 기각은 아니다."
  contribution: "고정된 하이브리드 상태 예산에서 전체 이력의 점진적 저비트화와 선택적 고정밀 보존 중 어느 쪽이 긴 추론의 정상 정답 종료를 개선하는지 결정한다. 유효한 패배는 해당 예산에서 시험한 퇴출·정밀도 결합을 다음 공동 배분 방법의 후보에서 제외한다."
  repair: "원 논문 Appendix B에서 인접 예산의 최적점인 8비트를 동일 비용 감사와 보정 및 판정 곡선에 포함한다. PK 대 보정 레시피와 정밀도별 보존량 비교를 분리한 현재 구조를 유지한다. dense의 예산 의존적 설명이 허용하는 고정밀 승리를 하이브리드 고유의 역전으로 판정하지 않는다. 전이 여부를 주장하려면 그 설명과 반대 예측을 내는 대응 조건을 제시한다."
  accept_if: ""
- id: "K2"
  verdict: PARK
  class: moderate
  pattern: ""
  parent: ""
  missing: "신규 256개 적격 문항 확보에 필요한 선별 포함 실효 GPU 비용. 잠금 순서의 신규 문항을 짧게 선별하고 제안된 개발 8문항에서 4팔 재생·생성 시간을 측정해 탈락 문항 비용을 적격 문항에 배분한다. 신규 모집단에서 256개 확보 가능하고 4 GPU-h 점검 외 문항당 843.75 GPU초 이하면 진행한다. 초과하거나 적격 문항이 부족하면 현재 256문항 설계를 보류한다. 8 GPU 4시간 목표에는 문항당 393.75 GPU초가 필요하다."
  searched: "2026-12-13 재사용 searches.jsonl 1069 '\"hybrid\" \"KV cache quantization\" \"downstream recurrent state\" \"Gated DeltaNet\" after:2026-12-09 before:2026-12-14', 1073 'Qwen hybrid attention KV state swap KV read corruption recurrent state FP32 decode pulse causal Gated DeltaNet after:2026-12-09 before:2026-12-14 arxiv', 1074 'after:2026-12-09 before:2026-12-14 Gated DeltaNet attention KV error causal state swap recurrent state same prefix quantization long reasoning'. 2026-12-13 웹 추가 검색 'Gated DeltaNet KV cache read error recurrent matrix interchange intervention quantized cache patching after:2026-12-12 before:2026-12-14', 'Gated DeltaNet KV read quantization activation patching matrix convolution cache hybrid counterfactual generation 2026'."
  nearest: "arXiv:2611.38968v1 HybridQuant §§4.1–4.2, 6.6, 7.1, 8 및 hybridquant 공개 저장소; 2026.findings-emnlp.2061 §3 및 Appendix A crossed cache; 내부 C-0154 E-0069 done, E-0070 hold audit pass, E-0082 done method route closed, E-0100 hold, E-0111 closed kill."
  shown: "HybridQuant은 양자화된 키를 읽은 어텐션 출력이 GDN 입력에 들어감을 명시했고 4B GSM8K 200문항에서 KV4+state6+EF 55.5% 대 BF16 60%를 보고했다. 기존 교환 연구는 다른 문맥에서 가져온 KV와 반복 상태를 교차해 회상과 언어 제어를 분리했다. E-0070은 4B 345문서의 상태 교란 이후 과거 KV 복구가 PG-19 .0056 및 FreeLaw .0041 nats를 회복함을 보였다. E-0082에서 GGA 실제 폭으로는 그 역방향 효과가 거의 사라졌다."
  open: "동일 생성 이력과 KV 쓰기를 유지한 채 7168–8192 구간의 조회만 바꾸면 FP32 GDN 행렬에 남은 차이가 공통 PK 및 BF16 후속 KV 양쪽에서 자연 종료 정답률을 각각 10%p 이상 바꾸는가."
  reason: "현재 저비트 조회의 직접 손실과 활성 상태 반올림만으로는 동일 후속 캐시에서 행렬 출처에 따른 두 양의 효과를 설명할 수 없다. 256개 독립 문항에서 대응 불일치율 30/50%와 효과 10%p의 동시 반폭은 약 7.5/9.8%p다. 신규 팔의 실제 불일치율과 신규 적격률은 missing in packet이다. 150 tok/s와 점검 4 GPU-h에서 기본 1468만 토큰 외 여유는 32 GPU-h 기준 44만, 64 GPU-h 기준 1772만 토큰이다. 탈락 선별 비용이 제안 추정에 없다. 현 자료로 상한 초과를 확정할 수 없다."
  contribution: "성공하면 FP32 상태 저장으로도 제거되지 않는 KV 조회 기원의 반복 상태 손상을 공동 코덱의 보호 대상으로 삼는다. PK 후속 조건에서도 유용 효과가 배제되면 해당 모델·예산·조회 구간에서 이 경로를 우선 보호하는 연구 방향을 폐기한다. BF16 조건만 실패하면 후속 캐시 의존적인 현상으로 범위를 제한한다."
  repair: "신규 적격 문항당 선별 포함 비용을 측정하고 64 GPU-h 내 확보 가능성을 확인한다. 동일 KV 쓰기와 합성곱 캐시를 고정한 두 후속 조건의 교차 개입을 유지한다. 결과의 적용 범위는 이 경로의 보호 우선순위까지로 한정한다."
  accept_if: ""
```