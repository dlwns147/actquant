## K1 재게이트 — REJECT · incremental

기존 두 게이트의 결정적 반론은 해소됐다. 다만 수정본에서 정밀도와 보존량의 관계를 검증하는 연구 질문까지 삭제됐다. 남은 질문은 특정 모델과 예산에서 기존 방법 중 배포할 구성을 선택하는 것이다.

### 1. 이전 반론별 판정

| 반론 | 수정본의 대응 | 판정 |
|---|---|---|
| Codex — “채택할 최선의 방법은 누락된 b8이다.” | “SnapKV-D at b in {2,3,4,8,16}” 및 8비트 구현·보정·비용 감사 | 해소 |
| Codex — “원 논문의 17/18은 단조 정렬의 근거가 아니다.” | “It makes no transfer claim.” | 해소. 원래의 전이 질문도 철회됨 |
| Claude — “claim (a) KILL tests only the calibrated arm and the R-KV arm.” | “every arm that passed the audit has a simultaneous upper bound < +3.” | 해소. 보정 실패로 우수한 곡선 팔을 폐기할 수 없음 |
| Claude — “the preregistered pair list for (b), and with it the Holm count.” | “six arm-versus-PK pairs, with Holm over 6” | 수정된 질문에서는 해소. 기존 (b)의 팔 간 비교는 삭제됨 |
| Claude — 전체 1,086문항 유지, 실제 대응 반폭 산출, 비용 감사 및 범위 제한 | 전체 모집단 유지, Stage 1 이후 대응 반폭 재계산, 프롬프트·창·버퍼·작업 공간 감사 | 해소 |

Claude가 제안했던 수정은 보정 실패 시 우수한 곡선 팔을 후속 후보로 남기는 것이었다. 이번 수정본은 여섯 대비를 사전 지정하고 동시 검정을 적용해 해당 팔의 채택까지 허용한다. 이 변경은 PK 대비 개선을 판정하는 데 유효하다.

### 2. 가치 재평가

[BreadthKV §5.1–5.3 및 Appendix B](https://arxiv.org/html/2610.05685v1)의 결정적 결과를 수정본과 대조했다.

| 항목 | 선행 연구 | 수정본 |
|---|---|---|
| 모집단 | Dense R1-Distill 및 Qwen3-8B | Hybrid Qwen3.5-4B W4 |
| 비교 대상 | 보정된 혼합 방식과 순수 퇴출 등 | 여섯 퇴출 구성과 PK |
| 비용 | 주 평가 512/1024 FP16 토큰 상당, 개발 2048 포함 | FP32 상태 포함 144.83 MB |
| 결과 | 17/18 우세, 모델·예산에 따른 최적 폭 변화 | 16K MATH 정상 정답률 3%p 개선 여부 |

기존 논문은 수정본의 정확한 비교를 결정하지 않는다. GateSight도 다른 하이브리드 모델의 보존 비율 비교이고, E-0111은 상태 전환을 시험했다. E-0113은 구현 준비 단계다. **중복을 근거로 폐기할 수 없다.**

그러나 원래 K1의 가치를 높였던 질문은 하이브리드에서 정밀도와 보존량 사이의 선택 원리가 달라지는지였다. 이번 수정본은 다음과 같이 그 질문을 제외했다.

> “The hybrid-versus-dense ordering question is not claimed here.”

> “The slope is therefore reported as consistent-with, never as WIN, and it gates nothing.”

그 결과 경쟁 설명이 어느 쪽이든 동일한 정확도 순위가 나오면 동일한 방법을 채택한다. WIN은 기존 구성 하나를 선택하고, KILL은 시험한 구성들을 이 배포 조건에서 제외한다. 새로운 배분 원리나 방법이 채택 또는 폐기되는 결과는 남아 있지 않다.

재게이트 지침의 기존 구성 선택에 관한 규칙을 적용하면 **incremental**이다.

### 3. 수정으로 생긴 판정 문제

**① created by this revision — 연구 질문의 축소. 독립적으로 기각을 결정하는 반론이다.**

변경 조항은 “The repair therefore decides the recipe, which does not depend on the cause.”이다.

원래 반례였던 PK/b2/b3/b4/b8/b16 = 73.6/71/74/78/83/65에서는 이제 b8을 선택할 수 있다. 배포 결정은 올바르게 수정됐다. 그러나 같은 관측이 dense의 예산 의존적 설명과 하이브리드 상태 대체 설명을 모두 허용한다. 어느 설명을 유지하거나 폐기할지 결정하지 못하며, 다른 방법을 설계할 근거도 생기지 않는다.

이 반론은 나머지 판정 규칙을 모두 수정해도 남는다.

**② created by this revision — 최고 정확도 선택과 단순성 우선 규칙의 충돌.**

변경 조항은 다음과 같다.

> “If a second qualified arm's paired difference from the top arm has a 95% interval containing 0, ship the one with the simpler path.”

예를 들어 R-KV가 PK 대비 +6.0%p, SnapKV-D가 +3.2%p이고 둘 다 적격이라고 하자. 두 팔의 직접 차이가 +2.8%p이고 신뢰구간이 [−0.2, +5.8]이면 수정본은 SnapKV-D를 채택한다. 실제로 상당한 정확도 손실이 가능한 상황에서도 채택 방법이 바뀐다.

여섯 개의 PK 대비 동시 검정은 이 두 팔의 동등성을 보장하지 않는다. 단순성을 우선하려면 허용 가능한 정확도 손실을 정하고 해당 팔 간 대응 차이의 상한으로 판정해야 한다.

### 4. 정밀도와 비용

- 독립 단위는 1,086문항이다. 세 시드를 각각 독립 문항으로 계산하지 않는다.
- 기존 대응 반폭 1.4–1.7%p를 여섯 대비의 보수적 동시 반폭으로 환산하면 약 1.88–2.29%p다. 실제 값은 새 팔의 대응 분산에 달려 있다.
- 따라서 +3%p의 관측 차이로 WIN이 가능한 조건이 존재한다. 수정본의 “true gap of about +4.5 or more”는 WIN의 필수 조건으로 해석할 수 없다.
- 여섯 팔 30 GPU-h, 보정·점검 3 GPU-h, RULER 점검 1 GPU-h를 모두 더하면 약 **34 GPU-h**다. 제시한 처리량에서는 상한 이내다.

비용이나 정밀도를 기각 사유로 사용하지 않았다.

신규 검색은 8비트 g128과 프롬프트를 보호하는 decode-only 퇴출의 RULER-16K 조건으로 한정했다. 동일 비교를 결정하는 추가 논문은 확인되지 않았다.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: incremental
  pattern: "knob"
  parent: ""
  missing: ""
  searched: "2026-12-13 재사용 searches.jsonl 1054 R-KV/LazyEviction/Random Attention, 1066 'R-KV redundancy-aware KV eviction reasoning hybrid Qwen3.5 Gated DeltaNet decode eviction long chain-of-thought', 1067 'KV cache eviction hybrid linear attention model recurrent state compensates evicted tokens reasoning decode 2026', 1068 'arXiv 2610.14754 abstract (GateSight)'. 같은 날 이전 게이트의 'SnapKV-D Qwen3.5 quantization decode token retention matched bytes 8-bit hybrid reasoning' 및 BreadthKV Appendix B 원문 확인 재사용. 수정 추가분 검색 'Qwen3.5-4B RULER decode-only eviction prompt protected 8-bit quantized KV cache SnapKV-D 16K', 'BreadthKV RULER decode only 8-bit g128 KV eviction protected prompt long input Qwen3.5'."
  nearest: "arXiv:2610.05685v1 BreadthKV §3 Eq.1, §5.1 Table 2, §5.2–5.3, Appendix B Dev results 및 Test results; arXiv:2610.14754v2 GateSight; E-0111 closed kill audit pass, O-new-1..3, E-0097 audited kill G-0171, E-0113 running engineering readiness."
  shown: "BreadthKV의 dense 3개 모델에서 보정된 혼합 방식이 512/1024 FP16 토큰 상당 예산의 순수 SnapKV-D보다 17/18 우세했다. R1-Qwen AIME24 개발 최적 폭은 예산 256/512/1024/2048에서 2/3/4/8비트였다. GateSight는 다른 하이브리드 모델의 보존 비율 비교다. E-0111은 144.83 MB에서 PK 대비 늦은 상태 전환을 폐기했다. 어느 결과도 수정본의 여섯 퇴출 구성 대 PK 비교를 결정하지 않는다."
  open: "Qwen3.5-4B W4, FP32 상태, 144.83 MB, 1086개 MATH 문항, 16K 상한에서 시험한 여섯 퇴출 구성 중 PK 대비 3%p 이상 개선되는 구성이 있는가."
  reason: "이전 Codex 반론인 8비트 누락과 dense 단조 정렬 가정은 해소됐다. Claude 반론인 보정 실패에 의한 잘못된 KILL도 모든 유효 팔의 동시 상한을 요구하여 해소됐다. 여섯 PK 대비 쌍이 사전 지정됐으며 기존 ordering 주장은 철회됐다. created by this revision, 독립적 기각 사유: 'The repair therefore decides the recipe, which does not depend on the cause.' 및 'The hybrid-versus-dense ordering question is not claimed here.'에 따라 남은 결정은 기존 구성의 배포 선택이다. PK/b2/b3/b4/b8/b16=73.6/71/74/78/83/65에서 b8 선택은 올바르지만 두 경쟁 설명 모두 같은 결정을 허용한다. 새로운 배분 원리나 방법을 판정하지 않는다. created by this revision, 추가 설계 문제: 'If a second qualified arm's paired difference from the top arm has a 95% interval containing 0, ship the one with the simpler path.'에서 R-KV +6.0, SnapKV-D +3.2, 직접 차이 +2.8 [-0.2,+5.8]이면 상당한 손실을 배제하지 못해도 SnapKV-D를 선택한다. 여섯 PK 대비 검정은 팔 사이의 동등성을 보장하지 않는다. 1086개 문항, 기존 대응 분산으로 추정한 보수적 동시 반폭 약 1.88–2.29%p, RULER 포함 약 34 GPU-h로 정밀도·비용 기각은 아니다."
  contribution: "고정된 한 모델과 한 예산에서 기존 여섯 퇴출 구성 중 PK를 대체할 구성을 선택한다. 유효한 패배는 시험한 구성들을 해당 배포 조건에서 제외한다. 원래의 정밀도·보존량 원리에 관한 결론은 수정본에서 철회됐다."
  repair: "기존 구성 선택을 넘어서는 연구 질문을 복원한다. 예산 의존적 dense 설명과 구별 가능한 배분 원리의 예측을 시험하거나, 관측된 실패에서 도출한 새로운 배분 방법이 가장 강한 기존 방법을 동일 비용에서 이기는지 판정해야 한다. 배포 선택 규칙에서는 단순한 방법이 감수할 수 있는 손실을 명시하고 대응 비열등성으로 확인한다. 현재 수정본은 마지막 수리에서 질문 자체가 축소되어 같은 결정과 경쟁 설명을 유지하는 규칙 수정만으로 가치 기준을 충족할 수 없다."
  accept_if: ""
```