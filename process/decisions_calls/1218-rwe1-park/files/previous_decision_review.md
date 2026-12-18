독립 판단은 rwe1의 **캐시 쓰기 주기와 live 순위 전달을 검증할 수 있도록 현재 사이클의 설계를 먼저 고치는 것**이다. 고정된 캐시 이벤트에서 폭별 sweep을 재조합하면 직접 clamped replay와 같은 \(C_w\)가 나온다는 증명은 유효하다. 지금 바뀔 수 있는 결정은 그 표로 실사용 상태 계획의 순위를 정해도 되는가이다. 먼저 허용된 stride 16–32와 128토큰 청크에서 양자화와 PW 큐 갱신이 언제 일어나는지 명시한다. 그 위에서 임계값·스케일·피벗 변경까지 포함한 순위 보존 조건을 한 차례 검토하고, 실제 계획에 적용할 만큼 좁힐 수 없으면 부호를 가르는 최소 관측을 설계한다. 이론 단계는 작성·리뷰 각 한 번이며 GPU를 쓰지 않는다. [리뷰](files/review_2.md) · [유도](files/derivation.md)

- **stride 범위.** 캡처한 입력으로 head-local 연산을 하는 것은 네트워크의 stride-1 teacher forcing과 기술적으로 구별된다. 다만 실제 codec을 토큰마다 재적용하는 로컬 sweep까지 허용된다는 기록은 없다. D-127은 길이에 관계없이 stride-1 측정을 거절했고 D-144는 16–32를 명시한다. A는 그 범위를 지킨다. B와 C의 토큰별 로컬 sweep은 적용 범위가 확인될 때까지 빼고, live teacher forcing은 허용 stride로 제한한다. [지시 기록](directives.md) · [리뷰](files/review_2.md)
- **실사용 쓰기 경로.** 정상적인 자유 생성 vLLM decode는 `fq125.apply_decode`를 매 decode step 호출하므로, stride-1 teacher forcing 없이 실사용 PW 쓰기를 관찰할 수 있다. 계획마다 생성 토큰이 달라질 수 있어 이 관측만으로 동일 prefix에서 정의된 \(C_w\) 전달을 판정할 수는 없다. 허용 stride의 live 대조는 그 stride에서의 전달을 검정한다. 실사용 cadence까지 결론을 넓히려면 별도의 연결 근거가 필요하다. [하네스 기록](files/p3.md) · [목표 합의](files/target_agreement.md)
- **중단을 결정할 단일 결과.** 사전에 동결한 동일 codec·동일 상태 저장 비트의 보류 대조에서 clamped \(C_w\)가 예측한 순서를, 같은 토큰과 같은 캐시 이벤트를 사용한 live \(C_w\)가 반대로 보이고 그 차이가 검증된 동일 계획 대조의 변동폭을 넘으면, 그 적용 범위에서 clamped \(C_w\)를 주 순위 점수로 중단한다. 반복 오차 안의 차이나 서로 다른 쓰기 주기에서 얻은 역전은 미결이다. [목표 합의](files/target_agreement.md) · [리뷰](files/review_2.md)

STEPQuant가 조건부 오차 전파식을 이미 유도했고, 기존 `cak1`이 부호 있는 교차항과 순위 보존 여유 조건을 다뤘다. 폭별 표가 직접 clamped replay를 재현하는 비교는 구현 검증이다. 방법이 이미 있다고 가정해도 남는 연구 결정은 **carry에 따라 달라지는 쓰기 오차가 clean signed propagation보다 보류 live 대비를 더 잘 예측하고, 그 차이가 Eq. 8보다 나은 계획 선택으로 이어지는가**이다. GGA+PW Eq. 8은 현행 강자다. PACE와 STEPQuant도 공개 경쟁자이며, frontier의 반올림 편향·동적 스케일 피드백 결과는 관측된 개선이 교차항 덕분이라는 해석에 대한 경쟁 설명이다. 해당 결과의 모델과 생성 조건에는 차이가 있다. [Frontier](frontier.md) · [유도](files/derivation.md)

**Portfolio.** 기록된 state 첫 시험은 E-0144·E-0146·E-0147 세 건이다. 현재 cadence 수정과 동결된 replay pilot은 같은 가설의 유효성 수정 및 판정 단계다. 근거는 합의문의 “Freeze predictions, then run the timed generic replay pilot”과 리뷰가 명시한 cache-event 결함이다. 현재 사이클의 10 GPU-h 중 기록상 7.7 GPU-h가 남았다. rwe1 객체의 새 가설 후속 두 건이 이미 소진됐는지는 패킷에서 확인할 수 없다. p1–p4를 각각 새 가설로 셀 근거도 없다. 기록된 세 건에 이어 네 번째 재량 state 첫 시험을 열기 전에는 자격을 갖춘 최장 대기 목표의 첫 시험을 우선한다. KV는 E-0137 이후 첫 시험이 없고 G-81은 state 다음으로 KV를 지정한다. 자격을 갖춘 KV 시험이 아직 없다면 다음 배치를 KV 질문에 맞춰 설계한다. [결정 기록](decision.md) · [사실](facts.md) · [헌장](CHARTER.md)

`grounding.md`, 실제 `fq125` 코드와 dispatch trace, 원본 생성·채점 및 job 로그, 인용 논문의 원문은 패킷에서 확인할 수 없었다. 따라서 허용 stride에서 실제로 일어나는 큐 동작, live 대조의 실행 가능성, GPU 비용 및 공개 결과는 제공된 기록을 근거로 판단했다. [하네스 기록](files/p3.md) · [결과 판독](files/reading.md) · [Frontier](frontier.md)

```decision_review
own: {choice: "현재 rwe1 사이클의 cadence·live 전달 설계를 수정하고, 동결한 최소 대조로 판정한다", why: "실사용 상태 계획에 clamped 순위를 쓸 수 있는지 결정한다. 먼저 GPU 없이 작성·리뷰 각 한 번으로 허용 이벤트와 순위 보존 조건을 정한다. 판별 가능한 예측과 적법한 관측이 확보되면 남은 7.7 GPU-h 안에서 최소 검증을 한다."}
ranking: [A, B, C, D, E]
reasons:
  A: "Frontier state 1위 Eq. 8을 대체할 후보의 live 순위 보존 조건을 점검한다. 작성·리뷰 각 한 번, GPU 0. 같은 가설의 유효성 수정이다. 기존 norm bound를 다시 유도하면 판단은 그대로이므로 codec 임계값을 포함한 적용 가능한 조건이나 판별 관측을 산출해야 한다."
  B: "State frontier의 live 전달을 직접 가를 수 있는 유일한 제시안이다. 캡처 코드와 추정 1–3 GPU-h가 필요하며 현 사이클의 판정 단계다. 허용 cadence를 명시하고 예측·clean rival·동일 계획 대조를 동결해야 한다. 같은 stride의 live 비교만으로 실사용 cadence까지 결론낼 수 없으며, 토큰별 live teacher forcing은 거절된 방식의 재요청이다."
  C: "State frontier에서 cadence·gradient·교차항이 Eq. 8 및 clean rival과의 순위 차이를 만드는지 좁힌다. B보다 live 실행 비용은 적지만 별도 견적은 없고 캡처 코드는 필요하다. 같은 가설의 부분 검증이다. 직접 clamped replay와 폭별 표의 일치는 구현 기준 측정이며 live 순위 도입 판단은 남는다."
  D: "잠근 21개 계획·210쌍에서 G-80 예측력을 비교한다. 계획별 점수가 아직 없어 캡처·replay 비용이 남고 신규 평가 비용은 미산정이다. 같은 가설의 소급 판정 단계이며, 약 0.91은 검출력의 운영 기준이다. live 전달을 건너뛰고 새 계획으로 가면 가장 강한 라이벌 대비 개선 원인과 실사용 적용 범위가 미결로 남는다."
  E: "Eq. 8을 유지하는 결정은 새 계산 없이 가능하다. 즉시 joint D1으로 옮기면 새 설계와 packed peak 대조에 비용이 들며 유도된 설계가 없다. 별도 deliverable의 새 작업이고 KV 단독 모델의 첫 시험을 대신할 수 없다."
violations:
  - {option: B, rule: "user scope", line: "D-144: 'Rejected: stride 1 (use 16-32)' — live arm을 토큰별 teacher-forced replay로 실행하는 경우. 캡처 입력의 head-local sweep 적용 여부는 미확인."}
  - {option: E, rule: "user scope", line: "CHARTER §1.1 G-80/G-81: 'the joint split comes after' / 'The short-term target is the STATE model first; KV second.'"}
missing:
  - "files/review_2.md와 files/target_agreement.md의 설계 수정. 허용된 fq125 이벤트를 명시하고, 동일 상태 저장 비트에서 pilot 쌍과 보류 계획의 예측을 먼저 동결한다. exact repeat와 정당화된 rounding 대조로 live 부호를 판정한다. 실사용 cadence까지 연결할 근거나 판별 관측이 없으면 이 형태는 PARK한다."
  - "files/derivation.md와 files/p4.md에서 상태 모델의 합격 경로. clean propagation, 2K·16K Eq. 8 및 긴 기억 규칙에 대해 보류 부호·순위·보정을 평가하고, 가장 강한 라이벌 대비 계획 단위 짝지은 불확실성을 보고한다. 통과하면 같은 codec·저장 비트에서 GGA+PW 대비 동결된 새 선택을 새 MATH·ZebraLogic 문항과 긴 입력으로 판정한다. 이후 D1은 같은 배치·길이의 packed peak에서 최선 static joint cell, KIVI g128, GGA+PW, PM-KVQ를 상대로 짝지은 장문 생성 우위와 긴 입력 무손실을 입증해야 한다."
  - "frontier.md의 KV 단독 모델 행. E-0137 이후 첫 시험이 없는 KV의 장문 decode 오차 누적 모델을 다음 적격 첫 시험으로 준비한다. 고정 W4에서 강한 정적·점진적 KV 라이벌과 실측 peak를 맞출 수 있는 설계가 게이트를 통과해야 한다."
```