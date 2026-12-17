```result_reading
shows:
  - "observation: p3에서 replay/one-step 가격비의 head 중앙값은 2비트 0.372%, 3비트 0.747%였다. 같은 768개 head에서 gate 예측 1−a²와 비교한 log10(측정/예측)의 중앙값은 −1.62와 −1.36으로, 각각 약 42배와 23배 작았다. 사분위 범위는 [−2.17, −1.23], [−1.78, −0.95]였다. Spearman은 0.828과 0.862였다. 가격은 p1의 기존 8개 trace에서 왔고 p3의 SE는 보고되지 않았다."
  - "observation: 폭에 무관한 gate 예측과 달리, 같은 head에서 3비트 가격비를 2비트 가격비로 나눈 값의 중앙값은 2.1배(IQR 1.46–3.05)였고 89%에서 1을 넘었다. 기존 8개 trace와 768개 head의 기술통계이며, 독립 head 표본으로 계산한 불확실성은 없다."
  - "observation: 층 21 h1/h29의 가격비를 다시 나누면 2·3비트에서 0.0024와 0.0092였다. gate 예측 0.091보다 작았다. 두 값 모두 검토의 상한 약 0.23 아래였지만, 각 head의 개별 가격비는 gate 예측보다 18–690배 작았다. 같은 8개 trace에서 얻은 지정 두 head의 비교이며 SE는 보고되지 않았다."
  - "observation: p3에서 4개 head의 2비트 가격비가 2×10³–6×10¹²였고 전체 head 가격 합의 비는 5.7×10⁸이었다. 3비트에서도 비가 1을 넘는 head가 4개였다. 8개 trace의 집계이며 trace별 재현성과 SE는 보고되지 않았다. head 중앙값은 이 꼬리를 가린다."
  - "observation: p1에서 replay와 one-step의 전체 head 순위는 2·3비트 Spearman 0.9489와 0.9506이었다(8개 trace 부트스트랩 95% CI [0.946, 0.951], [0.949, 0.952]). 두 폭의 전체 순위 일치도 차이는 입증되지 않았다. 층 6–11에서는 상위 39개 중 각각 28.2%, 33.3%가 교체됐다."
  - "observation: p2의 층 21 고정 배경에서 3↔4비트 교환 35개 중 단독 층 출력 마진은 전체 층 출력 변화와 34개에서 같은 부호였고, state-read 마진은 22개에서 같았다. 같은 8개 trace에서 얻은 head 공유 교환의 개수다. 전체 모델 JSD에서 X1은 +9.9×10⁻⁵(4/4 trace에서 악화, 블록 95% CI [+9.0, +11.7]×10⁻⁵)였고, X2는 −4.9×10⁻⁶(4개 중 3개 개선, 블록 CI [−9.2, −1.0]×10⁻⁶)이었다. X2의 trace 단위 t≈−1.3이므로 개선은 입증되지 않았다."
does_not_show:
  - "A6 기각 또는 확인 | p3의 분자는 PW를 유지한 replay의 q 방향 누적 오차 에너지이고, 분모는 PW 큐를 뺀 FP32 snapshot 반올림 잔차를 전파한 q 방향 누적 에너지다. 두 경로에서 주입원과 큐 처리가 함께 달라진다. 같은 adjoint로 가중한 snapshot 모멘트와 이전 오차·혁신 내적은 저장되지 않았다."
  - "gate 또는 stuck-cell의 인과 효과 | gate는 W16 BF16 teacher-forcing의 prompt 포함 24개 trace에서 계산했고 replay 가격은 W4 AWQ FP32의 8개 decode trace에서 얻었다. 가중치 정밀도, 산술 경로, trace와 토큰 구간이 함께 달라진다. WikiText gate에서도 큰 잔차가 남았으나 W4의 같은 토큰 gate는 확인하지 않았다. stuck 비율의 부분 Spearman −0.01/−0.05는 감쇠 순위를 조건으로 한 연관이며, stuck 현상의 인과 기여는 미확인이다."
  - "새 가격의 우월성 또는 정해진 4↔6비트 교환 예측 | p3의 2·3비트 read 가격은 Eq. 8 비용과 단위가 다르다. p2의 층 21은 불일치가 가장 많은 층으로 선택됐고, JSD까지 간 두 교환에서는 두 proxy가 같은 부호였다. SRP-1의 지정 4↔6비트 예측도 2K Eq. 8과 같은 폭을 선택한다."
  - "4개 이상치의 원인 또는 보편적인 저비트 불안정성 | E-0140과 개별 head의 일치는 미확인이다. E-0142의 FF−QQ +29.9%p(107개 MATH 문항, 201개 trace, seed 6–7, 문항 군집 95% CI [+22.6, +37.1])는 4,096 토큰 시점의 state와 이후 write-back 정밀도를 동시에 바꾼 결과다. KV는 QQ 경로의 K3였고 FF의 state 메모리도 늘었다. 원래 배치와 64토큰이 일치한 비율은 17%였다."
  - "공유 메모리 예산의 최적 KV:state split 또는 D1/D3 통과 | p3는 고정 K3의 state 진단이다. KV 비용과 state 비용을 연결하는 검증된 품질 단위, 동일 실측 peak의 원본 및 강한 기준선 비교, Suite v1의 장생성·장입력, packed 처리량이 없다. FP32 state replay 참조는 원래의 비수정 모델 전체를 평가한 결과와 구별해야 한다."
fixed_untested:
  - {setting: "Qwen3.5-4B W4 AWQ, K3 KIVI g128+Hadamard, GGA+PW FP8 큐 8, FP32 고정 입력의 head별 열린 루프와 토큰별 재반올림", fixed_in: "p1에서 고정, p3에서 그대로 재사용", conclusion_rests_on_it: true}
  - {setting: "층 21의 A 계획 배경, 층 출력 Euclidean 제곱오차, 전체 JSD의 128토큰 chunk와 FP32 teacher", fixed_in: "p2", conclusion_rests_on_it: true}
  - {setting: "C_ce24의 W16 BF16 gate와 prompt 포함 기하평균. WikiText gate로는 민감도를 봤으나 동일 W4 decode 토큰·전파 방향의 수명은 미확인", fixed_in: "p3", conclusion_rests_on_it: true}
how_sure: "p3는 개발용 8개 replay trace의 오프라인 재분석 1회로 신규 seed나 유보 trace가 없다. 768개 head는 같은 trace와 층을 공유한다. p1은 FP32 자체 대조 최대차 0과 vLLM 상태 대조를 보고했고 p2는 출력 합산 상대오차 ≤2.7×10⁻⁵를 보고했다. 패킷에 있는 요약과 검토 기록을 읽었다. 원자료 prices.npz, gate 텐서, gram.npz, ana.json, 실행 코드, trace manifest, 저장되지 않은 가중 교차항, 외부 논문 원문은 독립적으로 확인하지 못했다."
answers_request: "narrower — D-138의 '실험은 모델링에 필요하면 해'에 맞는 가정 점검이다. 기존 요약값으로 특정 decay 대입식을 점검했다. G-32/G-46의 검토된 모델 전체나 G-80/G-81의 최신 state 모델 대비 개선을 달성하는 검증은 아니다. D-126의 'every plan = ONE joint KV x state plan' 및 동일 codec·bytes의 state contest에 해당하는 비교도 수행하지 않았다."
analysis: "스칼라 정상상태에서 V=E[e²], C=E[e_prev ξ]이면 E[ξ²]=(1−a²)V−2aC다. A6는 같은 민감도 가중에서 C=0과 V=E[η²]를 요구한다. p3의 분모 D1은 η를 전파한 값이다. 일정한 a의 스칼라 계에서 D1²는 비상관 η라면 E[η²]/(1−a²), 일정한 방향의 η라면 E[η²]/(1−a)²까지 된다. 따라서 A6의 모멘트 등식이 성립해도 분모의 시간 상관만으로 측정비/예측비가 (1−a)/(1+a)까지 작아질 수 있다. 실제 GDN에서는 q와 erase가 시간에 따라 변하므로 전파된 항의 제곱합, 부호 있는 시간 교차항, prefill 초기오차를 계산식에 남겨야 한다. srp1 §8.3은 이미 p1 집계가 A6의 혁신 통계와 다르다고 명시했다. p3 brief는 review_3의 대용 비교를 직접 점검으로 채택하면서 이 구분을 놓쳤다. PACE와 STEPQuant는 기하 수명 근사를 이미 제공하고, LoReS는 고정 전파와 조건부 불편 반올림에서 시간 교차항이 사라지는 조건을 준다. 결정적 PW에는 그 조건이 보장되지 않는다. frontier의 GGA+PW는 4B에서 5.784 bits/value로 69.83%, STEP+PW는 5.790 bits/value로 63.67%였다. 이 비교는 강한 기준선을 지정하며 p3의 분모나 A6를 검증하지 않는다. cak1의 공통-prefix 조건부 손실 모델도 read 에너지를 Eq. 8 또는 생성 정확도로 바꿔 주지 않는다."
variants: {question: "저비트에서 실제 codec replay가 snapshot 주입을 전파한 가격에 비해 어떤 추가 정보를 주는가", probes: ["p1: 동일 head·readout에서 주입 경로를 바꿔 순위와 크기를 비교", "p3: 같은 가격 배열에 head decay 정규화를 적용해 차이를 설명할 수 있는지 비교"], count: 2}
next:
  hypothesis: "작은 가격비의 주된 원인은 one-step snapshot 잔차의 같은 방향 누적이다. 이 경우 실제 replay의 snapshot 대비 모멘트가 비슷해도 분모의 양의 시간 교차항이 커진다."
  strongest_alternative: "PW를 포함한 실제 저장 경로가 replay 오차 모멘트를 snapshot보다 작게 만든다. 이 경우 one-step 시간 교차항을 제거해도 모멘트 격차가 남는다. W16 평균 gate를 사용한 효과는 동일 W4 전파 연산자를 쓰면 따로 제거할 수 있다."
  first_step: "p1의 두 가격과 p2 Gram이 보존하는 항을 기준으로 식을 닫는다. 같은 가격 집계를 만드는 분모 교차항 우세 모형과 분자 모멘트 격차 우세 모형을 각각 구성하고, 어느 가중 합이 두 모형을 구분하는지 도출한다. 기존 층 21 h1/h29의 네 가격과 이상치에는 이 식이 요구하는 부호와 크기만 대입한다."
  design: "한 번의 원인 분석 노트에서 같은 토큰·전파·readout으로 실제 ξ와 snapshot η 각각의 전파 대각 에너지, 부호 있는 시간 교차항, 초기 prefill 기여를 분리한다. 별도로 p4의 지정 h1/h29 4↔6비트, 동일 2K adjoint에서 A6의 두 모멘트에 필요한 최소 가중 집계를 명시한다. p4의 완전한 창과 잘린 창을 구별하고, 그 집계가 Eq. 8과 다른 폭 결정을 만들 수 있는 조건을 식으로 제시한다."
  outcomes: "분모 교차항이 지배적이면 독립주입 수명 해석을 제거하고 Eq. 8과 같은 adjoint에서만 실제 주입 비용을 비교한다 | 분자 모멘트 격차가 지배적이면 폭 공통 수명 보정을 철회하고 실제 codec 상태의 가중 모멘트를 모형에 남긴다 | 저장 집계에서 둘을 구별할 수 없으면 필요한 항과 비식별성을 기록하고 기존 Eq. 8 결정을 유지한다."
  stop_if: "두 모형이 같은 저장 집계를 만들 수 있다는 것이 확인되고, 검토된 4↔6비트 예에서 허용되는 보정이 실제 폭 선택을 바꾼다는 근거가 없으면 이 가격의 채택 검증을 종료한다."
  cancels_later_if: "같은 adjoint에서 Eq. 8과 다른 사전 폭 선택을 지정할 수 없거나, 그 선택이 교차항과 잘린 창의 불확실성 안에서 뒤집히면 GPU replay와 전체 벤치마크 평가를 생략한다."
derivation: "srp1 A6는 inconclusive. p3는 사용한 gate로 q 방향 누적 에너지비를 1−a²로 예측하는 대용식과 크게 어긋났다. 지정 4·6비트의 동일 adjoint 모멘트 일치 및 혁신 직교성은 미측정이다. A5의 adjoint 수명과 A6의 오차 전파 계수를 동일시하는 가정도 미확인이다. earlier/p2의 nsm1 A7은 층 21 A 배경에서 교차항 억제에는 제한적 지지를 주지만 층 공통 배율은 지지하지 않는다. 조건부 유도 자체의 판정은 유지된다."
```