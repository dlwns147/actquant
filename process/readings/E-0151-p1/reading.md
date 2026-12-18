```result_reading
shows:
  - "observation: E-0149의 같은 16,384토큰 문서에서 보정 구간을 뺀 위치 2,049–16,384의 평균 JSD는 K3V3 4.08e-3, 홀수 풀어텐션 층의 K4V2 혼합 6.56e-3 nats였다. 혼합−균일 차이는 +2.49e-3 nats, 문서 내 1,024토큰 블록 14개 기준 95% CI [+2.06,+2.94]e-3였다. 전체 16,384토큰에서 얻은 E-0149의 +2.28e-3 [+1.83,+2.76]e-3와 방향이 같다. 두 구간은 같은 문서와 시드 1개를 공유한다."
  - "observation: K3V3와 15개 교환의 비교에서 JSD가 증가한 교환은 14개였다. 유일한 감소 X09는 −0.077e-3 nats이며 개별 교환의 CI가 없어 개선은 입증되지 않았다. 항상 증가로 예측해도 14/15다. 부호 적중 수와 보고된 95% 이항 CI는 C_diag와 G 각각 14/15 [0.68,1.00], C_joint 7/15 [0.21,0.73], KVTuner e_o 12/15 [0.52,0.96], DEFECT 키 점수 8/15 [0.27,0.79]였다. DEFECT의 V 전용 교환 4개 동률은 오답으로 집계됐다."
  - "observation: 균일 계획을 포함한 16개 계획의 Spearman ρ와 문서 내 블록 부트스트랩 95% CI는 G 0.55 [0.48,0.69], DEFECT 0.53 [0.39,0.59], C_joint 0.49 [0.30,0.54], C_diag 0.43 [0.34,0.56], e_o −0.19 [−0.27,−0.01]였다. 사전 부호·순위 판정의 동시 통과는 C_diag와 G뿐이다. 두 모델의 부호 적중 수가 같고 ρ 차이의 짝지은 CI가 없어 G의 우위는 입증되지 않았다. C_joint는 C_diag보다 부호를 덜 맞혔고 ρ 점추정치는 더 높았다."
  - "observation: 같은 보정 구간의 K3V3 shadow에서 전체 크기 섭동의 JSD는 6.41e-3 nats, 국소 C_joint는 41.48e-3으로 약 6.5배 차이였다. 혼합 계획의 국소 C는 차분 간격 0.005와 0.01에서 각각 0.0697과 0.0689였다. 전체 크기 shadow JSD의 16계획 순위는 ρ=0.38 [0.25,0.53]이었다. 크기 오차의 원인을 포화 하나로 특정할 근거는 없다."
does_not_show:
  - "K를 4비트로 올리는 효과나 V를 2비트로 내리는 효과 각각 | 혼합 팔은 홀수 층에서 두 폭을 함께 바꾸고, 개별 교환도 한 단위를 올리면서 다른 단위를 내린다. 교차항을 넣으면 순위가 개선된다는 주장도 이 부호·순위 비교로 입증되지 않았다."
  - "국소 근사 오차와 실제 재생 조건의 영향 중 어느 쪽이 순위 오류를 지배하는지 | shadow와 replay 사이에 문서 위치, fp32/bf16 계산 경로, 최근 토큰의 bf16 유지 규칙이 함께 달라진다. 전체 크기 shadow는 방금 열거한 조건들을 replay와 맞추지 않는다."
  - "원래 비수정 모델 또는 전체 어휘에 대한 품질 우위 | 모든 계획의 JSD 자체는 같은 척도로 재지만 기준은 W4 AWQ와 fp32 상태를 유지한 bf16 KV 교사이며, 측정은 교사 top-128과 꼬리 한 칸을 사용한다. G·e_o·DEFECT의 원점수는 JSD와 단위가 다르다."
  - "출판 방법 전체를 능가하거나 어떤 KV 비용 모델도 작동할 수 없다는 결론 | KVTuner는 출력 오차만, DEFECT는 키 가중만 사용했다. AATC·MultiAlloc·PM-KVQ 등의 대응 구현 및 전체 탐색·코덱 비교는 없다. X09와 G의 최고 점추정치는 개발 결과에서 골랐다."
  - "공유 예산에서의 최적 KV:상태 배분 또는 배포 개선 | 6,656 B/토큰은 장부상 KV 비용이다. 상태는 fp32 고정이며, KV와 상태 비용을 하나의 검증된 목적 단위로 환산하지 않았다. packed peak MB·처리량, 배치 변화, 16K 외 길이, 자율 장문 생성, Suite v1 정확도 및 장문 입력 무손실은 검증되지 않았다."
fixed_untested:
  - {setting: "Qwen3.5-4B, W4 AWQ, fp32 recurrent state와 bf16 KV 교사, teacher-forced replay", fixed_in: "E-0149 p1에서 설정, E-0151 p1에서 계승", conclusion_rests_on_it: true}
  - {setting: "단일 Python 매뉴얼 문서와 시드 1개, 16,384토큰, top-128+꼬리 JSD", fixed_in: "E-0149 p1과 E-0151 p1", conclusion_rests_on_it: true}
  - {setting: "g128 K/V fake quant, 2–4비트, 장부 6,656 B/토큰, K3V3 중심 교환 목록, 퇴출 없음", fixed_in: "E-0149 p1의 경로 및 E-0151 brief와 p1", conclusion_rests_on_it: true}
  - {setting: "앞 2,048토큰 HF fp32 shadow, 최근 bf16 구간 미모형화, 중심차분 t=0.01, G의 교사 표본 라벨 3세트", fixed_in: "E-0151 p1", conclusion_rests_on_it: true}
how_sure: "개발 문서 1개, replay 시드 1개, 기준과 15개 교환 및 기존 혼합 계획 비교다. 뒤 14,336토큰은 보정에서 제외됐으나 같은 문서이고 기존 혼합 쌍의 전체 구간 결과는 이미 알려져 있었다. 교환 예측의 측정 전 커밋 d8550fcb와 교사 재현·토큰 불일치·preemption 0은 결과가 보고한다. 패킷의 p1과 scores.json 수치는 대조했다. 예측 원본과 커밋 순서, 블록별 JSD, 차분 진단 로그, replay 구현과 독립 감사는 확인할 수 없었다. 블록 CI는 문서 내 변동을, 이항 CI는 이 교환 집합의 적중 불확실성을 나타내며 새 문서나 독립 교환 모집단의 재현성을 보장하지 않는다."
answers_request: "narrower: D-143의 'every model (ours,rivals,incumbent GGA Eq. 8) prediction-checked: forecasts frozen first, held-out exchanges/plans, sign accuracy/rank corr/calibration vs measured; unchecked never called \"working\"' 중 KV 점수 5개의 문서 내 동결 예측을 다뤘다. G-81의 'The short-term target is the STATE model first; KV second.'에서 요청한 상태 모델 검증은 수행하지 않았다. D-144의 'ONE joint KV x state plan (K,V per attn layer {4,3,2}; state per head group; GGA+PW codec, PW), no one-axis grid; shared budget, best KV:state split moves with memory/length'에 비해 상태·길이·KV 장부 예산을 고정한 진단이다."
analysis: "같은 기준 분포와 접두사에서 로짓 경로의 접벡터가 u이면 JSD(t)=t²uᵀ(diag p−ppᵀ)u/8+o(t²)다. 같은 경로·분포·빈을 쓰는 전체 output-Fisher는 이 C와 동일하므로 별도 경쟁자로 재측정해도 식별되는 차이가 없다. E-0151 brief는 이 동치를 피했고 유한 크기와 뒤쪽 위치로의 이전이라는 열린 문제를 측정했다. 패킷에서 이 문제를 이미 해결한 유도나 이를 무시한 brief는 확인되지 않았다. 키 전용 점수의 V 전용 교환 동률도 정의에서 따라온다. 양의 상수로 C를 재보정해도 부호와 순위는 그대로다. 보정 구간에서 전체 크기 JSD/C_joint는 균일 약 0.155, 혼합 약 0.411인데 replay JSD/C_joint는 약 0.098와 0.095다. 따라서 이 두 계획에 대해 replay에서 비슷해 보인 배율을 보정 구간의 보편 감쇠 상수로 해석할 수 없다. 남은 설계 질문은 유한 크기 곡률을 반영한 점수가 실행 경로 및 위치 변화에도 교환 순위를 식별할 수 있는가다. grounding.md가 없어 외부 최신 우위는 확인할 수 없다."
variants:
  question: "장부상 같은 KV 바이트에서 K/V 폭 계획을 비용 모델이 올바르게 순서화하는가?"
  probes: ["E-0149 p1: 균일 대비 홀수 층 K4V2 교환, 전체 16K replay로 차이와 잡음 측정. related.md의 동일 항목은 한 번만 계산.", "E-0151 p1: 단일 교환 15개와 비용 모델을 추가하고 보정 뒤 구간으로 점수 창을 변경. 일반화와 순위 오류 원인은 열린 상태."]
  count: 2
next:
  hypothesis: "같은 경로 내 유한 크기 곡률 수정으로 순위를 회복할 수 있다면 국소 C의 오차가 설계를 바꿀 수 있다."
  strongest_alternative: "위치와 실행 조건의 변화가 순위를 지배한다. 이 경우 보정 경로에서 전체 크기 JSD를 직접 써도 replay 순위로 이전되지 않는다. 관측된 shadow ρ=0.38은 현재 구현에서 이 설명과 양립하지만 위치·정밀도·지연 중 하나를 식별하지 않는다."
  design: "kvl1 저자에게 한 번의 유도 검토를 돌린다. 각 계획의 동일 접두사 JSD 경로 f(t)에 대해 f(0)=f′(0)=0일 때 f(1)=∫₀¹(1−t)f″(t)dt를 쓰고, 관측된 f(1)−C와 shadow→replay 차이를 교환 대비별로 대조한다. G와 C의 순위가 어긋나는 교환에 대해 곡률과 경로 이전 오차의 부호 및 범위로 순위가 식별되는 조건을 도출한다. 결과로부터 허용오차를 역으로 맞추지 않는다."
  outcomes: "곡률로 설명되는 대비가 있고 실행 조건의 이전 오차를 해당 간격보다 작게 제한할 수 있음 → 유한 크기 모델의 새 동결 예측을 설계 | 그 제한을 정당화할 수 없음 → prefix shadow 기반 KV 순위 모델의 채택을 중단하고, 후속 설계가 필요할 때 실제 캐시 경로에서 식별 가능한 비용부터 유도."
  stop_if: "보유 자료와 방어 가능한 가정으로 순위를 구분하는 대비가 하나도 식별되지 않으면 이 모델 계열의 판정을 보류하고 이번 호출을 종료한다."
  first_step: "scores.json의 K3V3·혼합 수치와 보고된 15개 교환의 순위로, 동일 shadow 경로에서의 유한 크기 보정과 실제 replay 이전에 필요한 보정이 단일 양의 배율과 양립하는지 종이에 확인한다. 추가 실행은 없다."
  cancels_later_if: "전체 크기 shadow가 회복한 대비가 없거나 이전 오차를 대비보다 작게 제한할 근거가 없으면 더 많은 교환 및 전체 벤치마크 평가를 취소한다."
derivation: "kvl1 A3: brief가 인용한 최저비용 점검에서 기존 두 계획의 방향은 맞았고, 현재 구현의 full-size JSD 수치 근사와 교환 부호 예측은 실패했다. 따라서 이 범위에서 크기까지 맞는 A3 해석은 위반됐고, 보정 정확도·양자화 크기·실행 차이 중 어느 조건이 실패를 일으켰는지는 불확정이다. A3 전문은 패킷에 없다. cak1 A3의 짧은 창 순위 근거를 이 16K·2비트 포함 교환으로 확장할 근거는 없으며, 조건부 국소 유도 자체는 유지된다."
forecast: "frozen: each model's forecast is written to results/forecasts.json and committed BEFORE any new JSD is computed (step 2 commit precedes step 3). 관측: 보고된 커밋 d8550fcb 이후 replay에서 K3V3/MIX/차이 = 4.08/6.56/+2.49 e-3 nats, 차이 CI [+2.06,+2.94]e-3. 이 문장은 동결 절차를 명시하며 수치 예측은 동봉 scores.json에서 확인했다. C_joint의 예측−측정 오차는 +37.40/+62.32/+24.92 e-3 nats, 대각 근사 C_diag는 +28.10/+45.12/+17.03 e-3 nats다. 관측 MIX/K3V3 비 1.61에 대해 예측 비는 C_joint 1.66, C_diag 1.61, G 1.35, e_o 1.65, DEFECT 0.60이다. 뒤 세 경쟁자의 JSD 단위 절대오차는 변환식 없이 정의되지 않는다. 기존 쌍의 방향은 DEFECT만 틀렸고 교환에서 C_joint는 7/15, G와 C_diag는 각각 14/15다. 기존 쌍의 순서와 국소 Fisher 식은 살아 있고, 유한 크기 보정과 실제 경로 이전은 저자에게 돌려보낼 단계다."
math_step: "D1 KV 수학 목표: 동일 경로의 국소 Fisher 이차형식에서 실제 폭 교환의 유한 크기 JSD와 순위로 넘어가는 단계가 열려 있다. 유도된 부분은 국소 t² 계수, 전체 output-Fisher와의 동치, 경로가 매끄러울 때의 곡률 적분 항등식이다. 측정·추정된 부분은 유한차분 계수, replay JSD와 순위, 기존 한 쌍의 경험적 배율이다. 배율은 독립 계획에 맞춰 검증한 보정식이 아니다. 가정된 부분은 앞 구간의 민감도를 뒤에 적용할 수 있다는 점과 shadow에서 생략한 실행 조건이 순위에 미치는 영향이 작다는 점이다. 현재 유도 가능한 것은 교환 대비의 부호를 보존하는 데 필요한 곡률·이전 오차 조건이며, 상태 비용 및 공동 예산의 수학 단계는 그대로 열려 있다."
```