```result_reading
shows:
  - "observation: 7 MB 상태 계획 21개, 공통 480개 (문항, 시드) 셀의 210쌍에서 live C_w의 정확도 차이와의 Spearman은 0.681, 계획 bootstrap 95% CI [0.474, 0.816], 계획 하나씩 제외 시 0.653–0.730이다. Eq. 8 2K는 0.638 [0.436, 0.795]이다. 대응 차이 +0.043 [-0.070, +0.126]으로 개선은 입증되지 않았다. 사전 판정은 미결이며 같은 자료에서 새 변형을 시도하지 않는다."
  - "observation: 같은 210쌍에서 비가중 C는 0.482 [0.184, 0.696], C_w와의 대응 차이는 +0.199 [-0.076, +0.524]이다. 전체 시퀀스 gradient는 0.677 [0.444, 0.835]이다. 가중치의 이득과 token-local gradient의 이득 모두 확인되지 않았다. 후자의 대응 차이 CI는 없다."
  - "observation: 정확도 차이의 부호 일치율은 C_w 75.2%, Eq. 8 2K 76.2%, 전체 gradient 76.7%이다. 정확도 차이 10%p 이상인 109쌍에서 C_w가 틀린 12쌍 중 9쌍은 Eq. 8도 틀렸다. 0–2%p인 21쌍은 57% 대 62%, 2–6%p인 48쌍은 56% 대 69%, 15%p 이상인 73쌍은 90% 대 82%이다. 구간별 대응 CI가 없어 기술적 차이만 확인된다."
  - "observation: Eq. 8로 만든 계획을 모두 제외한 10개 계획 45쌍에서 C_w 0.628, Eq. 8 2K 0.684, Eq. 8 16K 0.723, 장기기억 폭 규칙 0.792이다. E-0153 p4에서 이 부분집합은 완벽한 점수도 검출 확률 0.77에 그쳤다. 어떤 점수의 우위도 확인되지 않았다."
  - "observation: WikiText-2 train의 서로 겹치지 않는 16,384토큰 스트림 4개에서 C_w의 개별 Spearman은 0.651/0.726/0.683/0.586이다. 세 가지 2대2 분할의 순위 상관은 0.833–0.897, 평균 0.863, Spearman–Brown 추정치는 0.927이다. 비가중 C 0.442, 전체 gradient 0.990, Eq. 8 16K 0.998과 비교된다. 분할은 독립 반복이 아니다."
  - "observation: 21계획 × 4스트림에서 상위 두 토큰의 C_w 비중은 평균 51.4%, 범위 11.6–89.9%이다. 스트림 0에서는 21개 계획 모두 같은 두 위치가 지배한다. 첫 6층의 비중은 C_w 60%, C 2%이고 마지막 6층은 각각 14%, 76%이다. 이 집계에는 별도 SE가 없다."
  - "observation: 스트림 0의 원본과 세 입력 교란에서 P50D7−G7k3 비용 차이는 평균 −3.92, SD 1.96으로 네 번 모두 음수다. 큰 쪽 단일 계획 SD의 두 배는 4.10으로 평균 차이보다 크다. 가까운 P50D7−P50DG7은 −2.07/+0.66/−0.91/+1.16으로 부호가 바뀐다. 동일 실행 반복의 배열 차이와 참조 자체 비용은 0으로 보고됐다."
  - "observation: 보고된 dispatch는 최초 16토큰 MODE 0 이후 1,023개 16토큰 구간에 토큰별 replay와 queue carry를 사용했다. 96토큰 검증에서 6위치 × 24층의 token-local gradient 상대오차 최대값은 3.9e−6이다. 이는 해당 구현과 짧은 검증 범위의 결과다."
does_not_show:
  - "C_w가 Eq. 8보다 우수하거나 동등하다는 결론 | 대응 CI가 0을 포함한다. 0.91과 +0.27은 관측 CI 상한도 넘지만 0.64 이하의 폐기 조건에도 해당하지 않는다."
  - "live 재양자화가 개선의 원인이라는 결론 | clean-snapshot 대조군이 빠졌다. Eq. 8 2K와 비교하면 비용 정의, W4/W16, 데이터 구간, 길이와 실행 경로가 함께 변한다. Eq. 8 16K도 W16이다. 두 Eq. 8 표 사이에도 길이와 표본 구성이 함께 변한다."
  - "실제 K3 경로의 정확한 손실 민감도 | delta는 vLLM W4/K3, g는 HF W4/fp KV에서 얻었다. 참조는 W4/K3에 FP32 상태를 둔 시스템이다. 원본 bf16 모델이나 bf16 KV의 A0 대비 총손실을 측정하지 않았다."
  - "범용 텍스트의 고정 입력 점수가 생성 정확도를 설명한다는 결론 | teacher forcing에서 얻은 비용과 과거 생성 정확도의 상관이다. 생성 중 접두사 분기, 실패 유형, 장문 길이별 효과 및 손실 크기의 보정은 확인되지 않았다."
  - "두 토큰 집중이 오순위의 원인이라는 결론 | 계획별 절대 비용의 집중과 계획 간 비용 차이의 집중은 다르다. 공통 성분은 차분에서 상쇄될 수 있다."
  - "새로운 정확도 승리 또는 선택기 검증 | 기존 개발 아카이브이며 21개 중 11개가 Eq. 8 기반이다. 210쌍은 독립 표본이 아니다. 계획별 표의 자체 셀 평균도 공통 셀 판정과 다르다. 사후 부분집합 최고점은 확인 결과가 아니다."
  - "공동 KV·상태 배분과 배포 목표 달성 | K3 고정의 단일 상태 예산이다. KV와 상태의 공통 비용 단위, 실제 peak memory, 가변 길이·예산에서의 최적 분할, 동일 codec·bytes의 DP 대 GGA+PW, 고정 분할 및 최신 방법과의 경쟁은 미검증이다. 측정 경로 108 tok/s는 packed 생성 엔진의 6,000 tok/s 검증이 아니다."
  - "모든 누적 readout 비용이 실패한다는 결론 | 이 정의와 이 자료에서 예상한 개선이 관측되지 않았다. 일반적 불가능성은 도출되지 않는다."
fixed_untested:
  - {setting: "Qwen3.5-4B AWQ W4, 고정 K3, FP32 상태 참조, GGA+PW 실행 경로", fixed_in: "rwe1 및 E-0154 p1", conclusion_rests_on_it: true}
  - {setting: "7 MB 부근의 잠긴 21개 계획과 120문항 × 4시드 공통 셀, Eq. 8 기반 계획 11개", fixed_in: "E-0153 p3/p4", conclusion_rests_on_it: true}
  - {setting: "WikiText-2 train, 16,384토큰 teacher forcing, 16토큰 prompt와 stride 16 replay", fixed_in: "E-0154 p1 brief 및 실행 harness", conclusion_rests_on_it: true}
  - {setting: "HF fp KV gradient와 vLLM K3 출력의 결합, 층별 투영을 제곱한 뒤 합산", fixed_in: "E-0154 p1 brief 및 실행", conclusion_rests_on_it: true}
how_sure: "개발 자료의 회고적 판정이다. 새 텍스트 스트림 시드는 154000–154003이며 21계획 × 4스트림을 실행했다. 정확도는 기존 120문항 × 4시드이다. 계획 bootstrap은 문항·스트림·작업 전체의 불확실성을 함께 추정하지 않는다. E-0153 p4의 문항 반분 상관 0.957과 시드 반분 0.972는 같은 자료 내부의 반복성이다. 최종 freeze 전에 스트림 0 정확도를 이미 열어 사전 절차를 위반했고, 이후 변경이 없었다는 실행자 보고가 있다. smoke 통과도 비교할 spread의 선택에 따라 달라진다. 결과 JSON과 보고 수치는 대조했으나 원시 배열, freeze 본문과 해시 재계산, lock, dispatch trace, 실행 로그, 독립 released 구현 대조는 확인할 수 없었다. 독립 감사 완료로 보지 않는다."
answers_request: "narrower: G-80의 상태 비용 후보 하나에 대한 순위·부호 예측 검사는 수행했다. D-144의 'ONE joint KV x state plan', 'shared budget, best KV:state split moves with memory/length', '128-tok chunks via real cache path, teacher bf16 Qwen3.5-4B', 'state contest our DP vs GGA+PW rule, same codec+bytes'까지 답하지 않는다. 128토큰별 집계와 실제 128토큰 요청 경로는 구별해야 한다. D-143의 'forecasts frozen first, held-out exchanges/plans, sign accuracy/rank corr/calibration vs measured' 중 새 계획 검증과 크기 보정은 남아 있다. MATH·ZebraLogic의 새 문항과 16,384 생성 상한별 판정, HELMET/LBv2/RULER-hard 장문 입력 판정도 없다."
analysis: "x_Plt=(g_ltᵀδ_Plt)²이면 D_AB=Σ_lt(x_Alt−x_Blt)/T=Σ_lt[g_ltᵀ(δ_A−δ_B)][g_ltᵀ(δ_A+δ_B)]/T이다. 따라서 큰 g와 큰 절대 기여만으로 오순위의 원인을 판정할 수 없다. 또 Σ_l s_l²는 (Σ_l s_l)²의 층간 교차항을 생략하며 live δ에는 상류 변화도 포함된다. 이 점수에서 생성 정확도 순서가 자동으로 나오지 않는다. 독립적인 고전적 측정오차를 가정한 감쇠 보정도 0.681/√(0.927×0.978)≈0.715로 0.91에 못 미친다. 이는 Spearman에 대한 근사이며 상한 증명이 아니다. STEPQuant는 고정 입력 누적 readout과 시간 교차항, GGA는 writeback adjoint와 snapshot 비용, PACE는 독립 주입 가정의 cadence 효과를 이미 다룬다. cak1은 공통 접두사 손실의 상호작용을, rwe1은 clamped 합성과 순서 전이 조건을 준다. 어느 것도 이 live 정확도 상관을 결정하지 않으므로 p1의 핵심 측정은 중복이 아니다. 남은 첫 질문은 극단 토큰이 실제 계획 차이의 부호까지 지배하는가이다."
variants:
  question: "7 MB 부근에서 Eq. 8을 대체할 상태 비용이 계획 간 정확도 차이를 더 잘 예측하는가?"
  probes:
    - "E-0152 p1–p5: 광범위 계획과 7 MB 부근에서 상태 비용 예측을 점검한 계열. related.md의 요약만으로 개별 설정 변경 횟수는 확인 불가."
    - "E-0139 p4: clamped replay와 one-step 비용의 지정 교환 비교. 앞선 p1–p3의 개별 변경 여부는 확인 불가."
    - "E-0154 p1: live 누적 readout, 민감도 가중 및 16K 비교."
  count: 3
next:
  hypothesis: "드문 큰 gradient의 공통 위치가 계획 간 차이에도 큰 비대칭을 만들어 C_w의 주요 오순위를 일으킨다."
  design: "기존 cw 배열만으로 영향도 분해를 한 번 수행한다. 각 스트림에서 계획별 상위 두 위치의 출현 빈도로 공통 두 위치를 정확도와 무관하게 고정한다. 각 계획쌍의 원래 비용 차이 D를 그 위치의 기여 H와 나머지 R로 정확히 분해한다. 10%p 이상 109쌍에서 오판 12쌍과 정판 97쌍의 sign(D)≠sign(R) 빈도, H와 R의 방향, 스트림별 기여를 대조한다. 계획 단위 재표집으로 두 집단의 부호 변경률 차이를 표시한다. 이는 영향도 진단에 한정하고 R을 새 선택 점수로 채택하거나 조정하지 않는다."
  strongest_alternative: "극단 위치가 대부분 공통으로 상쇄되고 나머지 위치에서도 같은 오순위가 유지된다. 이 경우 generic-text 국소 제곱 비용과 생성 판정 사이의 구조적 불일치가 남는다. Eq. 8과 공유한 오판 9쌍이 특히 중요한 대조다."
  outcomes: "오판에서만 H가 부호를 뒤집는 현상이 뚜렷하고 여러 계획에 걸쳐 유지되면 강건통계의 영향함수 관점에서 제곱 민감도의 유한표본 지배 조건을 유도한다. R에서도 오판이 유지되면 극단 토큰 설명을 접고 공통 접두사 국소 비용이 생성 결정에 전달되는 조건의 유도로 돌아간다. 불확실하면 원인을 미결로 남긴다."
  stop_if: "오판과 정판의 영향 차이가 불분명하거나 한 계획에만 의존하면 집중도 설명에 근거한 점수 개발을 중단한다."
  first_step: "P73HX0와 P73HX1017의 23.3%p 역전부터 분해한다. 보고된 반올림 비용으로 A−B는 스트림별 −2.15/+0.02/+0.57/+0.04이고 평균은 −0.38이다. 스트림 0의 공통 위치 13698과 15900이 그 역전을 설명하는지 기존 배열에서 확인한다."
  cancels_later_if: "공통 위치가 차분에서 상쇄되면 해당 기전의 후속 개발을 취소한다. 어떤 결과에서도 현재 점수의 새 archive 변형과 전체 벤치마크 평가는 진행하지 않는다."
derivation: "rwe1 A3: 최초 MODE 0 prefill에는 보고된 trace가 부합한다. 이후 1,023개 구간을 각각 말단 MODE 0 저장 한 번으로 취급하는 적용은 위배된다. 실제로는 동일 slot을 이월하면서 내부에서 토큰별 replay가 일어난다. A3의 실제 prefill에 한정된 조건부 공식은 유지되며 이 경로에는 decode 사건 목록을 써야 한다. clamped→live 순서 전이 및 clean 대비 우위는 미검증이다."
forecast: "frozen: Prediction: C_w reaches Spearman >= 0.91 on the 210 pairs and beats Eq. 8 2K by >= +0.27 (judgment, no derived number) vs Eq. 8 2K 0.638 and the long-memory rule 0.381 (measured, E-0153 p4); strongest alternative: C_w stays within 0.15 of Eq. 8 2K or the unweighted error does as well | observed: 0.681454, +0.043273, Eq. 8 0.638181, width 0.381034, C 0.482203 | error ours / rival: 목표 하한보다 각각 0.228546, 0.226727 부족하다. 기존 두 기준값의 재현 오차는 반올림 수준인 +0.000181, +0.000034이다. 경쟁 가설의 ±0.15 범위 안에 대응 CI 전체가 들어간다. 비가중 동등성은 미결이다. | survives / changes: 수치 예측은 판단으로 정한 값이라 rwe1의 조건부 정리가 반박된 것은 아니다. +0.27은 검출력 설계에서 왔으며 기전이 예측한 효과량이 아니다. | design next: Eq. 8을 잠정 비교 기준으로 유지하고 C_w의 선택기 승격과 새 벤치마크 평가를 보류한다."
math_step: "D1-math G-80 상태 비용: 실제 사건열에서 직접 측정한 live C_w가 같은 예산의 계획 순서를 충분히 개선한다는 경험적 단계는 미결이며 사전 목표는 빗나갔다. derived: 고정 입력에서의 signed head 합성, cadence 보정과 순서 보존 조건, 위의 쌍별 영향도 분해가 성립한다. fitted: p1에서 새로 적합한 계수는 없다. p4의 0.956 반분 예측과 0.989 외삽 천장은 자료 기반 기준이다. assumed: fp KV gradient의 K3 적용, 국소 제곱합의 생성 정확도 전이, 범용 텍스트 대표성 및 독립 오차 근사이다. live 상태의 상호작용을 헤드별 가격으로 환원하는 단계, 재귀 주입의 추가 가치, KV와의 공통 단위 및 공동 최적화는 열려 있다. variants의 3은 확인 가능한 비교 계열의 보수적 집계이며 개별 probe의 정확한 총수는 제공 요약으로 확정할 수 없다. E-0153 p3/p4의 잠금·검출력 검사와 E-0128 p74의 경로 검증은 제외했다."
```