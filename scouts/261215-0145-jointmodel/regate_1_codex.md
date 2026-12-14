```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-15 기존 검색 재사용. 'closed-form error propagation linear recurrence quantization stationary variance per-head sensitivity long horizon allocation', 'recurrent state quantization error accumulation decay time constant gated DeltaNet rounding bias', 'horizon-dependent quantization cost recurrent state decay steady-state variance bit allocation KV cache long generation 2026'. 수정으로 추가된 비교만 신규 검색. 'KV recurrent state equal split gradient sensitivity Fisher allocation GDN mixed precision hybrid quantization December 2026'."
  nearest: "arXiv:2610.39931 §4.2.1–4.2.2 및 식 8, arXiv:2611.38968 §4.5 및 관련 연구의 intra-memory allocation 논의, arXiv:2609.30950 §2–3. 내부 E-0128 p3 탐색 구현 진행, E-0121 p1 JNT running probe, E-0118 p5–6 미확정, E-0074 done/C-0157 parked."
  shown: "GGA는 상태 쓰기 오차를 미래 손실의 기울기로 가중해 헤드 정밀도를 배분한다. 4B의 GGA@4+PW-S8은 5.784비트에서 69.83%로 STEP@4+PW-S8의 63.67%를 앞섰다. HybridQuant는 §4.5에서 두 메모리 사이의 예산 문제를 정의하고 메모리 내부의 혼합 배분과 결합하는 작업을 후속 과제로 남겼다. 2609.30950은 정상상태 읽기 오차를 유도했지만 결정적 반올림의 상관 때문에 독립 잡음 모형이 배분 이득을 1.7–2.6배 과대평가하는 사례도 보고했다. E-0128은 기존 비용으로 0.08초에 전선을 구했고 E-0121의 기존 JNT는 K3-fp32를 이기지 못했다. 새 비용식은 시험하지 않았다."
  open: "같은 공동 메모리 상한에서 편향과 생성 길이를 반영한 단위 비용이 정적 최선안 및 그 비용식이 선택한 바이트 분할의 정적 배분을 이기는가. 두 비용식의 실용적 차이가 2점 이상인가."
  reason: >-
    이전 지적 중 ‘96·128 MB의 S30과 160 MB의 S20을 처음부터 제외한다’는 수정안의 ‘Static arms: K3-fp32, S20, S30, K3×S20, and S@DP’로 개발 단계에서 해소됐다. ‘전체 셀 순위상관이 −0.7보다 약해도 각 상한의 최적 셀을 정확하게 고를 수 있다’는 ‘The global ρ no longer kills anything’으로 해소됐다. [−2.4,−0.2] 반례는 ‘LB(Δ) > −2’와 ‘UB(Δ) < −2’로 해소됐다. 문제 단위 군집화, 한 상한만 다를 때 검정력 0.52, 두 비용식으로 한정한 폐기도 수용한다. 다른 심사의 환율 지적은 비벤치마크 기울기와 오차를 고정했으므로 해소됐다. 같은 손실을 쓰는 것만으로 두 근사의 정확성이 증명되지는 않지만 실제 방법 비교가 이를 시험한다. SM은 바이트 분할 진단에 적합하다.
    [still open, 단독 기각 사유] ‘바이트 분할만 바뀐 경쟁 설명도 만족시킨다’는 지적이 남는다. 수정안은 ‘S@DP is ... re-run at DP-T16K's state-byte budget with uniform K3 KV’라고 명시한다. T512+μ가 다른 상태 예산을 선택하면 그 방식의 분할에 대응하는 정적 경쟁안이 없다. 또한 균일 K3의 KV 바이트가 혼합 DP의 KV 바이트와 같다는 보장이 없다. 상한 b에서 DP의 KV·상태 비용이 (k,s)이면 이 대조군의 비용은 (k3,s)다. k3> b−s이면 실행할 수 없고, k3<k이면 같은 분할 비교가 아니다. 예컨대 기존 정적 최선 78, T16K 분할의 정적안 79, T512+μ 82.5, T512+μ 분할의 정적안 83이라면 현 규칙은 단기 DP를 채택할 수 있지만 실제 선택은 83점의 정적안이다. SM은 개발 진단에만 있어 이 반례를 막지 못한다.
    [still open] 사전 공격의 ‘결정 실험에서 빠진 가장 강한 대조군은 DP-T512+μ’에 대한 수정은 방향은 맞지만 ‘the lead DP’에 ‘Add DP-T512+μ only where its plan differs’라고 했다. 선두가 T512+μ이면 T16K가 빠져 Δ가 계산되지 않는다. 두 계획이 다르면 선두와 무관하게 두 방식이 모두 필요하다.
    [created by this revision] ‘Add the second static if its dev gap to the strongest is under 2.2 points’는 120문제의 선택 오차를 확정적 탈락으로 바꾼다. 개발에서 2.3점 뒤진 S30이 독립 판정에서 4점 앞서는 경우 기존 반례가 다시 성립한다. 개발에서 고정한 기준안에 대한 승리와 모든 적격 정적안에 대한 승리는 서로 다른 결론이다.
    [created by this revision] ‘JNT-DP: it is retired if neither new DP beats it by ≥ 1.0 pooled’는 선택 방향이 뒤집혔다. JNT 84, 새 DP 82와 81, 정적 최선 78이라면 JNT를 남겨야 한다. 또 ‘lead DP vs PK’만 장문 입력을 시험한 뒤 다른 DP를 채택하면 그 방식의 무손실 조건이 확인되지 않는다.
    [created by this revision] ‘A DP's interval crosses +3 or 0: inconclusive’는 +3.2점 [1.8,4.6]에서 WIN과 미결을 동시에 낸다. ‘d − S@DP ... upper bound < +3, S@DP ships’도 S@DP가 다른 정적안보다 낮을 때 잘못된 출시를 지시한다. 이 경우에는 적격 정적 최선안을 유지해야 한다.
    비용도 수정이 필요하다. ‘Worst case ... 12 arm-caps’와 달리 두 DP, S@DP, 다른 정적안 두 개면 최대 15 arm-cap이다. 제안의 상단 단가에서 개발 28.6, 보정 1.2, 장문 입력 2, 예비 2를 빼면 30.2 GPU-h가 남는다. 15×3×0.0029로 나누면 약 231문제이고 12 arm-cap이면 약 289문제다. 300문제를 넘기는 경우도 있으므로 모든 허용 설계가 불가능하다는 결론은 내리지 않는다. 사용 가능한 A0≥4K 훈련 문제 수와 문제별 공분산은 missing in packet이다. 이 두 사실만 확인해도 위의 비교 결함은 남으므로 PARK가 아니다.
  contribution: "승리하면 짧은 보정으로 만든 공동 오차 비용이 여러 상한에서 단순한 바이트 재분배 이상의 이득을 주는지 밝히고 생성 길이 외삽을 유지할지 결정한다. 패배하면 4B W4의 96–160 MB MATH 16K에서 이 두 비용식을 배분기로 채택하지 않고 검증된 정적 배분을 유지한다."
  repair: "각각의 서로 다른 DP 분할에서 실제 KV와 상태 바이트를 맞출 수 있는 정적 경쟁안을 정의하고, 동일 분할이 불가능하면 그 상한의 분할 효과는 미식별로 둔다. 두 DP를 선두와 무관하게 비교한다. 기존 JNT가 우세하면 유지하고 실제 채택안의 장문 입력 조건을 확인한다. 개발 탈락을 포함한 전체 경쟁군에 대해 동시 불확실성을 반영하고 실제 arm-cap 수로 64 GPU-h를 다시 계산한다."
  accept_if: ""
  design: >-
    decision: 비벤치마크 보정으로 만든 공동 비용식을 정적 배분 대신 채택할지, 장기 외삽까지 유지할지 결정한다.
    rival / controls: T16K, T512+μ, JNT, SM, K3-fp32, S20, S30, K3×S20, 서로 다른 DP 분할마다 실제 바이트를 맞춘 정적안, 장문 입력의 PK.
    contrast: 먼저 CPU에서 모든 상한의 두 전선과 실제 바이트를 확인한다. 같은 분할의 실행 가능한 정적안이 없으면 해당 분할에 대한 설명은 보류한다. 120개 개발 문제×3시드×3상한에서 같은 E125_FQ 경로로 최대 10개 방식을 비교하고 중복은 합친다. 문제 단위로 상한과 시드를 묶는다. 두 DP 중 개발 통과 후보만 HELMET json_kv 16K·32K와 RULER-hard 32K에서 PK와 비교한다. SM 차이, 후반 로짓, 종료와 루프는 별도 진단으로 남긴다.
    cost: 최대 30 arm-cap×0.65–1.06에 보정 1.2와 장문 비교 최대 4를 더해 약 24.7–37.0 GPU-h다. 같은 종류 GPU 4장을 확보하면 단순 분할 약 6.2–9.3시간이며 단계별 대기와 배치 차이는 별도다. Cycle 길이와 실제 가용 GPU는 missing in packet이다. CPU 단계에서 훈련 문제의 중복 제거 수와 개발 공분산도 확인한다.
    go if: 한 DP가 모든 적격 정적 경쟁안과 자기 분할의 정적안 대비 합산 +3점 이상, 각 상한 −2점 이상이며 장문 입력에서 PK 대비 하한 >−1.5점이고 JNT가 더 좋은 선택으로 남지 않으면 잔여 예산 안의 독립 판정으로 진행한다. Δ의 하한 >−2이면 단기 방식, 상한 <−2이면 외삽 방식에 실용적 우위를 인정한다.
    retire if: 두 비용식 모두 적격 정적 경쟁안 대비 동시 상한이 +3점 미만이면 해당 범위에서 두 비용식을 폐기한다. 같은 분할의 정적안이 충분하면 그중 가장 좋은 적격안을 남긴다.
    in between: 정적 기준을 유지하고 비용식의 우위 또는 외삽의 필요성은 미결로 둔다. 64 GPU-h를 초과하는 판정은 실행하지 않는다.

- id: "K3"
  verdict: REJECT
  class: moderate
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-14 기존 검색 재사용. 'bf16 recurrent state stochastic rounding Qwen3.5 KV cache quantization memory budget long reasoning after:2026-11-15', 'vLLM mamba_ssm_cache_dtype stochastic rounding bf16 SSM state Nemotron 3 verbosity'. 2026-12-15 기존 검색 'arXiv 2610.15139 stochastic rounding recurrent state INT4'. 수정된 fp16 설정과 헤드별 보호를 신규 검색. 'fp16 stochastic rounding GDN Qwen3.5 mixed precision heads KV budget Nemotron 3 Super LeapQuant'."
  nearest: "arXiv:2604.12374 표 9 및 Philox 선택 근거, arXiv:2609.38166 §3.2 그림 3, arXiv:2611.12127 §3·§6 및 해시 구현 부록, arXiv:2610.39931 §4.2. 내부 E-0118 p2·p3·p5 미확정, E-0121 p1 running probe, E-0100 audited hold, E-0125 실행 경로 검증."
  shown: "Nemotron 3 Super 표 9의 W16A16 LiveCodeBench에서 FP32, FP16 RN, FP16 SR(Philox 5)의 평균 길이는 21,769, 29,812, 21,392이고 정확도는 72.91, 73.24, 72.00이다. SR은 길이를 회복했지만 이 표에서 정확도를 높이지 않았다. LeapQuant §3.2의 Qwen3.5-9B PG-19 64K 상태 MSE는 BF16 SR로 3배 감소하고 16토큰마다 반올림하면 100배 감소했다. Lost in Rounding의 9B 수학 32K에서는 BF16 SR로 70.8%에서 85.6%로 회복됐다. 서로 다른 평가 지표다. E-0118의 ALL16은 128·160 MB에서 S20보다 5.8·5.6점 낮았다. 첫 심사에서 이를 bf16으로 취급한 것은 잘못이었다. 이력의 fp16 표기를 우선하며 원본 설정 파일은 이 패킷에 없다."
  open: "W4 Qwen3.5-4B의 128·160 MB 공동 상한에서 같은 상태 예산을 더 넓은 fp16 헤드 보호에 쓸 때 가장 좋은 기존 공동 배분보다 정확도가 실용적으로 높아지는가. 반올림 방식과 fp32 잔존 여부에 따라 채택이 달라지는가."
  reason: >-
    이전 지적 ‘RN을 채택한다. 채택안은 연구가 정한 +3점 기준을 통과하지 못한다’와 ‘RN이 +5점이고 SR이 +2점이면 ... 우수한 RN을 놓친다’는 ‘Pass rule, per candidate, independently’ 및 ‘If only one passes: that one ships’로 해소됐다. ‘fp32 보호가 불필요하다는 결론은 나오지 않는다’는 ‘only if ALL16-SR or ALL16-RN passes by itself’로 해소됐다. 사전 공격의 S30 누락과 K3-fp32 제외는 두 상한의 개발 경쟁군에 S20·S30·K3-fp32·K3×S20을 모두 넣어 해소했다. ‘편향 원인은 별도 진단’ 요구도 동일 헤드 배치의 평균오차·분산, 느린 헤드 개입, 후반 로짓으로 충족한다.
    가치 분쟁에 대한 판단은 moderate다. 다른 심사의 결정은 ‘4B 공동 상한에서 SR16이 fp32 보호를 대체한다’이고 근거는 ‘16비트 state의 RN 편향과 SR 해결책은 공개·운영 중이다’이다. 이 근거는 정확하다. 다만 Nemotron의 W16A16 SSM 캐시와 9B의 BF16 고정 폭 비교는 4B W4, 양자화 KV, 128·160 MB, 선택적 fp32 보호, 16K 정답률을 함께 시험하지 않았다. 두 결과 모두 공동 배분의 메뉴를 바꿀 수 있으므로 이미 결정된 문제로 볼 수 없다. 반면 ‘Step 2b (only if K1's DP is adopted)’는 현재 승패에 필요한 개입이 아니다. ‘σ term dominates stay at 4 bits’도 다른 심사가 제안한 ‘σ 항 우세 → fp32’와 다르고 증분 바이트당 오차 감소의 비교로 유도되지 않았다. 이 선택적 후속 실험을 현재 방법의 새 기여로 계산하지 않았다. 독립적인 공동 예산 교환 결정에 한해 가치를 인정한다.
    [created by this revision, 단독 기각 사유] ‘A candidate whose slice-1 estimate is < −2 at both caps is dropped’와 ‘best incumbent plus up to two surviving candidates’가 ‘simultaneous 95% upper bounds of all candidates’와 양립하지 않는다. SB20-SR, SB30-RN, ALL16-SR이 모두 살아남아 앞의 두 개만 판정되고 각각 +1, +2, 미판정 ALL16-SR이 실제 +5라면 기존안을 유지하거나 전체 메뉴를 폐기하는 결정이 뒤집힌다. 특히 fp32가 불필요하다는 유일한 생존 후보를 제외할 수 있다. 개발에서 탈락한 방식도 +3점 상한이 배제되지 않았다면 전체 폐기의 근거가 없다.
    [created by this revision] ‘This fixes the per-cap best incumbent’는 개발에서 고른 기준안과 실제 최강 경쟁안을 같은 것으로 취급한다. 160 MB에서 S20을 선택했지만 S30이 독립 문제에서 4점 앞서면 +3점 후보가 여전히 S30보다 낮다. 개발 자료에 있는 모든 기존안과의 비교를 이용해 이 불확실성을 남겨야 한다.
    [created by this revision] ‘The first decisive cap reports the measured covariance’는 두 상한의 공분산을 첫 상한만으로 측정할 수 없다. 문제별 상한 차이를 D128, D160이라 하면 평균의 분산은 (Var D128 + Var D160 + 2 Cov(D128,D160))/4이다. 두 상한을 모두 측정한 개발 자료에서 먼저 추정해야 한다. 두 후보만 판정하면 41–50 GPU-h 전망은 타당하다. 여섯 후보와 기존안 전부를 550문제로 판정하면 14 arm-cap×4.6에 개발 13.2–22를 더해 77.6–86.4 GPU-h가 된다. 따라서 현재 예산에서 모든 후보의 독립 재판정을 전제할 수 없다.
    [created by this revision] ‘Case E ... +5 and +1 ... ships at 128 MB only’는 ‘each cap’s point estimate ≥ +1.0’과 충돌한다. +1.0이면 두 상한 모두 통과한다. 또한 +3.2점 [1.8,4.6]은 현재 Pass와 Inconclusive를 동시에 충족한다. 실제 채택 결정을 하나로 고정해야 한다.
  contribution: "승리하면 제한된 공동 메모리에서 선택적 fp32 보호를 더 넓은 16비트 보호로 대체할 수 있는 범위와 필요한 반올림 방식을 정한다. 패배하면 해당 두 상한에서 검증한 16비트 대체안에 추가 상태 바이트를 배정하지 않는다."
  repair: "개발 자료의 전체 경쟁군과 독립 자료의 최대 두 후보를 구분하고, 미판정 후보 때문에 전체 폐기나 최강 방식의 채택을 잘못 선언하지 않도록 동시 판정 규칙을 고정한다. 두 상한 공분산은 개발 자료에서 먼저 산출하고 독립 판정에서는 양쪽 결과가 있는 문제를 묶는다."
  accept_if: >-
    개발 단계의 120문제에서 두 상한과 세 시드를 문제별로 묶어 모든 적격 기존안과 모든 16비트 후보의 짝차이에 대한 동시 신뢰구간을 계산한다. 개발 단계의 전체 판정 오류 예산은 0.025, 독립 판정의 전체 오류 예산은 0.025로 둔다. 기존안은 상한별 개발 최선안을 고정하되 다른 기존안이 그보다 앞설 수 있는 차이의 동시 상한을 기록한다. 독립 판정에서는 고정 기존안 대비 후보의 하한에서 이 차이의 양의 부분을 빼 최강 기존안 대비 보수적 하한을 구한다. 개발에서 +3점 가능성이 배제되지 않은 후보 가운데 두 개까지 사전 고정한 순서로 독립 판정에 보낸다. 무fp32 후보와 혼합 후보가 모두 살아 있으면 각각 개발 최선 하나를 보낸다. 다른 후보는 미결로 남기며 개발의 점추정만으로 폐기하지 않는다. 각 독립 후보는 합산 점추정 +3점 이상, 최강 기존안 대비 보정 하한 >0, 두 상한의 점추정 각각 +1점 이상을 모두 만족할 때 통과한다. +1점은 통과에 포함하고 +3점이 구간 안에 있어도 위 조건을 충족하면 점추정 기준의 승리로 판정한다. 통과한 방식만 채택할 수 있으며 SR과 RN이 모두 통과하면 합산 차이가 1점 이상일 때 SR을 택하고 그렇지 않으면 RN을 택한다. 미판정 방식이 더 나을 가능성이 남으면 전체 메뉴의 최강이라는 주장은 유보한다. fp32 제거는 ALL16 자체가 통과한 경우에만 허용한다. 모든 후보에 대해 개발 또는 독립 판정에서 적격 기존안 대비 동시 상한이 +3점 미만일 때만 전체 폐기한다. 그 밖에는 통과한 방식이 없으면 기존안을 유지하고 미결로 기록한다. 공분산은 개발의 두 상한에서 추정하고 독립 판정의 두 상한을 모두 측정한 뒤 갱신한다. 첫 상한만으로 중단하지 않는다. 비용 합계는 64 GPU-h 이내로 고정하며 조건부 DP 실험은 이 판정과 기여에 포함하지 않는다.
  design: >-
    decision: 128·160 MB에서 fp32 헤드 보호를 더 넓은 16비트 보호로 교체할지와 fp32를 완전히 없앨 수 있는지를 결정한다.
    rival / controls: S20, S30, K3-fp32, K3×S20, 동일 배치의 SB20-SR/RN, SB30-SR/RN, ALL16-SR/RN, 느린 절반에만 SR을 쓰는 진단안.
    contrast: E-0118 p3의 실제 저장 형식을 CPU로 확인하고 PW 큐와 모든 헤드의 바이트를 계산한다. 한 문제에서 단계별 새 시드와 저장값을 확인한다. 같은 종류 GPU와 E125_FQ에서 120개 개발 문제×3시드×2상한을 끝까지 생성한다. 문제 단위 동시 비교로 전 후보의 잔여 가능성과 두 상한 공분산을 구한다. 같은 배치의 SR−RN, 평균오차·분산, 후반 로짓·루프·상한 도달을 별도로 읽는다.
    cost: 22 arm-cap×0.6–1.0으로 13.2–22 GPU-h다. 같은 종류 GPU 4장이면 단순 분할 3.3–5.5시간이며 실제 배치와 단계별 대기는 별도다. Cycle 길이와 실제 가용 GPU는 missing in packet이다. 독립 판정은 최대 27.6 GPU-h로 합계 40.8–49.6 GPU-h 전망이다.
    go if: 개발에서 한 후보가 최선 기존안 대비 합산 +3점 이상이고 상한별 +1점 이상이면 위의 독립 판정 규칙으로 진행한다.
    retire if: 모든 후보의 동시 상한이 +3점 미만이면 시험한 16비트 대체안을 해당 두 상한에서 폐기한다.
    in between: 기존안을 유지하고 배제되지 않은 후보를 미결로 기록한다. SR이 평균오차를 줄이지 않거나 RN과 같은 이득을 내면 편향 제거 설명은 채택하지 않는다.
```

```searches
searches:
- query: "KV recurrent state equal split gradient sensitivity Fisher allocation GDN mixed precision hybrid quantization December 2026"
  where: "Web / arXiv 원문"
  hits: ["arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
  open: "두 메모리의 기울기 가중 비용을 통합하고 실제 동일 바이트 분할의 정적 경쟁안과 비교하는 연구는 확인되지 않았다."
- query: "fp16 stochastic rounding GDN Qwen3.5 mixed precision heads KV budget Nemotron 3 Super LeapQuant"
  where: "Web / arXiv 원문 및 NVIDIA 기술 보고서"
  hits: ["arXiv:2604.12374 Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", "arXiv:2609.38166 LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization"]
  open: "4B W4의 공동 메모리 상한에서 선택적 fp32 보호와 fp16-SR 보호를 장기 정답률로 비교한 결과는 확인되지 않았다."
refs: []
papers: []
```