```result_reading
shows: [
  "observation: Qwen3.5-4B W4 AWQ, K3, 상태 4.45 bits/value, PW queue 유지, p76 개발 trace 24개에서 완전 forward-only 두 계획 모두 B보다 나쁘다. 전체 계획 평균 JSD는 B 0.0160, arm2 0.0235, arm4 0.0231이다. B 대비 trace별 쌍 차이는 각각 +0.0075(SE 0.0009), +0.0071(SE 0.0008)이며 각각 23/24 trace에서 나쁘다. 두 구현은 수치상 RETIRE 조건을 충족한다.",
  "observation: 같은 24개 trace에서 2K adjoint 기반 층별 계수를 쓴 arm1과 arm3도 B보다 각각 +0.0085(SE 0.0009), +0.0093(SE 0.0009) 나쁘다. 따라서 이번 실패는 forward 방식으로 층별 계수를 추정한 경우에만 나타나지 않는다.",
  "observation: 같은 층별 계수를 쓰는 arm3−arm1은 JSD +0.00077(SE 0.00012)이다. 실제 codec replay R이 수정된 Gramian보다 이 비교에서 유리하며 R 자체의 은퇴 조건은 불성립한다. 이득은 arm1과 B 간 격차의 약 9%다.",
  "observation: forward 층별 계수로 바꾸면 arm2−arm1은 −0.00098(SE 0.00028), arm4−arm3은 −0.0022(SE 0.00031)이다. 공통 계수 arm1u−arm1은 +0.010(SE 0.0004)이다. 층별 보정의 효과는 보이지만 B 수준을 회복하지 못했다.",
  "observation: arm1–4의 C 대비 평균 JSD 차이는 −0.0014에서 −0.0036 사이로 SE 0.0086 이내다. 평균 차이는 입증되지 않았다. C의 한 trace가 0.21이고 arm2와 arm4는 각각 22/24 trace에서 C보다 나쁘므로 평균의 불확실성과 전형적인 trace의 방향을 구별해야 한다.",
  "observation: 사후 추가한 A는 queue 유지 JSD 0.0146으로 B보다 −0.0014(SE 0.00046), 23/24 trace에서 우세하다. 유지 시 A/B/C 평균은 0.0146/0.0160/0.0267, reset 시 0.00626/0.00667/0.00431이다. C의 평균 순위가 바뀐다. reset의 A/B/C 쌍별 SE는 미보고다.",
  "observation: E-0138 p1의 별도 MATH 개발 120문항, seeds 6–9, 계획당 480생성에서 A/B/C 정확도는 46.67/37.92/27.92%다. 문항별 4 seed 평균의 쌍 차이는 B−A −8.75%p(SE 2.04), C−A −18.75%p(SE 2.62), C−B −10.00%p(SE 2.52)다. B와 C의 캡 도달률은 A보다 +8.96%p(SE 2.02), +17.5%p(SE 2.66) 높았다. 완료 오답률 차이는 각각 −0.2%p(SE 0.6), +1.25%p(SE 0.9)로 차이가 입증되지 않았다.",
  "observation: 계획 차이는 실질적이다. E-0140의 대안들은 768 head 중 B와 288–306개, C와 328–353개가 다르다. 폭 2에서 C 대비 대역 내 Spearman은 A 0.94–0.96, arm1–4 0.70–0.91이다. E-0138에서 B와 A는 비용 순위 0.9988이어도 62개 head가 달랐다. 계획당 한 번 산출한 기술통계이며 반복 추정 SE는 없다.",
  "observation: queue 유지 시 기준 대비 최대 상태 크기가 10배를 넘는 head는 A 5개, B 5개, C 5개, arm2 1개, arm4 0개다. A의 최대 배율은 7×10^9이다. 이 표본에서 발산 head 수만으로 계획의 JSD 순서를 설명할 수 없다. 반복 추정 SE는 없다."
]
does_not_show: [
  "모든 backward-free 가격의 불가능성 | 시험한 두 가지 forward-only 구성의 개발 replay 탈락이다. 다른 방향별 민감도 모델이나 다른 codec·길이에 대한 일반 부정은 도출되지 않는다.",
  "B가 가장 좋은 기본 계획이라는 결론 | B는 brief가 지정한 비교군이다. 사후 A가 유지 JSD에서 B보다 좋고 이전 개발 정확도에서도 A가 B를 이겼다. 기존 HG7도 A보다 +6.88%p(SE 2.17) 높았다. A 역시 확증된 최적 계획은 아니다.",
  "긴 backward 자체가 해롭다는 결론 | E-0138의 A와 C는 2K WikiText와 최대 16K DeepScaleR, 전체 위치와 생성 위치 CE, reservoir 64와 256이 함께 달라졌다. B의 실제 보정은 c(τ/2,W)이며 brief에 적힌 c(τ,W)^2는 시험하지 않았다.",
  "forward 민감도 추정이 동일 조건의 adjoint보다 정확하다는 결론 | arm1·3의 계수는 W16 비양자화 KV의 A와 W4+K3의 2K R 합계 비다. arm2·4는 p76 앞 4K에서 fp32 상태에 무작위 read 교란을 준다. 데이터, 길이, 경로, 추정량이 함께 바뀌고 일부 층에서 η/2 검사도 실패했다.",
  "원 논문 Gramian 전체에 대한 승리 | arm3은 2609.30950의 근사 erasure와 C=1 가중에 원래 range proxy 대신 실제 codec 행별 write 오차를 썼다. weight-only τ는 비교하지 않았다. forward 계수에서 arm2와 arm4의 직접 쌍별 SE도 없다.",
  "queue 유지가 정확도를 예측한다는 검증 | 세 계획의 사후 평균 순서 일치다. A는 사후 추가됐고 C는 극단 trace에 민감하다. reset과 유지의 구현 차이를 queue 하나로 분리한 검증도 없다. 새 arm들의 자유 생성 정확도는 측정하지 않았다.",
  "원본 모델 대비 품질 보존 | replay 기준은 W4+K3와 fp32 상태의 참조 생성 경로다. 원본 bf16 모델이나 Suite A0와 다르며 teacher-forced JSD와 자유 생성 정확도는 다른 측정량이다.",
  "공동 KV×상태 최적화 또는 배포 성능 | K3와 상태 4.45 bits/value 한 점뿐이다. KV의 길이 누적 비용과 상태 snapshot 비용을 공통 단위로 검증하지 않았고 실제 peak memory, batch, packed 처리량, 최강 공개법과의 동등 메모리 비교가 없다. ZebraLogic, 장입력 RULER-hard·HELMET·LBv2, 다른 모델과 길이로의 일반화도 미검증이다.",
  "사전 절차를 모두 통과한 판정 | brief의 참조 대 참조 정확한 0 중단 조건은 문자 그대로 실패했다. 유지 4.5×10^-10, reset 8×10^-6으로 작지만 허용오차를 사전 지정하지 않았다. 실행은 약 5.8 GPU-h로 한도 5를 넘겼다."
]
fixed_untested: [
  {setting: "Qwen3.5-4B, 판단 경로 W4 AWQ+K3, 개별 768 head, 폭 {2,3,4,6,8}, 상태 4.45 bits/value, 동일 DP", fixed_in: "E-0138 p1 및 E-0140 p1 brief", conclusion_rests_on_it: true},
  {setting: "GGA+PW, 공통 head 영향 계수, stride 16, 주 판정에서 PW queue 유지", fixed_in: "E-0138 p1 및 E-0140 p1", conclusion_rests_on_it: true},
  {setting: "p76 DeepScaleR 24개, 최대 16K, 참조 token teacher forcing, fp32 연산과 read 출력", fixed_in: "E-0138 p1 C 및 E-0140 p1 replay", conclusion_rests_on_it: true},
  {setting: "A의 W16·비양자화 KV, 2K WikiText 32개, 한 번의 fit 오차와 adjoint 기반 가격", fixed_in: "E-0138 p1 A·B에서 상속", conclusion_rests_on_it: true},
  {setting: "각 층의 모든 head·폭에 하나의 민감도 계수를 적용하는 구조", fixed_in: "E-0140 p1 brief arms 1–4", conclusion_rests_on_it: true},
  {setting: "forward 계수의 앞 4K 무작위 ±1 read 교란과 fp32 상태 경로", fixed_in: "E-0140 p1 arms 2·4", conclusion_rests_on_it: true}
]
how_sure: "두 forward-only 계획과 B의 차이는 개발 trace 내에서 크고 두 scorer에서 방향이 같다. 그러나 24개 trace를 가격 산출과 replay에 재사용했고 계획당 한 번이며 replay seed와 FD 반복 불확실성은 미보고다. 이전 정확도 SE는 120개 개발 문항 사이의 변동이며 독립된 480문항의 SE가 아니다. A 재실행 480행의 생성 ID 일치와 C 계획 재현은 보고됐으나 독립 감사는 없었다. 패킷에 원시 trace, 가격 행렬, 코드, 로그, lht1 원문, 1218-gradfree 노트, grounding.md 및 논문 원문이 없어 수치·구현·문헌을 독립 검증하지 못했다. 폭 3의 상세 순위, B의 순위, 대역별 전체 계획 차이도 확인할 수 없다."
answers_request: "narrower: G-75의 긴 backward를 쓸 수 없는 상황에서 두 대체 가격을 선별하는 질문에는 답한다. G-80·81의 공개 최선보다 좋은 상태 수학 모델을 아직 제시하지 못했다. D-126의 'every plan = ONE joint KV x state plan'과 'best KV:state split moves with memory and output length'는 K3 고정으로 다루지 않았다. D-129의 개별 head 제약과 D-130의 'state 끼리만 보고할 떄는 비트 단위로 말해 그냥'을 적용했다. 다음 단계는 D-137의 '실험에 의존하지 말고 최신 최선 연구의 gap 및 수학적 모델링 프로세스에 집중'에 따른다."
analysis: "층의 read 교란을 e, downstream 국소 곡률을 H라 두면 방향별 이차 반응은 eᵀHe다. 등방성 ±1 교란의 기대 반응은 tr(H)이고 R이 남기는 크기 정보는 E||e||²다. 오차의 이차 모멘트 M=E[eeᵀ]에 대해 H가 고정된 경우에도 필요한 값은 tr(HM)이다. tr(H)tr(M)/d와의 차이는 tr[(H−tr(H)I/d)M]이다. 같은 trace를 갖는 H=diag(1,0)과 diag(0,1)은 두 직교 방향의 동일 크기 오차 순위를 뒤집는다. 따라서 층별 스칼라만으로 일반 순위를 식별할 수 없고 η를 줄여도 이 정보는 복구되지 않는다. 반대로 H가 등방적이면 해당 차이는 0이다. 실제 결정에 남은 질문은 허용 가능한 downstream 곡률 아래 기존 head 폭 선택의 순서가 뒤집힐 수 있는가다. cak1은 공통 prefix에서 교차항과 나머지를 포함하며 저비트 순위 보장을 제한한다. 따라서 단일 fit이나 read 에너지를 장기 정확도와 동일시할 수 없다. brief는 이 한계를 일부 명시했고 특정 구현의 실측 차이까지 기존 정리가 결정하지는 않는다. 다만 스칼라의 보편적 충분성은 실험 없이 기각할 수 있다."
variants: {question: "동일한 긴 추론 상태 예산에서 대체 가격이 기존 계획을 대체할 수 있는가", probes: ["E-0138 p1: Eq.8의 길이 보정 및 장기 trace 가격, 개발 정확도 판정", "E-0140 p1: R·Gramian과 층별 민감도 조합, 전체 계획 replay 판정"], count: 0}
next: {hypothesis: "층별 스칼라가 버린 downstream 방향 정보만으로도 동일 층의 head 폭 교환 순서가 식별되지 않을 수 있다.", design: "GPU 없이 한 건의 유도 노트를 작성한다. 같은 층의 두 head에 두 폭을 맞바꾸는 동일 비용 선택에서 각 선택의 read 오차 이차 모멘트 차이를 ΔM이라 둔다. 우선 고정된 국소 H⪰0, tr(H)=s>0에서 tr(HΔM)의 가능한 범위가 [sλmin(ΔM), sλmax(ΔM)]임을 증명한다. 이어 기존 FD가 실제로 보존한 방향별 제약이 있다면 이를 만족하는 H로 범위를 좁힌다. 보고된 R과 FD 요약만 주어진 경우에는 같은 요약과 반대 순위를 갖는 두 모형을 구성하거나 불가능함을 보인다. 실제 보존량과 가정으로만 이용 가능한 양을 구분한다.", strongest_alternative: "오차 방향에 관계없이 폭 교환의 순서가 고정되고, 실패는 층간 계수 추정 편향이나 반복 write에 따른 비선형 경로 변화에서 발생한다. 이 경우 허용되는 모든 H에서 같은 교환 부호가 나온다.", outcomes: "양·음이 모두 가능하면 스칼라 R×s의 순위 보장을 중단하고 필요한 최소 방향별 관측량을 명시한다. 부호가 고정되면 해당 교환에서는 방향 정보 부족을 배제하고 층간 스케일 및 반복 codec 경로의 보장 조건으로 연구를 옮긴다. 요약만으로 실제 ΔM을 복원할 수 없으면 식별 불가능 범위까지만 결론 낸다.", stop_if: "동일 관측량의 순위 반례 또는 순위 보장에 필요한 충분조건과 적용 범위를 얻으면 종료한다. 실제 패배 원인까지 입증했다고 주장하지 않는다.", first_step: "기존 arm1–4의 가격 정의와 FD ±1 검사에서 관측되는 양을 열거하고 2차원·두 head·두 폭의 동일 비용 교환에 대해 반례를 먼저 구성한다.", cancels_later_if: "기존 요약으로 반대 순위가 가능하면 같은 스칼라 추정량의 추가 변형과 전체 정확도 평가를 취소한다. D-137에 따라 새 GPU 탐색은 시작하지 않는다."}
derivation: "lht1 A2: inconclusive. brief가 인용한 A2의 원문과 1218-gradfree 노트가 패킷에 없고 derivations.jsonl에는 cak1만 있다. 일부 층의 FD full/half 비가 이상값 4에서 5.8, 2.5, 2.4 등으로 벗어나고 저비트 상태 발산도 관찰되지만 이것만으로 A2 위반을 판정할 수 없다. cak1의 저비트 순위 보장 한계와 양립하며 해당 정리를 반박하지 않는다."
```