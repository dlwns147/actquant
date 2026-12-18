## 검토 결과: k3b1 (K3B-1)

증명의 각 단계를 검산했고 수학적으로 문제는 없습니다. 반례도 만들지 못했습니다. 다만 결론으로 제시한 "PARK 유지"는 statement에서 따라 나오지 않습니다.

### 1. 단계별 검산
- **1단계:** σ=(1,−1,−1,1)에서 Σσ_aC_a=G_E−G_L이 맞습니다. A+R+W+I를 전개하면 M_K1−M_OP가 정확히 나옵니다.
- **2단계:** 4xᵀBy=Q(x+y)−Q(x−y)라는 polarization 등식이 맞습니다. g=(1,1), r=(1,−1)일 때 scalar 가격 0, 대각 가격 1인 예시도 맞습니다.
- **3–4단계:** S+O+N=½‖l+f‖²−½‖x‖²가 성립합니다. M'−M_OP=Σσ(S+O)도 정확합니다.
- **5단계:** L_a≤C_a≤U_a에서 M_OP−M_min=M_OP−M'+B⁺가 나옵니다. 네 방향을 독립으로 고를 수 있는 노름 정보 모형에서는 이 상계가 실제로 달성되므로 가장 작은 상계입니다.
- **6단계:**
  - visibility 규칙에서 p<256이면 mature 항목이 없습니다.
  - attention 출력 차이의 상계가 맞습니다.
  - softmax의 ‖π'−π‖₁≤min(2,‖δs‖∞)는 평균절대편차 ≤ 표준편차 ≤ sup 순서로 성립합니다.
  - 그래프 전파 b≤(I−L)⁻¹u는 L이 엄격한 하삼각행렬이어서 성립합니다.
- **7단계:** F(t)=[t+(√k−1)t²]z'는 t=0에서의 값과 미분을 유지하고 t=1에서 가격을 k배로 만듭니다. k=1/4이면 s0에서 M≈0.00163−0.00437<0입니다. 기록된 요약량만으로 만든 보편 인증에 대한 반례로 성립합니다.
- **8단계:**
  - JSD≈⅛Σδ²/p와 F·diag(1/p)·F=F를 직접 검산했고 맞습니다.
  - 승급 이득 비율 k₂+(k₂−k₃)P₃/(P₂−P₃)와 예시 값 0, 0.45도 맞습니다.
- **수치:**
  - 경쟁 모형 구간 8개 값(s0 T∈[0.00411338, 0.00771027], s1 T∈[0.00484582, 0.00889318])을 모두 재계산했고 일치합니다.
  - 경계 비율 0.6722 / 0.6359, SE 기준 0.0010654 / 0.0013862, 보조 예측 0.00145도 일치합니다.

### 2. 판정에 영향을 주는 지적
- **결론과 결정의 관계 (핵심).**
  - (iii)과 7단계는 기록된 자료로 gap 아래의 상계를 얻을 수 없다는 것, 즉 교정량이 gap을 넘을 가능성을 배제할 수 없다는 것을 증명합니다.
  - 6단계도 같은 방향입니다. 불연속 codec에는 Lipschitz 상수가 없고, 교란된 write가 어느 cell로 이동할지 알 수 없습니다(drr1 215행). 따라서 obligation A4의 대안 경로인 "decoded 차이와 그래프 전파로 상계"도 작은 상계를 줄 수 없습니다.
  - 그러면 task.md의 첫 분기(두 gap 아래의 상계 → 닫기)에는 이 유도로 도달할 수 없습니다. 남는 유일한 판정량은 5단계가 지목한 draw별 signed scalar M_K1, 즉 Σσ(c+e/2)입니다.
  - "구체적 근거가 생기기 전까지 PARK"을 유지하면 교착 상태가 됩니다. 근거를 얻으려면 바로 PARK이 보류한 측정이 필요하기 때문입니다.
  - D-138/139("가정 확인을 위한 측정만")에 맞추면 일관된 결정은 이렇습니다. 판정 단위는 A4의 수치 부분인 고정 donor의 native M_K1 측정 하나이고, 기존 probe 예산 안에서 수행합니다.
- **A2.**
  - R=0을 이끄는 visibility 규칙 j<128⌊(p−128)/128⌋는 OP 구현(kvk3.py)의 규칙입니다.
  - CHARTER §3b는 KIVI g128에 대해 "group이 완성될 때까지 recent bf16"이라고 적고 있습니다. 이 해석이면 mature 범위가 j<128⌊p/128⌋이고, R=0인 구간은 p<128로 줄어듭니다.
  - K1이 실제 engine의 K3를 재현한다는 주장은 이 차이를 확인해야 성립합니다.

### 3. 가치
- 이미 알려진 부분:
  - 공통 계량 조건, Cauchy 상계, "필요한 입력은 짝지은 응답 변화"라는 결론은 facts/note.md §2에 이미 있습니다.
  - Fisher 형태의 JSD 근사, softmax 섭동 상계, 전파합(LoReS 명제 2, cak1 1단계)은 표준 결과입니다.
- 새로 기여한 부분:
  - 한쪽 방향의 sharp 상계 B⁺와 그 달성 가능성
  - 정확한 S/O/N 분해
  - p73이 이 교환에 전이되지 않는다는 세 조건(계량 접속, 밴드→head, 비용 비율→승급 이득 비율). 이것으로 task의 "p73이 전이되면 probe" 분기를 닫습니다.

따라서 `known`이 아니라 `valid`로 판정합니다.

```proof_review
verdict: "valid"
points: [{at: "consequence", issue: "(iii)와 7단계는 기록된 자료로 gap 아래 상계를 얻을 수 없음을 증명하고, 6단계는 A4의 대안 경로(decoded 차이 + 그래프 전파)도 불연속 codec과 cell 이동 미상 때문에 작은 상계를 줄 수 없음을 보인다. 따라서 task의 '닫기' 분기에는 유도로 도달할 수 없다. '구체적 근거 전까지 PARK'은 그 근거를 얻는 유일한 측정을 보류하므로 statement에서 따라 나오지 않는 판단이며 C-0174를 영구 보류 상태로 만든다.", fix: "결정을 'p73 전이 분기는 닫음(8단계). 판정은 draw별 고정 donor native M_K1(=M_OP−T) 부호 하나로 한다'로 바꾸고, 이를 A4의 가정 측정으로 기존 probe 예산 안에서 수행한다. 네 cell factorial은 그 뒤의 진단으로 둔다."}, {at: "A2", issue: "K1=native와 6단계의 R=0(p<256)은 OP 구현(kvk3.py)의 maturity 규칙 j<128⌊(p−128)/128⌋에 의존한다. CHARTER §3b의 KIVI g128 schedule('group 완성 시까지 bf16')로 읽으면 j<128⌊p/128⌋이고, R=0 구간은 p<128로 줄어든다.", fix: "engine의 maturity 규칙을 kvk3와 대조한다. 다르면 K1을 engine 규칙으로 정의하고 진단 예측 3의 경계를 고친다."}]
counterexample: "none — 7단계의 구성은 statement (iii)를 지지하는 반례이며, (i)–(ii)·(iv)를 A1–A5 아래에서 깨는 구성은 찾지 못했다(B⁺의 달성 가능성까지 확인)."
scope: "두 calibration draw(s0, s1)의 가산 DP 가격, 고정 donor 중심화 개입, OP의 visibility 규칙에 한정된다. (ii)는 ε_a와 네 p_a가 주어질 때만 수치가 되며(저장된 gain만으로는 p_a를 복원할 수 없음), 실제 동시 교환으로 읽으려면 A5가 필요하다. p73은 head·폭 단위의 짝 가격 없이는 이 교환으로 전이되지 않는다."
open: [{assumption: "A4 (signed native correction / ε_a)", decision_it_changes: "C-0174를 닫을지, probe를 열지(역전) — 유일한 판정량", cheapest_check: "각 draw에서 고정 donor의 K1 cell과 OP anchor로 M_K1 = Σσ½‖z^K1‖²를 직접 측정한다(기존 32개 WikiText 창). K0와 D1은 생략한다."}, {assumption: "A3 (공통 계량 접속)", decision_it_changes: "측정한 M_K1의 부호가 Eq. 8의 계량에서의 순위인지 여부(부호 자체는 출력 계량의 양의 배율에 무관하다)", cheapest_check: "저장된 g, η와 donor 잔차 r로 S_a, O_a(scalar loss: (gᵀr)² 대 Σg²r²)를 CPU에서 계산한다. 생성은 필요 없다."}, {assumption: "A2 (K1 = engine K3, clamp null)", decision_it_changes: "측정한 M_K1을 native로 부를 수 있는지 여부, R=0 진단의 범위", cheapest_check: "kvk3.py와 engine의 maturity·metadata 규칙을 코드로 대조하고, 무주입 null을 한 짝에서 확인한다."}, {assumption: "A5 (비가산 잔여)", decision_it_changes: "가산 가격의 역전이 실제 두 head 동시 교환의 순위로 이어지는지 여부", cheapest_check: "역전이 나온 경우에만 두 head를 함께 바꾼 짝 차이를 단일 head 가격합과 비교한다."}, {assumption: "A1", decision_it_changes: "두 draw 비교의 정합성", cheapest_check: "표본 키, mask, 가중치 합을 기존 산출물에서 대조한다."}]
predictive: "not ready: T에 대해 유도된 수치 예측이나 구간이 없다(T=0은 판단에 따른 영가설). native 계수를 적합하지 않았고 held-out 예측도 없다. s1 보조 예측은 note §4의 재사용이며 크기에서 이미 기각되었다. 경쟁 모형의 구간은 제시했지만 8단계가 그 전이를 스스로 부정한다. 두 모형을 가르는 측정(draw별 native M_K1의 부호)은 명시되어 있으나 아직 측정되지 않았다."
```
