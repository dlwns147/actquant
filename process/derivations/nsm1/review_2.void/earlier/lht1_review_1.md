**판정: `valid`.** 증명 단계 중 성립하지 않는 곳은 없고, A1–A9를 모두 만족하면서 명제를 깨는 반례도 만들지 못했습니다. 다만 사실 파일(facts)을 보면 결정이 걸린 영역에서 적용 범위가 좁아집니다. 또 결정을 내리려면 이 도출만으로는 부족하고 추가 근거가 필요합니다.

## 1. 단계별 검산
- **1단계 (PW를 포함한 오차 재귀):** 축출되는 branch는 history에 한 번 더해지고 나머지 branch와 새 write는 queue에 남습니다. 그래서 O_t^−+ΣB^− = A_tS̄_{t−1}+W_t가 성립합니다. A3에서 A_t는 기준값이므로 E_t=(I⊗A_t)E_{t−1}+ξ_t이고, read 오차는 (I⊗A_t)E_{t−1}입니다. 축출 인덱스 t−8도 맞습니다.
- **2단계 (Fisher와 JSD):** KL의 gradient는 0이고 Hessian은 F이므로, z(ξ)의 2차 미분항이 사라집니다. F·diag(1/q)·F=F를 전개해 확인했고, JSD의 2차 계수는 1/8이므로 C/4가 맞습니다. 잔차 R/6과 경로 KL의 chain rule도 맞습니다. teacher의 top‑128 병합 JSD가 전체 JSD 이하라는 것은 data processing 부등식에서 나옵니다.
- **3단계 (pseudo-label 추정량):** v_t는 서로 독립이고 E vvᵀ=F이며, J가 y에 의존하지 않으므로 E_yZ²=Σ_t‖F^{1/2}ΣJξ̂‖²입니다. 공분산 재귀식과 V^−=V−Σ^ξ도 맞습니다.
- **4–5단계 (시차 전개와 폐쇄형):** 시차 ℓ인 쌍의 수는 T−ℓ, K_eff의 쌍 수는 T−j입니다. 스칼라 예의 세 값 a²d²/(1∓a)²와 a²d²/(1−a²)를 다시 계산했고 모두 맞습니다. Σ(T−ℓ)K=M·E(T−Λ)_+, E min(Λ,T)=(1−r^T)/(1−r)도 확인했습니다. 근사 오차 상계는 Σ(T−ℓ)(ℓ−1)=T(T−1)(T−2)/6에서 κT(T−1)(T−2)/(12τ)가 나오고, 꼬리 항 κτ²r^T/2도 맞습니다. ‖A_tx‖² 전개와 r=E a²(1−b(2−b)/d_k), τ≈L/2도 확인했습니다.
- **6단계 (순위 일치와 T\*):** 순위 역전 예는 f_i(512)≤127.75 < f_j≈199.6이고, f_i(16384)≈2325 > f_j입니다. 상계 u≤Mμ/(2n), α=(1+γ)/2, Spearman 식, 꼬리 비식별성 구성(C_n은 ℓ≤n−1만 사용) 모두 맞습니다.
- **7–9단계:** n_{I,B}(ℓ)=1+⌊(512−ℓ)/d⌋가 맞습니다. writeback adjoint는 g_s=Σ_rP(r,s)ᵀU_rᵀd_r^o, d_r^o=Σ_tD_{t,r}ᵀv_t로 정리 1의 J와 같습니다. 환산계수 n/(2amh²)와 Cauchy–Schwarz 상계 |X|≤2√(C_uC_v)도 맞습니다.

## 2. 반례
없습니다. 정리 1은 선분 위의 Taylor 정리입니다. 정리 2는 A5–A6 아래의 항등식입니다. 정리 3은 부호 조건과 구성적 비식별성입니다.

## 3. 가정
- **A2는 사실 파일이 이미 깨는 범위가 있습니다.** p76은 K3를 켠 16K trace에서 측정했습니다. 그 결과 fp16 캐스트만 한 셀(w16)의 비용이 w2 비용의 9 %(층 0)와 8 %(층 6)입니다. 같은 head에서 w3≈w2로 포화합니다.
  - 2차식대로라면 w16/w2 비율은 약 4^−14여야 합니다.
  - p69에서 KV를 끄고 2048 창으로 쟀을 때 같은 바닥은 2.7e‑10이었습니다.
  - 따라서 이 차이는 긴 구간에서 생기는 비평활 효과입니다. 가장 유력한 후보는 downstream K3 셀 경계를 넘는 것입니다. 이 항은 ‖ξ‖에 대해 대략 1차로 커지므로 Fisher 2차식이 놓칩니다. adjoint로도 구할 수 없습니다.
  - 남는 범위는 층 12–23(바닥 0.4–0.8 %)과 포화하지 않은 폭입니다.
- **A4는 단일 head 비용에서는 필요 없습니다.** A3에 따르면 한 head의 a,b,k,v,u는 기준 forward에서 이미 정해집니다. 그러면 기록한 입력에 GGA+PW 코덱을 토큰마다 그 head의 재귀로만 재실행하면 됩니다. 이렇게 하면 같은 prefix에서 실제 ξ_s를 정확히 얻습니다. 모델을 stride 1로 돌리는 것이 아니므로 D‑129를 어기지 않습니다.
  - 따라서 10단계의 "stride 제한 아래에서 ε_traj 해소 불가" 주장은 단일 head·teacher-forced 비용에 대해서는 너무 강합니다.
  - 해소할 수 없는 부분은 계획 수준의 입력 변화와 자유 생성뿐입니다. p76의 Frobenius 차이 0.14–0.29는 one-step ξ̂를 쓰면 안 되는 이유이지, 정확한 ξ를 구할 수 없다는 근거가 아닙니다.
- **A1:** 기준 trace는 권장 sampler(top‑p/top‑k)로 생성했습니다. 따라서 경로 KL 해석은 빠지고, 공통 prefix 비용 해석만 남습니다. 이 범위 제한은 도출에도 이미 적혀 있습니다.
- **A5–A7:** 수명식에만 쓰이고 주 점수에는 쓰이지 않습니다. 결정적 RTN이므로 A5는 미검증입니다. p76에서 층 0 비용이 위치에 따라 3배 커지므로 A6는 위험합니다. key의 방향 선택성 때문에 A7은 일반적으로 성립하지 않습니다. 도출도 이를 인정합니다.

## 4. 결정
- 정리 1은 단일 head 비용입니다. F71에서 단위 합/전체 계획 비가 1.30–2.42로 계획마다 다르므로, 가산적 DP 가격으로 쓰면 계획 순위가 틀어집니다.
- Cauchy–Schwarz 상계를 767개 상대 head에 합하면 너무 커서 사실상 어떤 교환도 인증되지 않습니다.
- 공유 pseudo-label 아래에서는 계획 비용 C(p)≈½E(Σ_h Z_{h,w_h})²을 저장된 Z_{h,w}에서 바로 계산할 수 있습니다. 결정에 필요한 "하나의 점수"는 이 계획 수준 2차 목적과 그 위의 탐색이어야 합니다.
- p76·p72의 층 12 head는 위치에 대해 평평합니다(수명이 짧음). 그런데도 HG7의 이득은 층 10–17에서 왔습니다(p73). 따라서 계획 순위가 뒤집힌 원인을 단일 head 수명으로 돌릴 근거는 약하고, 도출도 그렇게 주장하지 않습니다.

## 5. 가치
- **정리 1은 사실상 이미 있는 결과입니다.** cak1 정리 1(r=q, 단위 하나, L=T), cak1 7단계(JSD=C/4), cak1 8단계(추정량)를 다시 쓴 것입니다.
- **새로운 부분:**
  - 시차 분포 수명을 쓴 c_T 식
  - 짧은 창에서 16K 순위를 식별할 수 없음(비식별성)
  - stride 하네스의 시차 가중 n_{I,B}
  - Eq. 8이 잘린 adjoint라는 점(수명을 다시 곱하면 중복)
- 삼각 가중합 자체는 교과서적인 Bartlett/Fejér 형태입니다. 그래서 전체 판정은 `known`이 아니라 `valid`로 둡니다.

```proof_review
verdict: "valid"
points: [{at: "A2", issue: "p76 (K3 on, 16K traces): the fp16 cast-only cell (w16) costs 9 % (layer 0) and 8 % (layer 6) of the w2 cost, and layer-0 head 5 saturates (w3≈w2). The quadratic model predicts a w16/w2 ratio of about 4^-14. On the 2048-window KV-off runs (p69) the same floor is 2.7e-10. So over long horizons a non-smooth term exists (most likely downstream K3 cells crossing rounding boundaries, roughly first order in ||xi||) that the Fisher score and the adjoint cannot represent.", fix: "Restrict Fisher-score certification to heads/widths whose cast-only floor and width-scaling check pass (layers 12-23 by p76). For layers 0-6 under K3, treat the KV boundary-crossing term as a measured direct difference counted in epsilon_path, not as a derivative."}, {at: "A4 / step 10", issue: "Under A3 the head's own inputs are fixed by the reference forward, so the exact per-token GGA+PW residuals xi_s on the reference prefix can be computed by replaying that head's recurrence alone, without a stride-1 model run. For the single-head teacher-forced cost, the claim 'epsilon_traj cannot be resolved under the stride limit' is false, and xi-hat is an unnecessary approximation.", fix: "Use the codec replay on recorded a,b,k,v,u to get the exact xi_s. Limit A4/epsilon_traj to plan-level input changes and free-generation divergence."}, {at: "consequence", issue: "Consequence 1 adopts the single-head C_T(h,w) as the D1 price. F71's unit-sum/plan ratio is 1.30-2.42 and differs between plans, and residuals inside a plan depend on p. Summing Cauchy-Schwarz bounds over 767 partners certifies no exchange. Replacing the pricing with an additive DP does not follow from the statement.", fix: "Store the per-draw scalars Z_{h,w} from the shared pseudo-label backward. Use the plan objective C(p)≈½E(Σ_h Z_{h,w_h})² (time and head cross terms included) and run the search on it. In the decisive test, check the plan-level prediction against the direct plan difference."}, {at: "A1", issue: "The reference traces are generated with the recommended top-p/top-k sampler, so D is not the full-softmax autoregressive distribution and the path-KL interpretation does not apply. The derivation already states this.", fix: "State the score only as the teacher-forced common-prefix cost. Do not attach any claim about free generation or cap-hit rate."}, {at: "statement (Theorem 1)", issue: "Theorem 1 and the step-3 estimator are cak1 Theorem 1 (r=q, single unit, L=T), cak1 step 7 (JSD=C/4) and cak1 step 8 restated. The novelty lies only in Theorems 2-3, step 7 (n_{I,B}) and step 8 (truncated adjoint).", fix: "Cite cak1 for Theorem 1 and claim novelty only for the horizon, rank and stride-weight results."}]
counterexample: "none"
scope: "Theorem 1 (C_T^KL=C_T+rho, C_T^JS=C_T/4+rho) holds exactly for a single head on teacher-forced common prefixes under A1-A3. The quadratic score is trustworthy where the p76 cast-only floor and width-scaling checks pass (mid/late layers, non-saturated widths). It is not certified for layers 0-6 under K3 on 16K traces, nor for heads saturated at 2-3 bit. Using exact replayed residuals removes A4 for unit costs. Theorems 2-3 hold under A5-A6 (and A7 for the closed form); a T* computed from short windows alone does not exist without tail data. Plan rankings (4.45-bit, 72 MB joint) need the plan-level quadratic objective and direct checks. Single-head costs alone do not determine them, nor accuracy or cap-hit rate."
```
