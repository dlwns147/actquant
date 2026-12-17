검토 중입니다. 수정본의 각 단계를 직접 검산했고, 이제 결과를 정리합니다.

**검토 결과: `valid`.** 1차 검토에서 지적한 다섯 가지는 모두 반영되었습니다. 이번에는 증명이 끊기는 단계가 없고, 가정을 모두 만족하면서 명제를 깨는 반례도 만들지 못했습니다. 남은 문제는 적용 범위와 결정에 관한 것입니다. 결정이 실제로 걸린 영역(상태 2–4 bit, 7 MB cliff, 72 MB)에서는 결론이 여전히 조건부입니다.

## 1. 단계별 검산
- **2단계:** ∇f=d, ∇²f=F입니다. 3차 잔차는 ½∫(1−a)²R₃ = R₃/6이고, K_ji=K_ijᵀ라서 교차항 계수 1이 맞습니다.
- **3단계:** 균일 반올림에서 비용은 Δ²/24입니다.
- **4단계:** lag별 전개, 극한식, 두 예시 값 d²/(1−a)², d²/(1+a)²와 대각 예측 d²/(1−a²)를 재계산했고 모두 맞습니다.
- **5단계:** |x| ≤ 2√(c_u c_v)가 맞습니다. 근거는 c = (2N)⁻¹EΣ‖v‖²에 Cauchy–Schwarz를 적용한 것입니다.
- **6단계:** 오차 행렬 A_i가 대칭이므로 방향 비용 오차의 상계 ‖A_i‖op‖e‖²/(2N)이 성립합니다. 표본 사건을 균등 추출하면 E[G_u] = a_u m_u h_u² n_u⁻¹ Σ eᵀMe이고, 여기서 환산계수 λ_u = n_u/(2N a_u m_u h_u²)가 나옵니다.
- **7단계:** JSD의 gradient a = ½log(2q/(r+q)), Hessian r/[2q(r+q)], JSD₂ = C₂/4가 맞습니다. cadence 보정식은 항등식입니다.
- **8단계:** 고정 trace에서는 pseudo-label을 입력으로 되먹이지 않으므로 J가 y에 의존하지 않습니다. 따라서 E_y(Σgᵀê)² = ΣêᵀMê가 성립합니다. δ 상계와 Δ₁−Δ̃의 삼각부등식 분해도 맞습니다.
- **9단계:** 이상적 교환율은 α₀ = a_J n_S/(8N a_S m_S h_S²)입니다. 기본 계수에서 1/8이 되고, F7의 4.6e−4와는 271.74배 차이입니다. 이 차이를 h_S로만 메우려면 h_S ≈ 16.48이 필요합니다. h_S<1이면 α₀가 오히려 커진다는 방향도 맞습니다.
- **10단계 (1차 검토의 gap, 해소):**
  - m_safe는 정확한 최소 안전 bytes입니다. A7·A9에서 그룹별 최소 폭을 동시에 고를 수 있기 때문입니다.
  - 위험 제약 DP는 구성상 안전한 계획만 고릅니다.
  - 기존 Eq.8 DP에서는 feasible 집합이 안전·비안전으로 서로소 분할됩니다. 그래서 G_safe < G_unsafe이면 모든 최적해가 안전합니다.
  - cliff 논증은 A8을 더한 충분조건으로만 제시되어 있습니다.
- **11·12단계:** 순위 부등식과 MCKP 재귀가 맞습니다.

## 2. 반례
없습니다.
- **정리 1:** 선분 위 3차 Taylor 정리이고, c_u와 x_uv를 p에 조건부로 둡니다.
- **정리 2:** 오차 상계와 교환 여유를 전제로 합니다. 정리 2에 적힌 가정은 A3–A6뿐이지만, 8단계의 E₁에 A2 잔차가 들어가므로 A1–A2도 필요합니다. 정리 1에서 이어받는 것으로 읽었습니다.
- **정리 3:** 구성상 성립합니다.

## 3. 가정과 결정
- **A8은 사실상 반증되지 않습니다.** F4·F5만 놓고 보면 안전 영역 안의 정확도 차이 ε_safe는 약 5 pt 이상일 수 있습니다.
  - F5에서 12 MB와 15 MB의 DG가 −5.3, 9.09 MB에서 G와 DG가 −4.7 차이입니다. 이 계획들이 모두 안전하다면 그렇습니다.
  - F4의 DW82 −5.7도 같은 방향입니다.
  
  그러면 7 MB의 gradient head(+6.0)와 JSD group(+5.6) 이득은 g와 ε_safe를 구분하지 못합니다. g > ε_safe가 분명하게 확인되는 것은 gradient group(+16/+19)뿐입니다. 게다가 ε_safe가 자유 상수라서 "철회" 조건이 걸릴 수 없습니다.
- **결정의 범위:** 72 MB 분할과 cliff에서는 한계 교환이 상태 2–4 bit에서 일어납니다. 이 영역의 배포 궤적 오차(η_p, E₁)와 위험 추정 오차(ζ_u)는 G-44 규칙(stride-1 측정 금지) 아래에서 식별할 수 없습니다. 따라서 D1 비용이 인증하는 교환은 KV 3–4 bit와 상태 6–8 bit뿐이고, 예산별 분할 규칙은 아직 조건부입니다. 저자도 결과 4와 does_not_imply에서 이를 인정합니다.
- **가치:** 다음 세 가지가 새롭습니다. 그래서 `known`은 아닙니다.
  - PW read 순서를 반영한 부호 있는 시간항
  - BF16–W4 선형항과 D 항
  - 공통 nats 단위와 공유 pseudo-label로 교차항을 추정하는 방법
  
  여기에 위험 제약 DP와 G_safe/G_unsafe 판정이 더해졌습니다.

```proof_review
verdict: "valid"
points: [{at: "A8", issue: "Facts allow ε_safe ≳ 5 pt among plausibly safe plans (F5: DG 12 vs 15 MB −5.3, G vs DG at 9.09 −4.7; F4 DW82 −5.7 unless classified unsafe). The 7 MB gains of gradient head (+6.0) and JSD group (+5.6) therefore do not separate g from ε_safe. ε_safe is a free constant, so the obligation's withdrawal outcome cannot fire.", fix: "Fix ε_safe (and the minimum g) numerically before any new classification, e.g. from the paired SE of matched-job contrasts above 12 MB. Then state that only rows with gain > ε_safe (gradient group +16/+19) are explained by step 10."}, {at: "consequence", issue: "The budget-split rule at 72 MB and at the cliff depends on marginal exchanges at 2–4-bit state. There E₁ (A2+A3 trajectory error) and ζ_u are not identifiable from stride≥128, gradient or one-step data (G-44). D1's certified cost therefore covers only KV 3–4 / state 6–8 bit exchanges, and the 72 MB split stays undecided by the math.", fix: "Record in the D1 decision that the split rule at 72 MB (and any plan with state ≤4 bit) is selected by the risk constraint plus coarse direct differences with U_c. Do not call it an optimum of C."}]
counterexample: "none"
scope: "Theorem 1 (C=Σc_u+Σx_uv+ρ, |ρ|≤E R₃/6) holds for common-prefix teacher-forced loss over finite L under A1–A2. Theorem 2's ranking holds where A2–A6 bounds are below exchange margins: credible for KV 3–4 bit and GDN state 6–8 bit; conditional, and not identifiable under G-44, for state 2–4 bit and KV 2 bit. Theorem 3: the risk-constrained DP is safe by construction under A7 (exact R or known ζ_u); Eq.8 DP is safe iff G_safe<G_unsafe (or a safe tie-break). The 7 vs 9.09 MB account is a sufficient condition under A8 and explains F6 only where the gain exceeds ε_safe. None of it is an accuracy-optimality theorem."
```
