**검토 결과: `gap`.** 1–9단계와 11–12단계 증명은 모두 성립합니다. 증명이 끊기는 곳은 10단계 하나이고, 그 외에 결정(D1 비용)과 범위에 관한 문제가 셋 있습니다.

## 1. 단계별 검토
직접 확인했고 모두 맞습니다.
- **2단계:** f=lse(z)−rᵀz이므로 ∇f=d, ∇²f=F입니다. 잔차 ½∫(1−a)²R₃ = R₃/6이고, K_ji=K_ijᵀ이므로 교차항 x_uv의 계수 1도 맞습니다.
- **3단계:** E[e_iᵀKe_j|ℱ] = m_iᵀKm_j + tr(KΓ_ji)이고, 균일 반올림이면 Δ²/24입니다.
- **4단계:** lag별 이중합과 극한 μ²/(1−a)² + [c(0)+2Σa^k c(k)]/(1−a²)이 맞습니다. 두 예시의 값 d²/(1−a)², d²/(1+a)², 그리고 대각 예측 d²/(1−a²)도 맞습니다.
- **5단계:** F2 비율 0.143–0.556과 순보정 −0.39~−0.24가 맞고, |x_uv^F| ≤ 2√(c_u c_v)도 성립합니다.
- **6단계:** E[ssᵀ]=F입니다. 모델이 생성한 prefix에서는 J_ki가 F_{k−1}에 대해 가측이므로 martingale 논증으로 교차항이 사라집니다.
- **7단계:** a = ½log(2q/(r+q)), P = r/[2q(r+q)]이고, F·diag(1/q)·F = F이므로 JSD₂ = C₂/4입니다. cadence 보정식은 항등식입니다.
- **8단계:** 공유 pseudo-label을 쓰면 E[(Σ gᵀê)²] = ΣêᵀMê이고, δ 상계도 맞습니다.
- **9단계:** C(P_sk)−C(P) = κ_KΔJ − κ_SΔG이고, 특수한 경우 α = n_S/(8N)입니다.
- **11·12단계:** 순위 부등식과 MCKP 재귀가 맞습니다.

**10단계가 첫 gap입니다.** m_safe(새 메뉴) ≤ 7 MB < m_safe(기존 메뉴)라는 조건이 보여 주는 것은 7 MB에 안전한 계획이 *존재한다*는 것뿐입니다. 그런데 F6의 계획은 Eq.8 비용을 최소화하는 DP가 고른 것이고, 그 DP가 안전한 계획을 고른다는 보장은 어디에도 없습니다. "9.09 MB에서 이득 없음"도 마찬가지로 두 메뉴의 선택 계획이 모두 안전하고, 안전 구간 안에서는 정확도가 평탄하다는 전제가 있어야 나옵니다. A7은 이 둘 중 어느 것도 말하지 않습니다.

## 2. 반례
statement 본문은 A1–A2 아래에서 선분 위 3차 Taylor 정리 그대로입니다. c_u와 x_uv를 p에 조건부로 읽는다고 명시했기 때문에 반례는 없습니다.

## 3. 가정
- **A2 (범위 문제):** 결정이 걸린 영역은 7 MB cliff와 72 MB이고, 여기서 상태 폭은 2–4 bit입니다. F9에 따르면 4-bit 상태의 손실은 +0.825 nats이고, F5·F4에서는 이 영역이 runaway와 함께 나타납니다. 그러니 이 영역에서 2차 근사가 맞는지는 전혀 근거가 없습니다. 근거가 있는 범위는 KV 3–4 bit(4-bit +0.001 nats)와 상태 ≥6 bit입니다.
- **A3:** 실제 배포에서는 상태가 매 토큰 grid로 다시 반올림됩니다. F9의 RTN idempotence가 바로 이 경로에서 생기므로, 소실 지시자 I_s는 기준 trace가 아니라 실제 양자화된 궤적에서 결정됩니다. 결국 8단계 추정기의 오차는 swamping 영역에서 가장 큽니다. 그런데 G-44 때문에 stride-1을 쓸 수 없어서 저자 스스로 말하듯 η_p를 식별할 수 없습니다.
- **A1, A4–A6, A8:** 사용되었고, 조건부로 정확히 서술되어 있습니다.

## 4. 결정(consequence)
- **결과 1은 결정을 지지하지 못합니다.** 결과 1은 D1의 목적을 "C 최소화"로 정합니다. 그런데 F4에서 JSD 비용으로 만든 계획은 stride 1을 포함한 모든 stride에서 teacher-forced JSD가 더 낮은데도 DG82 대비 −5.7±1.4 pt로 졌습니다. 7단계에 따르면 r≈q일 때 C₂ = 4·JSD₂입니다. 따라서 KL 꼬리나 3차 이상 항이 다르게 작용한다는 논증이 없는 한, C를 최소화하면 기록상 정확도에서 지는 쪽을 고르게 됩니다.
- **R1은 실질적으로 풀리지 않았습니다.** α = κ_S/κ_K는 C 자체로 정의되어 순환적입니다. 순환이 아닌 값은 이상화된 경우의 α = n_S/(8N)/h²뿐입니다. 이 값은 n_S≈N이면 약 1/8로, F7의 4.6e−4와 수백 배 차이 나며 이 불일치도 설명되지 않습니다. 다만 8단계의 직접 추정을 쓰면 D1 knapsack 자체는 α 없이도 만들 수 있습니다.

## 5. 가치
Taylor 전개와 교차항(HAWQ 계열), Fisher = E[ssᵀ], JSD ≈ KL/4는 표준 결과입니다. 소실 지시자는 2610.15709, 비상관 Gramian은 2609.30950, 스칼라 자기공분산 식은 gate_codex에 이미 있습니다. 새로운 것은 세 가지입니다:
- PW read 순서를 반영한 부호 있는 시간 모멘트
- BF16–W4 선형항과 D 항
- KV와 상태를 같은 nats 단위로 두고, 공유 pseudo-label로 교차항을 추정하는 방법

그래서 `known`은 아닙니다.

```proof_review
verdict: "gap"
points: [{at: "step 10", issue: "m_safe(new)≤7<m_safe(old) shows only that a safe plan exists at 7 MB; the F6 plans come from an Eq.8-cost DP, which need not pick it. The 'no extra gain at 9.09' half also needs both menus' chosen plans to be safe and accuracy to be flat once safe. A7 states neither.", fix: "Add an assumption (or prove for a risk-constrained DP) that at every B≥m_safe(A) the allocator's plan has R_u(b_u)≤θ_u for all u∈H, and that accuracy is insensitive to cost differences among safe plans. Or restate R2 for the risk-constrained allocator only."}, {at: "A2", issue: "The decision lives at 2-4-bit state (7 MB cliff, 72 MB). There F9 gives +0.825 nats at 4-bit uniform state and F4/F5 show runaway, so nothing supports a third-order remainder smaller than the exchange margins.", fix: "Restrict the second-order statement to KV 3-4 bit and state ≥6 bit until the A2 obligation (Taylor residual at stride≥128) passes at 2-4 bit. Below that, rank by direct difference plus error bound."}, {at: "A3", issue: "With per-token RTN the lost-update indicator I_s is set by the actual on-grid deployed trajectory (F9 idempotence), not by the reference trace. So the step-8 estimator's error is largest in the swamping regime and cannot be identified without stride-1 (G-44).", fix: "Label step-8 costs for state widths ≤4 as conditional predictions, and give them no decision weight in exchanges whose margin is smaller than the stride≥128 boundary-state prediction error."}, {at: "consequence", issue: "Consequence 1 makes D1 minimise teacher-forced C. F4 shows plans with lower teacher-forced JSD at every stride, stride 1 included, losing 5.7±1.4 pt with runaway, and step 7 gives C₂=4·JSD₂ when r≈q. Minimising C therefore picks the losing side unless higher-order or KL-tail terms differ, and the derivation gives no argument that they do.", fix: "Make D1's objective C subject to the step-10 risk constraints (R_u≤θ_u, θ fixed without benchmark data), or show that C and JSD order DW82/DG82 differently. Otherwise scope C as a teacher-forced loss model, not the accuracy decision rule."}, {at: "consequence", issue: "R1: α=κ_S/κ_K is defined through C itself, so it is circular. The only non-circular value, n_S/(8N)/h², is about 1/8 when n_S≈N and is left unreconciled with F7's 4.6e-4.", fix: "State that the joint DP uses the step-8 C directly and needs no α. Reconcile 4.6e-4 with n_S/(8N)/h² through Eq.8's actual normalisation (h, snapshot count) as an obligation."}]
counterexample: "none"
scope: "The decomposition C=Σc_u+Σx_uv+ρ holds for teacher-forced common-prefix loss over finite L under A1-A2. It is credible as a second-order model for KIVI KV at 3-4 bit and GDN state at ≥6 bit. At 2-4-bit state (cliff, 72 MB) it and its step-8 estimate are conditional on unchecked A2/A3. It does not by itself rank plans by accuracy (F4). The cliff/3-bit account (step 10) is a sufficient condition only after the allocator-safety assumption is added."
```
