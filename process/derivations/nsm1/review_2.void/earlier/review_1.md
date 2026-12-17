**판정: `valid`.** 증명 단계 중 성립하지 않는 곳은 없었고, A1–A7을 만족하면서 명제를 깨는 반례도 만들지 못했습니다. 다만 결정에 걸리는 두 지점이 있습니다.

- **(a)** 정리 2의 scalar 인증은 계산하는 데 드는 비용이 그것이 bound하는 정확한 L보다 큽니다.
- **(b)** 기록상 A7은 층을 가로지르는 교환에서 깨집니다. D1에서 승부가 갈리는 교환이 바로 층을 가로지르는 교환입니다.

## 1. 단계별 검산
- **단계 1:** δy_t = Eᵀ Φ(t,c_j)ᵀ q_t이고, 비용은 Σ‖q_tᵀΦE‖² = tr(EᵀOᵀOE)입니다. read 인덱스 c_j+1…c_{j+1}도 "update와 read 뒤에 저장"하는 순서와 맞습니다. 기준 전이 a(I−bkkᵀ)S + bkvᵀ에서 U_t는 상태와 무관하므로 A1에서 소거됩니다.
- **단계 2:** cyclicity, Ky Fan/Eckart–Young 하한, 그리고 W^{1/2}W^{†/2}가 range(W) 위의 사영이라는 사실로 W^{1/2}P_*R^{1/2} = C_r이 성립합니다. 예제도 다시 계산했습니다: C = diag(3,4)에서 비용은 16 대 9입니다.
- **단계 3:** P를 고정하면 E(G−W) = E(X−R) = 0이므로 교차항 두 개가 사라지고, 남는 κ 식이 맞습니다. 상계는 Frobenius CS → ‖D‖₂² → Cauchy–Schwarz 순서로 맞습니다.
- **단계 4–5:** Ξ_j = E_j − F_jE_{j−1}이고, 전개해 풀면 G_jj는 끊기지 않은 전체 Gramian입니다. 이중계상 경고도 맞습니다. PA(I−P) = −ab(Pk)((I−P)k)ᵀ도 확인했습니다.
- **단계 6:**
  - Rayleigh 부등식과 행렬 CS로 B_dir, B_time이 나옵니다.
  - G는 A1에 의해 계획과 무관하므로 γ_j도 p와 q에 공통이고, 그래서 δ(q)−δ(p) = ⟨X_q−X_p, K(X_q+X_p)⟩가 성립합니다.
  - 방향 반례를 확인했습니다. 대각 (½,½), trace 1, 행별 제곱이 같은데 이득은 (1−c²,0)과 (0,1−c²)로 갈립니다.
  - a=1, b=0이 GDN에서 경계값이라는 점은 문제가 되지 않습니다. k=e₁, b∈(0,1)로 바꾸면 이득이 a²(1−b/2)²(1−c²) 대 a²b²(1−c²)/4로 대칭적으로 뒤집히고, 대각 G도 두 세계에서 같습니다.
  - 시간 반례 (4 대 0)도 맞습니다.
- **단계 7–8:**
  - 전개식 ℒ(X)이 맞습니다.
  - 4차 모멘트 예제를 확인했습니다: diag(½,0) 대 I/4.
  - 등방 key이면 E[AᵀA] = a²(1−(2b−b²)/d)I입니다.
  - Neumann 급수와 PSD 보존, ρ-한계, dual-norm Hölder도 맞습니다.
- **단계 9–10:**
  - Σn² = N(N+1)(2N+1)/6, (1−r)^{-2}, (1−r²)^{-1}이 맞습니다.
  - reverse water-filling과 KKT 조건, ΔR = (n/2)log₂(AM/GM)이 맞습니다.
  - 정수 폭에서 다음 bit의 한계 이득은 (3/4)λ2^{−2r}이고, 한계 이득이 감소하므로 greedy가 최적입니다.
  - 한 가지 작은 문제가 있습니다. 단계 10 끝의 "R = mR_v"는 열 평균이 0일 때만 성립합니다. 단계 2는 raw 모멘트를 쓰고 A6는 중심화 모멘트를 씁니다.
- **단계 11:** F(q)−F(p) ≥ α(Δ₀−B_ex) − u_p − u_q가 맞습니다.
- **결과 7과 8의 수치:**
  - 16-token 버퍼는 4 bits/value입니다.
  - rank당 비용은 1/8 + 1/(4B)입니다.
  - 평균 rank 상한은 1.20 / 3.60 / 4.76 / 14.27입니다.
  - 0.422 = t₂₃,0.975/√24입니다.
  - 모두 맞습니다.

## 2. 반례
없습니다. 정리 1은 항등식과 Eckart–Young입니다. 정리 2는 Rayleigh/CS에서 나오는 충분조건과 명시적 구성입니다. 정리 3은 A4–A6 아래의 표준 결과입니다.

## 3. 가정
- **A1:** E-0139 하네스에서 성립합니다(ref 대 ref 0.0). fp32 대 bf16 차이와 p76의 chunk 경로(Frob 0.14–0.29)는 잔차로 처리해야 합니다.
- **A3:** 근거가 없습니다. 미래 Gramian과 경계 상태가 같은 key에서 만들어지므로 독립이라고 보기 어렵습니다. 도출도 κ를 따로 둡니다. 결과적으로 gate_claude의 "tail ≥ replay 오차이면 rank arm REJECT" 규칙은 이 도출에 따르면 유효하지 않습니다. κ는 음수일 수 있습니다.
- **A4:** 교차 모멘트가 0이라는 부분은 결정적 토큰별 재반올림 codec에 대해 그럴듯하지 않습니다(2609.30950: lag-1 상관 최대 0.23, 독립 잡음 예측 대비 readout 0.17–2.4배). 다만 A4는 Lyapunov 폐형식에만 쓰이고, 어떤 결과(consequence)도 거기에 의존하지 않습니다. 범위는 참조 해로만 남습니다.
- **A6:** 2–3 bit에서 Gaussian 고해상도 근사는 의심스럽습니다. 도출도 이를 이상적 참조로만 둡니다.
- **A7:** 기록이 층 간 공통 α를 기각합니다.
  - p73: K3를 켜면 층 0–11 비용은 ×0.15–0.30, 층 12–23은 ×0.9–1.5로 바뀝니다.
  - E-0138: 층 대역별 C/A 비가 0.030–0.351입니다.
  - 실측/(α·가격)이 층마다 1.2–7298로 달라집니다.
  - p76: 층 0–6의 cast-only 바닥이 w2 비용의 8–9 %입니다.
  - 따라서 국소 인증이 이전될 수 있는 범위는 많아야 같은 층(대역) 안의 교환입니다. 그런데 HG7의 이득은 층 10–17과 층 0 사이의 배분에서 나왔습니다(p73). 즉 결정적인 교환은 층을 가로지르는 교환이고, 그 범위에서는 이전되지 않습니다.

## 4. 결정
- **인증이 지름길이 아님:** Δ₀, B_dir, B_time, B_ex를 계산하려면 실제 replay 잔차 Ξ가 필요합니다. 또 ‖G_jj−γI‖₂, ‖G_ij‖₂ 또는 Hᵀ(HX)(전방과 역방향 전파 모두)도 필요합니다. 반면 정확한 L = ‖HX‖_F²는 전방 전파 하나로 끝나고, E-0139가 768 head × 폭 2개를 약 0.6 GPU-h에 이미 계산합니다.
  - 따라서 "마진을 통과한 교환에는 scalar 가격으로 충분하다"(결과 1)는 계산상 이점을 주지 않습니다.
  - 결과 3의 L₀→L_diag→L_dir→L 순서 비교도 selector를 바꿀 수 없습니다. 국소 최적 가격은 이미 head·폭별 실수(정확한 L)이기 때문입니다.
  - 배포 중인 S₀(Eq. 8)를 인증하는 데 필요한 |S₀−L₀| 역시 replay를 요구합니다.
- **task.md의 질문에 대한 답:** 국소 수준에서는 "행렬 모형이 필수가 아니다. 정확한 replay scalar로 충분하다"가 명제에서 바로 나옵니다. D1에서 남는 결정은 A7, 즉 국소 가격을 층 사이의 JSD로 옮기는 문제이고, 이 도출은 그것을 열어 둡니다.
- **행렬 구조가 결정을 바꾸는 곳:** 구조적 codec(K1의 rank, 방향별 폭)뿐입니다. 4.45 b에서 rank 상한이 1.2 (B=1)라는 결과가 그 우선순위를 이미 강하게 낮춥니다.

## 5. 가치
이미 알려진 부분:
- 가중 rank 최적해: Friedland–Torokhti 2007, generalized rank-constrained approximation, 의사역행렬 해.
- 시간 교차항 전개: 2612.12939 §5, note_gradfree §1.
- coherent 대 독립 스케일링: note_overwrite §4.
- reverse water-filling과 AM/GM coding gain: Cover–Thomas Thm 10.3.3, Gersho–Gray, 2608.14191.
- 4차 연산자 비식별성과 등방 평균 단일 감쇠: gate_codex의 지적.

새로운 부분:
- 교환 단위 인증 한계 B_ex와 그 계산 경로.
- 자연 쌍 보정 κ의 상계.
- 같은 scalar·대각·에너지 요약에서 최적 교환이 반대가 되는 명시적 구성(note_gradfree는 "바뀔 수 있다"고만 했습니다).
- key 축의 PA(I−P) 비폐쇄성.

note_gradfree의 `needs_derivation`(생략 항을 교환 마진에 대해 bound하라)을 정확히 채우므로 `known`이 아니라 `valid`로 둡니다.

```proof_review
verdict: "valid"
points: [{at: "consequence", issue: "Theorem 2's certificate needs the actual replay residuals Xi plus ||G_jj-gamma I||_2, ||G_ij||_2 or H^T(HX) (a forward and a backward pass). The exact local cost L=||HX||_F^2 needs only the forward pass, and E-0139 already computes it per head x width (~0.6 GPU-h). So 'scalar suffices where the margin passes' (consequence 1) gives no cheaper selector. The L0->L_diag->L_dir->L ladder (consequence 3) cannot change the D1 selector, because the exact local price is already one real per head x width. Certifying the deployed S0 (Eq. 8) also needs replay, through |S0-L0|.", fix: "Either derive an a-priori bound on ||Xi_j|| from codec parameters (grid step, scales, PW queue) so the certificate is computable before replay, or drop the ladder: use the exact replay L as the local price and spend the test on A7."}, {at: "A7", issue: "A common alpha across layers is contradicted by the records: p73 K3-on rescales layer 0-11 costs x0.15-0.30 vs x0.9-1.5 for layers 12-23; E-0138 C/A ratio is 0.030-0.351 by band and measured/(alpha*price) is 1.2-7298 by layer; p76 layers 0-6 have a cast-only floor of 8-9 %. The decisive D1 exchanges are cross-layer (p73: HG7's gain comes from layers 10-17 vs layer 0).", fix: "Restrict local certification to same-layer (same-band) exchanges. For cross-layer exchanges use only direct paired whole-plan JSD replay (note_gradfree §5 check). Make consequence 3's first exchange explicitly same-layer or cross-layer and state which certificate applies."}, {at: "step 10", issue: "'R = m R_v' and 'D_r = m x (dropped eigenvalues)' hold only for zero column means. Step 2 uses the raw second moment, A6 the centered one. With a nonzero mean the rank solution and the water-filling solution do not lie in one family.", fix: "Use the raw second moment in A6 too, or subtract the mean in step 2 and charge it separately in the storage cost."}]
counterexample: "none"
scope: "Theorem 1 (one-cut identity, repeated-store recursion) and Theorem 2 (signed full-horizon expansion, scalar sufficient condition, insufficiency constructions) hold exactly for fixed-input single-head replay, which E-0139's harness satisfies (ref vs ref 0.0). The weighted rank optimum D_r holds only under the product law (A3); for natural pairs it is neither a lower nor an upper bound without the kappa bound, so the gate_claude 'tail >= replay error -> REJECT' rule does not follow. The Lyapunov closed form (A4-A5) and AM/GM gain (A6) are ideal references only and no decision uses them. Transfer to plan JSD is not certified across layers (A7 contradicted by p73/E-0138/p76); at most within a layer band, and not for layers 0-6 under K3 or for heads saturated at 2-3 bits."
open: [{assumption: "A7", decision_it_changes: "Whether a local (exact-replay) exchange price can rank D1 plans at all, especially cross-layer exchanges (layers 10-17 vs 0-5)", cheapest_check: "Argument from data in hand already rules out a common alpha across layers (p73, E-0138). For one preselected same-layer equal-byte 3->4 exchange, run paired whole-plan replay on the existing p76 traces (~0.06 GPU-h per plan, clustered by prompt) and compare its sign with the local L difference."}, {assumption: "A3", decision_it_changes: "Whether the weighted-SVD tail can admit or reject the K1 rank arm", cheapest_check: "Storage argument first: rank <= 1.2 (B=1) and <= 3.6 (B->inf) at 4.45 b. If the arm survives, on the E-0139 8 traces compute natural-pair vs shuffled-pair cost for one fixed P (forward only, <= 0.5 GPU-h)."}, {assumption: "A6", decision_it_changes: "Whether a direction-allocated width codec (repaired K2) is predicted to beat uniform-width Hadamard", cheapest_check: "From the same capture, on CPU, compare the actual integer-width GGA distortion per direction in the eigenbasis with lambda*2^{-2r}, and the AM/GM-predicted gain with the measured uniform-vs-direction gain in the same basis."}, {assumption: "A4/A5", decision_it_changes: "Only whether the Lyapunov reference can be used; no D1 decision", cheapest_check: "From E-0139 replay records, the lag-1 correlation between Xi_t and A_t E_{t-1} and the size of C_t relative to Q_t."}]
predictive: "not ready: no derived numbers (fraction of 3->4 exchanges where Delta0 > B_ex, kappa/L_prod, per-head AM/GM gain, D_r at the feasible rank); no fitted constants and no held-out fact (it declines to explain E-0138 -18.75 or the E-0139 ratios 0.0037/0.0075); the rival's prediction on the same facts (channel-aware diagonal Gramian 2609.30950 = L_diag, fixed-Hadamard uniform width) and where they diverge are not stated."
```
