# tvs1 검토 (판정: **valid**)

## 1. 단계별 검토

- **1단계 (정리 1)**: P 접두사와 Q 접미사를 잇는 망원 분해, 삼각부등식, 가치함수 항등식 E_QF−E_PF=Σ⟨q_t−p_t, V^Q⟩는 모두 성립합니다. A0 기준의 추가 항을 다룬 처리도 맞습니다.
- **2단계**: 포화 산술(1/16384, Pinsker 0.0949, ×4096=388.6)이 맞습니다.
- **3단계 (정리 2)**: 정의상 J=L−EC+EI이 됩니다. C=Σ_k min(P_k,N_k)≥0이고 |I|≤d(r)입니다. Möbius 역변환으로 r가 크기 2 이상 상호작용의 합이라는 결과도 성립합니다.
- **4단계**: top-1 반례와 투영 반례(−0.1 대 +0.1)는 성립합니다.
  - 사소한 오류가 하나 있습니다. 무작위 부호 예시에서 공동 변화 (2a,−2a)가 확률이 되려면 a≤1/4여야 합니다. a∈(1/4,1/2)이면 확률이 음수가 됩니다.
  - 존재 주장 자체는 유지되므로 판정은 바뀌지 않습니다.
- **5단계 (정리 3)**: G=g+K_X−K_Y, 부호 규약, d(w+v)−d(w+u) 표현, 구간 [ĝ−ε_g−ρ, ĝ+ε_g+ρ]가 모두 맞습니다. 단위 비용과 감소하는 한계효용 조건에서 greedy가 최적이라는 판정도 표준 결과입니다.
- **6–7단계 (정리 4)**:
  - softmax 미분, TV의 일차 계수, 제곱 응답의 이차 계수가 맞습니다.
  - 승격 이득 α2^{-b}/2와 3κ4^{-b}/4, 역전 조건, κ=kα²일 때 m_B=3k·m_A²(단조 변환이므로 순서 동일)가 맞습니다.
  - 라그랑주 해 log₂(α_i/α_j)와 ½log₂(κ_i/κ_j)가 맞습니다.
  - A와 E의 분기 예시(0.020/0.010 대 0.0024/0.0060)를 재계산한 결과가 일치합니다.
- **8단계**: φ''(0)=2f(0)가 맞고, 4^{0.8}=3.031, 4^{1.2}=5.278, 3배 바닥에서 [2/3,4/3]도 맞습니다.
- **9단계**: 로그 오즈 미분과 ±a 예시가 맞습니다. D는 정수 선형 최적화로 바르게 정식화되었습니다.
- **10단계 수치**: 44.11, 0.0638, 241.28, 0.9658, 0.1223, 두 정규 구간을 모두 재계산했고 일치합니다.
- **11단계**: q′=(0.2,0.8,0)에서 TV=0.4로 맞습니다.
- **12단계**: z=2.576, SE 1.165/1.614, 반폭 4.16, 약 1153문항, 44.68/14.04/62.68 GPU-h가 모두 맞습니다.

결론이 따르지 않는 단계는 없습니다.

## 2. 반례 시도

A1–A8을 만족하면서 정리 1–5를 위반하는 경우를 찾지 못했습니다.
- 정리 1–3은 정의상의 항등식이거나 삼각부등식입니다.
- 정리 4와 5는 존재 주장이며, 본문의 구성 예시가 그 존재를 실제로 보입니다.

## 3. 가정 검토

**A3은 배포 K3 경로에서 기록상 이미 거짓입니다.**
- E-0145에 따르면 K3를 켜면 잔차의 10⁻³배 주입에서도 |dL|≈0.09입니다. cell 중앙값 |dL|은 0.23입니다.
- 즉 응답이 주입 배율 세 자릿수 범위에서 거의 줄지 않습니다. K3를 끄면 선형입니다(비율 1.03).
- 따라서 정리 4, 6–7단계, A7 비교, β 예측은 다음 범위에만 적용됩니다.
  - K3를 끈 경로
  - 출력이 이후 K3 write에 도달하지 않는 head (마지막 attention layer 이후의 head)
- 배포 경로의 TV는 6단계의 분기 사건 D가 지배하는 유한 응답입니다.

**A5는 그것이 대체하려는 측정으로만 확인할 수 있습니다.**
- 정리 2에서 고립 자료로 얻을 수 있는 상계는 |K_X−K_Y| ≤ L(X)+L(Y)+E d(r_X)+E d(r_Y)뿐입니다.
- 이 값은 g보다 작아질 수 없습니다.
- 그러므로 단독 가격으로 교환을 인증하는 경로는 공동 측정보다 결코 싸지 않습니다.

**A8은 정리 1–5 어디에도 쓰이지 않습니다.**
- 10단계의 s1 "보류 draw"는 같은 E-0145 보고서에 이미 있는 값입니다. 따라서 사후 검산이지 예측이 아닙니다.

나머지 가정(A1, A2, A4, A6, A7)은 사용되고 있고, 범위도 정확히 명시되어 있습니다.

## 4. 결론 (결정)

결론인 "7 MB/K3에서 clean Eq. 8 유지, TV 후보는 미결"은 정리 5와 11단계에서 따릅니다. k3b1(iii), drr1과도 일치합니다.

다만 계획 수준의 결정에는 A5와 가법성이 필요 없습니다. 실제로 경쟁하는 서로 다른 계획 b_A, b_B를 공동 재생해 J(b_A)−J(b_B)를 직접 비교하면 됩니다. 단독 가격 경로는 선별용으로만 남기는 것이 맞습니다.

## 5. 가치

- 정리 1은 표준 hybrid/simulation 논증으로, 2607.19510 Thm 1에 해당합니다. 정리 2–3은 초등적 항등식입니다.
- 이전 도출들과 문헌에 없는 내용은 두 가지입니다.
  - κ=kα²이면 배분이 동일하다는 결과. 이는 Claude gate가 주장한 "log 폭 분산 2배"와 "고엔트로피 위치로 비트 이동"을 반박합니다.
  - A와 E가 실제로 다른 계획을 고르는 구성 예시.
- 이 두 결과는 시험 설계를 바꾸지만, 현재 결정은 바꾸지 않습니다. 따라서 `known`이 아니라 `valid`로 판정합니다.

## 6. 미확인 가정 순위

1. **A3과 분기 영역**: 후보 자체가 존재하는지(종료 대 PARK)를 바꿉니다. 이미 가진 E-0145 자료가 β≈0, 즉 분기 지배를 시사합니다.
2. **A7 (순서 동일성)**: A의 계획이 B나 E와 다른지 여부를 바꿉니다.
   - A와 E가 같은 계획을 고를 충분조건은 e_u(b)/a_u(b)²가 모든 head와 폭에서 공통인 것입니다.
   - 근거: 국소 Gaussian 응답이면 E|X|=√(2/π)·sd이므로 둘의 차이는 head별 꼬리 두께(burstiness)뿐입니다.
   - 가장 싼 점검: E-0145 p1 행에서 head와 폭별 E[dL²]/(E|dL|)²를 CPU로 계산합니다. 대리 지표입니다.
3. **A5**: 계획 단위의 직접 공동 비교로 대체하면 필요가 없어집니다.
4. **A6**: 길이와 think-end 근접도로 층을 나눈 창에서 확인합니다.
5. **A2**: E-0145는 prompt-chunk read(raw bf16)를 모형화하지 않았습니다.
6. **A4**: 측정 바닥 근사에만 쓰입니다.
7. **A1**: 샘플러 정의를 확인하는 수준입니다.

## 7. 예측 준비도: **not ready**

- 예측이 사후 검산(A8, E-0144 s1), 구성 예시, 또는 gate가 정한 판단 기준뿐입니다.
- 적합한 상수로 보류된 사실을 예측한 사례가 없습니다.
- 경쟁 모형의 예측은 [−100,100] pt 구간뿐이라 두 모형을 구분할 수 없습니다.
- β 예측에서 기록이 가장 강하게 시사하는 β≈0 분기 지배 결과가 빠져 있습니다.

```proof_review
verdict: "valid"
points: [{at: "A3", issue: "E-0145 shows that on the deployed K3 path even a 1e-3 residual injection gives |dL|≈0.09 (median 0.23 at full scale), so the response barely shrinks over three decades of injection size; the records show A3 false there for any head whose output reaches a later K3 write. Theorem 4, steps 6–7, A7 and the β∈[0.8,1.2] vs β=2 predictions have no domain on that path.", fix: "Limit Theorem 4/A7 explicitly to the K3-off path and heads after the last attention layer; add a branch-dominated outcome (β≈0, response insensitive to the step size) as a third prediction with a refutation criterion, and read A on the deployed path only as a finite-TV objective that competes with E."}, {at: "A5 / step 5", issue: "From isolated data Theorem 2 only gives |K_X−K_Y|≤L(X)+L(Y)+E d(r_X)+E d(r_Y), which can never be smaller than g; A5's check is the joint measurement of G it is meant to replace, so certification by isolated prices is never cheaper than measuring jointly.", fix: "Decide at the plan level by jointly replaying the distinct plans b_A, b_B and comparing J(b_A)−J(b_B) and accuracy directly; keep A5 and the additive table only as a screen."}, {at: "A8", issue: "Not used by Theorems 1–5; the s1 'held-out' check uses values already in the same E-0145 report, so it is not a prediction.", fix: "Drop A8 from the assumptions or label it a diagnostic; do not count it as predictive evidence."}, {at: "statement (value)", issue: "Theorem 1 is the standard hybrid bound (2607.19510 Thm 1) and Theorems 2–3 are elementary identities; the decision (Eq. 8 stays) matches k3b1(iii) and drr1. The new content (κ=kα² ⇒ same plans; A-vs-E constructive split) changes the test design, not the decision.", fix: "State the contribution as refuting the gate's 'doubled spread / entropy' mechanism and as the condition (common e_u/a_u² ratio) under which A and E pick the same plan."}]
counterexample: "none (Theorems 1–3 are identities or triangle inequalities; Theorems 4–5 are existence claims backed by valid constructions. Minor slip: the random-sign example in step 4 needs a≤1/4 for q to be a distribution, which does not change the claim)"
scope: "Theorems 1–3 and 5 hold for any common prefix law under A1–A2 (with A5/A6 only for single-exchange certification/transfer). Theorem 4 and the A7 comparisons hold only where A3 holds: the K3-off path or heads not upstream of a later K3 write, which E-0145 shows is not the deployed K3 path. Theorem 5's non-identification applies to the E-0144/E-0145 records as they stand."
open: [{assumption: "A3 (and the branch-dominated regime)", decision_it_changes: "whether a first-order TV mechanism exists at all on the deployed path (candidate closes vs stays PARK)", cheapest_check: "data in hand: E-0145 |dL| vs ε with K3 on/off already suggests β≈0; then the 16-head ε sweep with payload hashes"}, {assumption: "A7 / order equivalence (e_u/a_u² common across heads and widths)", decision_it_changes: "whether A's plan differs from B/E at all (if identical, the allocation contribution closes)", cheapest_check: "CPU on E-0145 p1 rows: E[dL²]/(E|dL|)² per head and width as a tail-heaviness proxy; then exact a,e on the 16-head table"}, {assumption: "A5", decision_it_changes: "certification of a single exchange by isolated prices (not needed for the plan-level decision)", cheapest_check: "argument: replace with jointly replaying b_A, b_B on non-benchmark windows"}, {assumption: "A6", decision_it_changes: "transfer from 512-token windows to 16K generation", cheapest_check: "repeat the exchange sign on prefixes stratified by length and think-end proximity"}, {assumption: "A2", decision_it_changes: "equal-byte feasibility and whether prompt-chunk reads match", cheapest_check: "DB7 byte counter plus one request's prompt/decode boundary (E-0145 did not model raw bf16 prompt-chunk reads)"}, {assumption: "A4", decision_it_changes: "only the noise-floor approximation (β=2 limit)", cheapest_check: "repeat runs: zero-difference mass and sign asymmetry"}, {assumption: "A1", decision_it_changes: "applicability of the sequential bound and the accuracy identity", cheapest_check: "check sampler mask, probability sum and cap on one prompt"}]
predictive: "not ready: the only numbers are post-hoc checks (A8, E-0144 s1), constructed examples, or thresholds set by the gate; no constant is fitted on the facts and then used to predict a held-out fact; the rival's prediction is only [−100,100] pt so the models cannot be told apart; the β≈0 branch-dominated outcome that E-0145 points to is missing from the predictions."
```
