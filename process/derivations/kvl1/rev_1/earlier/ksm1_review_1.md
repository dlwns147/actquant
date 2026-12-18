# ksm1 증명 검토 (KSM-1: 부호 있는 답변 마진 기반 KV 비용)

**결론: 수학은 맞습니다(틈 없음). 다만 결정에 기여하는 내용은 기존 결과의 재진술이어서 판정은 `known`입니다.** 현 incumbent 유지 결정은 정리에서 나오지 않고 E-0108의 포화 관측과 두 gate의 판단에서 나옵니다.

## 1. 단계별 검산 (모두 따라감)
- **1단계 (유한 softmax 변화):** 재가중 확률 ρ와 d_a의 두 분해가 정확히 맞습니다. 중심화 항은 Σ(ρ−π)=0으로 사라집니다.
- **2단계 (총변동 상계):**
  - 총변동 TV를 기댓값 식으로 쓴 것과, 볼록성에서 나온 현(chord) 상계 2(b−μ)(μ−1)/(b−1)가 맞습니다.
  - μ=√b에서 최댓값 (√b−1)/(√b+1)=tanh(r/4)이 나옵니다.
  - 따라서 ‖Σ(ρ−π)v‖ ≤ TV·diam 도 성립합니다.
- **3단계 (실제 logits = F_t(R)):**
  - (위치, 층) 인과 순서로 귀납하면 성립합니다.
  - K의 채널별 g128 그룹은 봉인 전에 128개 입력이 모두 확정되므로, 귀납 안에서 그룹 scale도 실제값과 같습니다.
- **4단계 (선형화 잔차):** f(R)−f(0)−wᵀD = wᵀU + ∫(∇f(aR)−∇f(0))ᵀR da 입니다. 각 항의 상계(Cauchy–Schwarz, aH‖R‖²의 적분, ‖R‖≤‖D‖+η)가 정리 1의 ε와 일치합니다.
- **5단계 (분기 구간):** 분기 구간과 평균의 단조성이 맞습니다. 첫 토큰의 KV 효과가 0이라는 주장은 E-0108 report 27–28행(한 번에 BF16 prefill, 코드는 prompt 끝부터 적용)과 일치합니다.
- **6단계 (반례 구성), 수치 재계산:**
  - 양자화 값: Q₂(0.24)=1/3, Q₄(0.24)=4/15 맞습니다.
  - 출력 변화: Δ₁,₂≈0.000946, Δ₁,₄≈0.000262, Δ₂,₂≈0.002421, Δ₂,₄≈0.000647.
  - 마진: m_p≈−0.00125, m_q≈+0.00190.
  - 도함수 상계(a′₁>0.0095, a′₂<0.030, a′₂>0.0234, a′₁<0.011)와 O(p)<O(q)의 인수분해가 맞습니다.
  - Q(p)<Q(q)는 두 층의 λ가 같을 때 성립합니다. λ는 구성에서 정할 수 있으므로 존재 주장으로는 충분합니다.
- **7단계:** 부호 반전 구성과 uniform 0 / 교환 ±1 구성이 맞습니다. 같은 calibration 표본에서 직접 선택이 우세하다는 결과는 자명합니다.
- **8·10단계 산술:** 모두 재계산해 일치했습니다.
  - Hoeffding 지수 −na²/2, z 값 2.241 / 2.394 / 2.498.
  - 반폭 5.60 / 5.99 / 6.25 / 10.58 pp, 0.0279, 3,582.
  - 토큰 수 42,991,616, 2.388 GPU-h.
- **9단계 장부:** 64·104=6,656이 맞습니다. 73,924,752−2,048·6,656=60,293,264이고, 여기서 169,345,168과 176,160,912가 나옵니다.

## 2. 반례 시도
가정 A1–A7을 만족하면서 정리 1–4를 깨는 구성은 찾지 못했습니다. 정리 3은 존재 명제라 반례가 성립할 수 없고, 정리 1·2는 조건부 상계입니다.

## 3. 가정과 적용 범위
- **A4 (결정론적 greedy):** CHARTER 84행에 따르면 MATH/긴 출력 평가는 모델 권장 sampler(temperature/top-p)를 씁니다. 따라서 정리 2는 greedy RULER(E-0108 report 30행)에만 적용됩니다. D1의 긴 출력 쪽은 적용 범위 밖입니다.
- **A2 (상태 FP32 고정):** D-141의 최종 목표는 저비트 GGA+PW 상태를 포함한 공동 archive입니다. 상태 codec은 R로 표현되지 않으므로, FP32 상태 단면에서만 성립합니다.
- **A3 (H, η, ν):** 이 상수들의 상계가 전혀 없습니다. 미계산 분기에 [0,1]을 주면 16K 다토큰 답변에서는 L≈0, H≈1이 되어 정리 2가 사실상 공허합니다.
- **A7 (장부 선형성):** E-0137에서 잰 것은 uniform K3의 기울기 하나뿐입니다. 혼합 폭 교환의 arena는 측정되지 않았습니다.

## 4. 결정이 정리에서 나오는가
- task의 두 갈래 중 "순위 차이를 도출할 수 없다"는 쪽은 정리 3이 오히려 반박합니다. 모형류 안에서는 차이를 도출할 수 있습니다.
- 그런데 대상 모델에서 그 차이가 나타난다는 쪽은 보이지 않았습니다.
- 따라서 "기존 목적 유지"는 정리의 귀결이 아니라 기본값입니다. 근거는 E-0108 report 38–40행(모든 arm이 A0 대비 0.011 이내)과 gate의 5 pp step-0 규칙입니다.

## 5. 가치
결정에 쓰이는 세 결론이 모두 이미 있습니다.
- **크기 기반 목적은 부호를 정하지 못한다:**
  - 2608.06564의 부호 있는 마진 모형(task.md Codex gate)
  - CAK-1 11단계의 순위 일치 조건
  - G-0151/0152
- **같은 표본에서는 직접 calibration이 우세하다:** 두 gate의 reason
- **현재 자료로는 비식별이고 포화되어 있다:** Claude gate의 feasibility 지적, E-0108

수학 도구도 표준적입니다.
- 지수 tilt는 softmax 재가중의 정의 그대로입니다.
- TV ≤ tanh(r/4)는 log-ratio가 유계일 때의 알려진 총변동 상계입니다(차등 프라이버시의 (e^ε−1)/(e^ε+1)에서 ε=r/2).
- 나머지는 Lipschitz-gradient Taylor 잔차와 구간 분기입니다.

새로운 부분은 두 가지입니다. 둘 다 결정을 바꾸지 않습니다.
- E-0108 경로에서 첫 토큰의 KV 효과가 0이라는 점. first-token flip 모형을 이 경로에 쓸 수 없다는 범위 정리입니다.
- 실제 codec 좌표에서 만든 toy 반례.

## 6. 미확인 가정 (결정에 미치는 영향 순)
1. **A3:** 대상 모델에서 인증 가능한 역전이 하나라도 있는지를 정합니다. 가장 싼 검사: 개발 prompt 한 개, 반대 방향 K2↔K4 교환 두 개에서 wᵀD와 실제 마진 변화의 차이(총 잔차)를 |wᵀD|와 비교합니다. 순전파·역전파 1회 + 실제 실행 2회입니다.
2. **A5/A7:** 교환 메뉴가 같은 peak에서 합법적인지를 정합니다. 가장 싼 검사: packed 엔진에서 혼합 교환 계획 하나의 16,384 예약 allocator high-water를 측정해 169,345,168 B와 비교합니다.
3. **A2:** 개입 그래프가 완전한지를 정합니다. 가장 싼 검사: 한 prompt에서 R을 기준 그래프에 주입해 logits를 재현합니다.
4. **A4:** 범위를 RULER greedy로 제한하는 논증으로 해결됩니다.
5. **A6:** 생성 prompt의 seed/template 중복을 확인합니다.

```proof_review
verdict: "known"
points: [{at: "consequence", issue: "The keep-incumbent decision does not follow from Theorems 1-4. Theorem 3 refutes the task's 'no ranking difference derivable' branch inside the model class, and the target-model branch is not shown. 'Keep' rests on E-0108 saturation (report l.38-40) and the gates' step-0 rule.", fix: "State the decision as a default from F3 and the gates, not as a consequence of the theorems; or derive a bound on the mixed-plan oracle spread from measured residuals."}, {at: "statement", issue: "The decision-relevant content is already known: sign is not determined by magnitude (2608.06564 signed margin model; CAK-1 step 11 rank-agreement condition; G-0151/0152), direct calibration dominates in-sample (both gates' reason), non-identifiability/saturation (Claude gate feasibility note). The tools are standard: exponential tilt, the bounded-log-ratio TV bound tanh(r/4) (DP (e^eps-1)/(e^eps+1) with eps=r/2), the Lipschitz-gradient Taylor remainder, interval branching.", fix: "Claim only the new pieces: zero first-token KV effect on the E-0108 one-shot prefill path, and the codec-exact toy reversal."}, {at: "A4", issue: "CHARTER l.84: the long-output suite uses the recommended sampler, not greedy, so Theorem 2 covers only greedy RULER.", fix: "Restrict the scope to greedy long-input tasks, or prove a version conditioned on shared random numbers."}, {at: "A2", issue: "The D1 target (D-141) has low-bit GGA+PW state. The state codec is not represented by R, so the theorems hold only on the FP32-state slice.", fix: "Add the state-codec intervention node, or keep the FP32-only scope explicit."}, {at: "A3", issue: "No valid H or eta exists. With [0,1] for uncomputed branches over 16K multi-token answers, L~0 and H~1, so the Theorem 2 certificate is empty in practice.", fix: "Report the certified-coverage fraction; use the per-case directly computed total residual as the derivation itself proposes."}]
counterexample: "none"
scope: "Fixed-W4, FP32-state slice; greedy RULER-type generation with the whole prompt prefilled in BF16 (E-0108 path); conditional on per-prefix H, eta, nu. Ledger predictions hold for uniform K3 (E-0137 measured); for mixed swaps they are nominal until measured. Not long-output sampled benchmarks, not low-bit-state joint plans."
open: [{assumption: "A3", decision_it_changes: "whether any residual-certified signed-vs-distortion reversal exists on Qwen3.5-4B, i.e. whether the signed selector has any use", cheapest_check: "one dev prompt, two opposite K2<->K4 swaps: compare live margin change minus w^T D with |w^T D| (one fwd+bwd plus two live forwards)"}, {assumption: "A5/A7", decision_it_changes: "whether the K2<->K4 / V2<->V4 swap menu is legal at equal measured peak", cheapest_check: "packed-engine allocator high-water for one mixed swap plan at 16,384 reservation vs predicted 169,345,168 B"}, {assumption: "A2", decision_it_changes: "whether D/R decomposition (and U) is complete enough to attribute margin changes to KV reads", cheapest_check: "inject measured R into the reference graph on one prompt and compare logits"}, {assumption: "A4", decision_it_changes: "whether Theorem 2 applies to MATH/ZebraLogic long output", cheapest_check: "argument: CHARTER l.84 sampler -> restrict to RULER greedy"}, {assumption: "A6", decision_it_changes: "whether dev/verdict intervals generalize", cheapest_check: "seed/source/template duplicate scan of generated prompts"}]
predictive: "not ready: the only non-judgmental numbers are ledger/arena arithmetic and the toy margins; the decision quantities (mixed-menu spread, signed-vs-rival gain) are given as [0,100]/[-100,100] pp or a judgmental 0; eta/H/nu are neither fitted nor bounded; the held-out check (16K mk3/vt = 1.00) is in-report and saturated; the rival predicts identically on every fact used, so no divergence is testable yet"
```
