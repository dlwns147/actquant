**Verdict: gap.** It is a local gap in one corollary of Theorem 1, the affine lemma. Theorems 2–4, and every number in steps 13–15, check out. Once the gap is fixed, the part that bears on the decision is already known from earlier work.

## 1. Steps
- **Step 1** holds: the old code's new grid point is ax + (1−λ)d₋ + λd₊.
- **Step 2 does not follow as stated.** The claim |d₋|, |d₊| ≤ ‖u‖∞ needs min_i x_i = m and max_i x_i = M. That means the old values must actually reach the old endpoints, i.e. codes 0 and L occur. Neither §3 nor A3 says this. §3 calls m′, M′ the "actual" new min and max, but calls m, M only the "existing endpoints". A3 only requires the old values to be points on the old grid.
  - Counterexample to the corollary |R| ≤ min{Δ′/2, |u| + ‖u‖∞}:
    - b = 2, L = 3, old grid m = 0, M = 3, old values {1, 2, 3}, a = 1, u = 0.
    - New grid {1, 5/3, 7/3, 3}. The value 2 rounds with |R| = 1/3, but the bound gives 0.
  - The main bound, min{Δ′/2, |u − [(1−λ)d₋ + λd₊]|} = 1/3, still holds.
  - Fix: assume the old reconstructed group contains codes 0 and L. Exact min–max quantization of the same group guarantees this.
- **Step 4** holds, term by term: Z = AₜO + F₀V₀ᵀ, u = −aβk(kᵀO) + F₀V₀ᵀ, and X′ − (AX + B) = R^G + J_P + J_N. This matches note_stb1cause.
- **Step 5** holds: d(·) is 1-Lipschitz, |R| ≤ d(Z) + 2|e_in| + |e_out|, and the old code is still in the codebook. h′/2 = s′ is exact for {±1, ±3}. The saturation term is correct.
- **Step 6** holds: the δ identity is exact.
- **Steps 8–9** hold: C = D + H, and Cauchy–Schwarz gives g ≤ T+1. I checked the geometric ratio [(1+a)/(1−a)]·[(1−aᵀ)/(1+aᵀ)].
- **Step 12** holds: |√C − √C̃| ≤ ε by the reverse triangle inequality.
- **Steps 13–15** reproduce:
  - G^A = 2.1092e−4 / 2.7013e−4, m_A = 0.1231.
  - G^R = 3.2042e−6 / 1.6155e−5, m_R = 0.6690.
  - κ₁ = 0.01519, f₁ = 0.44570, R̂₂₉(6) = 9.654e−6, m̂ = 0.579.
  - The interval [1.321e−6, 2.166e−5], the boundary 1.8455e−5, and the ratios 49/961, 8.74× and 4.98×.

## 2. Counterexample
Only the one against Theorem 1's corollary above. That example needs an old grid whose endpoints are not reached, which exact min–max cannot produce for the same group. It does not touch Theorems 2–4.

## 3. Assumptions
- **A1:** holds for p1 (ref vs ref 0.0). For p4, ref vs torch is ≤ 4.8e−5, which goes into J_num.
- **A2, A3:** taken from the code read. Whether the archived code is byte-identical to the code that ran is unchecked, as the derivation admits.
- **A5:** unestablished, and it is all of Theorem 3's decision part.
- **A6:** p4 already shows that V = A fails by 12–760×, and CAK-1 shows signed cross terms. So any joint plan built from these prices is out of scope.
- **A7:** already refuted on the held-out cell.
- **Scope issue the derivation does not mention:** the model line and A1 put DRR-1 on fixed W4 AWQ. But Theorem 4's constants come from E-0139 p4, which ran on unquantized bf16 Qwen3.5-4B (p4 report line 47, where the W4 loss differed by 3–4%), with arm E's GGA weights. So Theorem 4 holds for bf16-model inputs, not the deployed W4 path.

## 4. Consequence
"Keep 2K Eq. 8" follows only as a default. The one identified swap leaves the choice unchanged, and nothing else is identified. That fits the statement, but it holds for the bf16 p4 inputs. Dropping K3's knee rule and affine single-pass price follows from step 7 and the codec mismatch.

## 5. Value
- R = V − U − 2C^W, the four-cell signed contrast, and "keep Eq. 8" were already derived in note_replayratio §2. E-0139 p4 then measured them ("srp1의 replay 가격은 이 교환의 폭 결정을 바꾸지 않는다", i.e. the replay price does not change this swap's width choice).
- C = D + H, and cross terms vanishing under conditional centering, are LoReS Prop. 3 / note_replayratio §1, and the derivation says so itself.
- The new piece is Theorem 2: a reuse-the-old-code bound on the real GGA symmetric codebook, with refit, saturation and arithmetic terms. It is correct and elementary, but no price or decision uses it.
- So once step 2 is fixed, the decision-relevant content is `known`.

```proof_review
verdict: "gap"
points: [{at: "step 2 (Theorem 1 corollary)", issue: "|d_-|,|d_+| <= ||u||_inf needs the old values to attain m and M; A3 only says the old values lie on the old grid. With old grid {0,1,2,3}, old values {1,2,3}, a=1, u=0: the new grid is {1,5/3,7/3,3} and value 2 has |R|=1/3, but the corollary bound is 0.", fix: "Add to the affine setup: the old reconstructed group contains codes 0 and L (exact min-max quantization of the same group guarantees this). The first form of Theorem 1 is unaffected."}, {at: "statement (Theorem 4) / A1", issue: "The model line and A1 put the claim on fixed W4 AWQ, but all eight constants come from E-0139 p4, which ran on unquantized bf16 Qwen3.5-4B (W4 loss differs 3-4%) with arm E GGA weights. The 0-head change is shown for bf16 inputs only.", fix: "State the scope as bf16-model inputs, or rerun p4 on the W4 AWQ copy before claiming the W4 swap."}, {at: "consequence 1", issue: "'Keep Eq. 8' and the R contrast restate note_replayratio §2 and the E-0139 p4 result; Theorem 3 restates LoReS Prop. 3 and the note_replayratio §1 decomposition. Only Theorem 2 is new, and no decision uses it.", fix: "Present DRR-1 as a codec-error account (Theorem 2 plus K3's refutation), not as decision evidence; cite p4 and note_replayratio for the decision."}]
counterexample: "Against the Theorem 1 corollary only: b=2, old grid m=0, M=3, old values {1,2,3}, a=1, u=0 gives |R|=1/3 > 0. Fixed by an attained-endpoint premise. None against Theorems 2-4."
scope: "Theorem 2: the fq125 GGA+PW-S8 branch read here (symmetric codebook, positive binary16 factors, nearest final codes), fixed-input open loop, with e_in, e_out, e_old, J_num kept. Theorem 3: any fixed linear read, but its decision part rests on unestablished A5. Theorem 4: the single L21 h1/h29 4<->6 swap on 237 cuts of 24 traces at the 2K adjoint, bf16 Qwen3.5-4B inputs; no other head, no W4 path, no joint KV x state claim."
open: [{assumption: "A6 (additive head + KV prices with a bounded remainder and unit conversion)", decision_it_changes: "Any joint KV x state split or currency factor; without it, a state-only swap cannot move bytes between KV and state", cheapest_check: "Data in hand: compare existing same-budget joint plan pairs (E-0140 / CAK-1) on the summed component price contrast vs the measured joint JSD contrast"}, {assumption: "Scope of p4 (bf16 model) vs W4 AWQ deployment", decision_it_changes: "Whether the h29 6-bit choice is shown on the deployed model", cheapest_check: "Argument first: m_R's lower 95% bound of 0.52 against a 3-4% input shift probably survives. Otherwise rerun p4_139.py on the W4 copy (~0.2 GPU-h)"}, {assumption: "A5 (transported surrogate error epsilon below the swap margin)", decision_it_changes: "Whether one reference pass can decide any undecided swap instead of per-width replay", cheapest_check: "Run the step-11 non-recursive surrogate on the existing p4 cuts for h1/h29 x 4/6 on CPU and compute ||L(x - x~)|| against G29-G1 = 1.3e-5"}, {assumption: "A2 (archived fq125 = code that ran)", decision_it_changes: "Whether Theorem 2 applies to the measured path", cheapest_check: "Hash and diff the archived vs remote _gga/_codes/_half/_fp8/_fdec plus the FAST flag (CPU, minutes)"}, {assumption: "A4 (stored read vs emitted read)", decision_it_changes: "Whether p1 prices can stand in for emission JSD", cheapest_check: "Reconstruct one token's emitted read vs q^T X from the existing capture"}]
predictive: "not ready: the one derived held-out prediction (A7, R29(6)=9.654e-6) misses by 1.75x. The fresh rival and A7 give the same margin m=0.579 and the same choice, so the decision cell cannot tell them apart. Theorem 2's 0% violation rate is derived and refutable but unmeasured and off the decision. No ε for A5, no currency constant, and no prediction on any swap whose sign is undecided."
```
