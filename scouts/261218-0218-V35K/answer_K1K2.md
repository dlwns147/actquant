## K1
- **title:** Does pricing state error through the KV codec's group metadata (step and offset) change the equal-byte state plan at K3, compared with the same DP using Eq. 8?
- **root_question:** On Qwen3.5-4B with W4, K3 g128 KV and a 7 MB state budget, does adding a group-metadata term to the state cost (how a state error moves a KIVI group's min/max, and with them its step and offset) produce a state plan that beats the same DP with the Eq. 8 cost, and GGA+PW, in accuracy at equal measured state bytes?
- **contribution:** If it wins, state allocators for hybrids must be priced at the KV codec's metadata structure, and the D1 joint split inherits that price. If it loses, the Eq. 8 / straight-through price is certified at the K3 operating point, and code-flip and metadata modelling is retired for min-max g128 KV. Both outcomes close the "large per-event, small plan effect" observation.
- **source_type:** bridge (our observation × a paper's account)
- **source:**
  - Observations line 2. E-0145 p1: a tiny state injection gives a response about 100x the Eq. 8 price, heavy-tailed and only with K3 on. E-0144: about 3–4% of widths move. E-0128 p73: early-layer costs shrink with K3 on. Removing it removes the question.
  - Frontier state row 1, GGA+PW Eq. 8. It defines the incumbent cost and one comparator arm; removing it removes the contest.
  - The project's own gradient (Eq. 8) head DP, which CHARTER §1.1 records as beating chunked-JSD costs at equal bytes. It is the matched-ablation incumbent; removing it reopens the attack's omitted-arm objection.
  - Literature map line 273 and arXiv:2612.12939 (state costs are priced with no KV-noise operating point). These carry only the novelty claim.
  - arXiv:2404.16898 (gradients through min/max vs scale/offset parameterisations). It supplies the derivative form of the metadata path; removing it changes only how that term is implemented.
- **first_pass:** Stage-1 entry 1, then stage-2 gap 1. The pre-gate attack showed an offset path, and an omitted Eq. 8 DP arm on the same menu, codec and bytes. The repair generalises the term from step only to step plus offset. It replaces the layer-matched arm with the matched-ablation Eq. 8 DP, and moves every path attribution into `secondary`.
- **thesis:** Serves G-80/G-81, the STATE model first (deliverable: math). It gives the conditions under which a low-bit KV codec changes the state allocation order.
- **hypothesis:**
  - **Proposition.** Take a K3 g128 group with min m, max M, step Δ = (M−m)/7 and live codes, and assume the input density is locally uniform within a cell.
    - (i) An interior shift that moves neither extreme adds exactly δ² in expectation to the squared decoded error against the unquantized reference. Flips redraw rounding noise; they do not add error.
    - (ii) A shift that moves the offset m with Δ fixed also redraws noise. Its first-order cross term with the existing error has mean zero.
    - (iii) A shift that moves Δ changes every entry's expected error by N·Δ·dΔ/6. That term is first order and has a definite sign.
  - **Method.** The metadata-aware cost is C(u,b) = a_u·4^-b + m_u·2^-b. Here a_u is the Eq. 8 coefficient. m_u is the expected first-order change in decoded-K error from u's output moving group extremes (step and offset paths both kept), propagated with the same adjoint and estimated on 32×2,048 calibration tokens. The DP, menu, pivots, PW and bytes are unchanged.
  - **Predictions.** Only heads with m_u/a_u ≥ 2^-b at their Eq. 8 width move. Against A0, the response with the step frozen at baseline loses the |δ| excess; the response with only the offset frozen keeps it.
- **rival:**
  - **The project's Eq. 8 head DP** on A's exact menu, codec and bytes (arm B, the strongest eligible matched recipe). It predicts the metadata term adds only zero-mean noise, so A ≤ B.
  - **GGA+PW** (arm C, published).
  - **Divergence-screen alternative.** A cheaper recipe could win by keeping replay-divergent heads off 2 bits (E-0142: L22 h16 reaches 3,824x the fp32 norm). Every arm therefore gets the same divergence screen, so this cannot separate them.
  - **Outcome under the rivals that WIN excludes.** A beats C by 4 points but ties B: WIN requires A > B as well.
- **estimand:** paired accuracy difference A − max(B, C) at equal measured state bytes (±1%), with K3 g128 KV.
- **poc:**
  - **Step 0.** Read the E-0145 p1 scorer to see whether the response was measured against A0 or against the K3 unperturbed run. If against A0 with frozen metadata, (i) is contradicted on these units: record that, and the method stands on m_u alone.
  - **Step 1** (about 1 GPU-h). 8 heads in 4 layers, including L1 h25 and L12 h6. Injection sweep from 1e-4 to 1e-1. Five KV arms: live; step frozen with offset live; offset frozen with step live; both frozen; K3 off. Response measured against A0 over 32 windows, logging both metadata fields and the in-cell position histogram. If neither metadata path shows a |δ| excess, KILL with no generation.
  - **Step 2** (CPU plus about 0.5 GPU-h). Compute m_u for all 768 heads and re-solve the DP. If fewer than 10% of widths differ from B, KILL.
  - **Step 3.** 600 MATH-train items with A0 output length ≥ 4K, × 3 seeds, cap 16,384, vLLM fake quant at codec values, finalize87 scorer. Arms A, B and C. Paired SE about 1.2 points per contrast (borrowed from E-0111).
- **win_kill:**
  - **WIN:** A − B ≥ +3 points and A − C ≥ +3 points, each with 95% CI lower bound > 0. The metadata-aware cost then ships as the D1 state price.
  - **Tie:** A − B within ±3 with CI inside ±3. The Eq. 8 DP (B) ships if B ≥ C; GGA+PW ships if C > B by ≥ 3 with CI > 0. Metadata modelling is retired for min-max g128 K3.
  - **KILL:** the Step 1 or Step 2 gate fails, or the A − B upper bound < +3. Same retirement as a tie.
  - **Inconclusive:** an interval that crosses +3. No change; park.
  - **Margin:** 3 points, about 2.5 SE at 1,800 pairs.
- **secondary:**
  - Step 1 factorial: share of the |δ| excess carried by the step path vs the offset path.
  - Whether m_u concentrates on K channels whose extremes are set by spikes (arXiv:2608.12149).
  - A's layer byte totals compared with B's (layer-budget reading).
  - Whether the proposition accounts for E-0128 p73 (it predicts a shrink only under non-uniform in-cell density).
- **arithmetic:**
  - Steps 1–2: about 1.5 GPU-h.
  - Step 3: about 18M tokens per arm. At an assumed 1,100 tok/s per GPU (E-0118 p2, a different runner, unverified for fake quant), that is about 4.5 GPU-h per arm, about 14 GPU-h for 3 arms.
  - Total about 16 GPU-h, under the 64 GPU-h cap. SE about 1.2 points per contrast (E-0111 interval, different arms).

## K2
- **title:** Coupling-free first-order (TV) state objective vs the squared Eq. 8 objective, against a zero-byte debiased codec
- **root_question:** For sampled long reasoning on the fixed-W4 hybrid, should a state allocator minimise each unit's per-step total variation to the reference next-token distribution (first order in error) instead of squared Eq. 8 distortion? The test is whether the TV plan beats both the Eq. 8 plan and a zero-byte bias-removing codec at equal state bytes.
- **contribution:** If it wins, cache allocators for long generation change their objective functional, not only their weights; this affects GGA, PACE, STEPQuant, LoReS and DAMP alike. If it loses to the Eq. 8 plan, the squared objective is confirmed at 3–8 bits. If it loses to the debiased codec, the deficit is bias, and the remedy is codec rounding, not allocation.
- **source_type:** bridge (our observation × a paper's account)
- **source:**
  - Frontier state rows 1–5 (squared objectives everywhere). This is the incumbent; removing it removes the contest.
  - Observations line 33. E-0096 p4: +0.018 nats per token teacher-forced becomes −19 points, all through caps. This motivates a non-squared functional; removing it removes the motivation, not the test.
  - arXiv:2611.12127 and arXiv:2609.39185 (rounding bias, and dither as a zero-byte fix), plus observations line 93 (E-0063: Weyl-8 dither close to error feedback; mixed 6/7-bit Weyl loops). These define comparator arm C and its known failure. Removing them reopens the bias objection.
  - arXiv:2606.00206 (quantization damage concentrates at high-entropy positions, where small logit changes give large TV). It supports the locus prediction only; removing it changes `secondary`.
  - EAR (arXiv:2605.02404) is dropped as decoration: the bound below needs no empirical precedent.
- **first_pass:** Stage-1 entry 3, then stage-2 gap 2. The pre-gate attack raised three points. A coherent-bias rival fires WIN. Seeded rollouts are not maximal coupling. An L1 norm of loss-adjoint products is not a vocabulary TV. The repair redefines the hazard so it needs no coupling, measures TV directly, and adds a debiased-codec arm plus a conditional bias-aware DP arm.
- **thesis:** New: which divergence functional a long-generation cache allocator should minimise.
- **hypothesis:**
  - **Mechanism.** Accuracy is a property of each policy's own output distribution. For any sampler implementation, |Acc(P) − Acc(A0)| ≤ TV(sequence) ≤ Σ_t E_P[TV(p_t, p̂_t)], because a maximal step-wise coupling exists even if the runtime does not use it. Seeds serve only to reduce paired variance. TV_t is first order in the logit error, while Eq. 8 is second order. So at equal bytes, the allocation that minimises the TV bound spreads error differently: it puts more bits where small errors meet high-entropy steps.
  - **Method.** ĥ_u(b) = E_t TV(p_t, p_t^{u,b}), measured by exact single-unit codec injection (real codec, PW, K3) on 32 calibration windows of 512 tokens. Fallback, if the table costs more than 16 GPU-h: a sign-adjoint linearisation s_tᵀ(diag p − ppᵀ)·∂z/∂S_u·ε_u, with s_t the sign of the measured all-unit Δp_t, which needs one backward pass per window. The fallback is accepted only if its Spearman correlation with the exact table is ≥ 0.8 on 16 units.
  - **Rejected alternative.** A square-root-JSD (Pinsker) objective computed from existing chunked costs. It is weaker because the charter excludes JSD-form metrics, and it bounds TV only loosely.
  - **Prediction.** The TV plan lowers teacher-forced Σ TV and the cap rate. It reaches at least +3 points accuracy over B, and over C if bias is not the driver.
- **rival:**
  - **B, squared Eq. 8.** The project's head DP on the same menu, bytes and divergence screen.
  - **C, B plus a zero-byte Weyl dither.** Removes coherent rounding bias at no byte cost.
  - **D, bias-aware DP** (conditional; the attacker's recipe). Prices the signed mean writeback residual projected on the stop-vs-continue logit margin, on calibration continuations with deployed PW. It runs only if C loops in a 32-item smoke test, as in E-0063.
  - **E, finite-squared arm** (conditional). The same injection table with the squared ℓ2 of Δp, which isolates the functional from finite measurement. It runs only if its plan differs from A in ≥ 10% of widths. The available result (CHARTER: chunked-JSD costs lost to Eq. 8 at equal bytes, p27/p29; a borrowed result whose codec match is unverified) predicts E ≤ B.
  - **Logit penalty on thinking markers** (arXiv:2606.00206). Ineligible, because Suite v1 fixes the recommended sampler.
- **estimand:** paired accuracy difference A − max(B, C [, D, E]) at equal measured state bytes (±1%).
- **poc:**
  - **Feasibility.** Time the exact TV table on 16 units. Choose the exact table or the sign-adjoint fallback by the 16 GPU-h rule. KILL as infeasible if neither qualifies.
  - **Gate** (about 2 GPU-h). Solve the plans. If A differs from B in fewer than 10% of widths, KILL. Teacher-force 120 A0 MATH-train traces through A, B and C. If A does not lower Σ_t TV relative to both B and C, KILL.
  - **Contest.** 600 MATH-train items with A0 output length ≥ 4K, × 3 seeds, cap 16,384, K3 g128, vLLM fake quant at codec values, finalize87 scorer. Arms A, B, C, plus D and E when their conditions hold.
- **win_kill:**
  - **WIN:** A beats every run arm by ≥ +3 points, each with 95% CI lower bound > 0. The TV objective then ships as the state allocator.
  - **C or D best:** C (or D) ≥ A, with the A − C upper bound < +3. The debiased codec (or the bias-aware DP) ships, and objective changes are retired.
  - **B best:** B ≥ A with upper bound < +3, and C not better. The Eq. 8 DP ships, and TV is retired as an allocation objective at 3–8 bits on this hybrid.
  - **E ≈ A:** finite measurement, not the functional, is what helps. E ships if it is cheaper; otherwise A ships, with the cause recorded.
  - **Inconclusive:** any interval crossing +3. No change; park.
- **secondary:**
  - Whether teacher-forced Σ TV predicts per-item cap differences better than Σ JSD.
  - Whether A's extra bits sit at high-entropy and connective positions (arXiv:2606.00206, 2604.20564).
  - Per-plan signed stop-margin drift, to read the bias account.
- **arithmetic:**
  - TV table ≤ 16 GPU-h. Gate about 2 GPU-h.
  - Contest about 4.5 GPU-h per arm, using the same unverified throughput as K1: 13.5 GPU-h for 3 arms, up to 22.5 GPU-h with D and E.
  - Total ≤ about 40 GPU-h, under the 64 GPU-h cap. Paired SE about 1.2 points (E-0111, borrowed).

**Counterexample check:**
- **K1, rival true** (A 50, B 51, C 48). A − B < 3, so WIN fails and B ships.
- **K1, A favours early layers** (A 54, B 50). This is a valid method win: A ships, and the layer-budget reading goes to `secondary`.
- **K1, divergence-screen confound.** Excluded, because every arm uses the same screen.
- **K2, bias rival** (A 51, B 47, C 52). A − C < 3, so WIN fails and C ships.
- **K2, dither loops** (C 40, D 52, A 51). A − D < 3, so WIN fails and D ships.
- **K2, finite measurement as cause** (E 51, A 51). WIN fails and E or A ships by cost.
- **No surviving case** in which WIN fires while a cheaper or eligible recipe should be selected.

```repair
repair:
- {id: "K1", answers: ["offset path can mimic the live-vs-frozen result -> 5-arm metadata factorial (step and offset frozen separately, both logged) in Step 1; the cost m_u keeps both paths, so the contest does not depend on which one acts", "omitted Eq. 8 gradient DP on A's menu, codec and bytes -> it is now arm B, and WIN requires A − B ≥ 3 with CI > 0; layer-matched arm moved to secondary", "cause in WIN -> win_kill is a pure contest; path shares in secondary", "divergence-screen cheaper recipe (other attack) -> the same screen in every arm"], changed: "mechanism generalised from step-only to group-metadata (step + offset) with a proposition separating them; matched-ablation comparator; factorial gate", dropped: ""}
- {id: "K2", answers: ["coherent bias rival fires WIN -> arm C (Eq. 8 plan + zero-byte Weyl dither) and conditional arm D (bias-aware stop-margin DP); WIN must beat both", "seeded rollout is not maximal coupling -> hazard redefined as the coupling-free bound Σ_t E[TV(p_t, p̂_t)] on marginals; seeds only reduce variance", "L1 of loss-adjoint is not vocabulary TV -> TV measured by exact single-unit codec injection, with a validated sign-adjoint fallback", "finite measurement rather than functional (own check) -> conditional arm E, finite squared cost from the same table"], changed: "cost definition, comparator set (debiased codec, bias-aware DP, finite squared), feasibility check on the TV table", dropped: ""}
```

```searches
searches:
- {query: "gradient through min-max quantization range scale zero-point observer derivative asymmetric", where: "web", hits: ["arXiv:2404.16898 How to Parameterize Asymmetric Quantization Ranges for Quantization-Aware Training", "arXiv:1903.08066 Trained Quantization Thresholds"], open: "derivatives through min/max used for QAT only; no analysis of upstream (recurrent-state) perturbations moving KV group metadata"}
- {query: "quantization bias end-of-thinking stop token suppression non-termination reasoning", where: "web", hits: ["arXiv:2606.00206 Quantized Reasoning Models Think They Need to Think Longer, but They Do Not", "arXiv:2606.02011", "arXiv:2504.04823 Quantization Hurts Reasoning?"], open: "overthinking concentrates at high-entropy / high-KL positions and a logit penalty helps, but no allocation objective, no recurrent state, and the penalty changes the sampler"}
refs:
- {id: "arXiv:2404.16898", title: "How to Parameterize Asymmetric Quantization Ranges for Quantization-Aware Training", url: "https://arxiv.org/html/2404.16898v1", checked: "2026-12-18"}
- {id: "arXiv:2606.00206", title: "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not", url: "https://arxiv.org/abs/2606.00206", checked: "2026-12-18"}
papers:
- {id: "arXiv:2606.00206", title: "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not", date: "2026-06", result: "overthinking is 52% of errors under AWQ 3-bit; token KL correlates with full-precision next-token entropy; a training-free logit penalty on thinking markers cuts overthinking errors by up to 58%", assumption: "weight quantization; marker vocabulary defines overthinking", endpoint: "reasoning accuracy and error taxonomy", open: "no KV or recurrent-state quantization; the fix changes the sampler; no allocation objective", contradicts: ""}
```

**What I could not verify:**
- The E-0145 scorer's reference (Step 0 of K1).
- Throughput under fake quant.
- Whether p27/p29's codec and menu match K2's arms.
- How well the sign-adjoint fallback tracks exact TV (the 16-unit check measures this).

Sources:
- [arXiv:2404.16898](https://arxiv.org/html/2404.16898v1)
- [arXiv:1903.08066](https://arxiv.org/pdf/1903.08066v2.pdf)
- [PyTorch observer source](https://pytorch.org/docs/stable/_modules/torch/ao/quantization/observer)
- [arXiv:2606.00206](https://arxiv.org/abs/2606.00206)
- [arXiv:2606.02011](https://arxiv.org/pdf/2606.02011v1)
- [arXiv:2504.04823](https://arxiv.org/html/2504.04823v2)
