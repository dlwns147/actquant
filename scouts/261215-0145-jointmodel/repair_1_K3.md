## K3

- **title:** Does 16-bit (fp16) stochastic-rounding state protection beat the best static and fp32-head plan under the same cap?
- **original field decision:** Under a per-sequence cap on a W4 hybrid, should the recurrent state keep a few heads in fp32 and compress the rest (S20/S30, the best measured state plans), or keep more heads in 16 bits with unbiased rounding?
- **rival that makes it consequential:** The strongest static recipe at each cap, which already beat PK. At 96 MB that is K3-fp32 (+18.3 over PK, E-0121 p1). At 128/160 MB it is S20/S30. K3×S20 is also eligible.
- **root_question:** At caps of 128 and 160 MB, does any 16-bit state-protection recipe (fp16 with stochastic rounding or with round-to-nearest) beat the best eligible existing recipe by at least 3 accuracy points on long-output MATH? Which rounding mode ships, and is any fp32 head still needed?
- **contribution:** If a 16-bit recipe passes, hybrid serving under a cap can protect recurrent heads at half the bytes. The state term of the joint model then needs the rounding mode as a variable. If none passes, the 16-bit options leave the 4B menu, and the published fix (Lost in Rounding on 9B; Nemotron 3 Super's fp16 cache with SR) stays a stand-alone result with no use under a joint cap. Both outcomes change what allocators price. Nearest prior: an operational fp16 SR cache (Nemotron 3 Super) and the 9B result. Neither prices it under a KV+state cap.
- **source_type:** bridge (our observation × a paper's account)
- **source:**
  - **E-0118 p3:** ALL16 is a fp16 state (HISTORY: "all-fp16 heads + PW queue, 26.79 MB") and scores −5.8/−5.6 vs S20 at 128/160 MB. The deficit was measured at fp16 with round-to-nearest (RN), so the challenger format is fp16, not bf16.
  - **arXiv:2611.12127:** bf16 SR fixes the 9B. Without it there is no mechanism.
  - **arXiv:2604.12374 Nemotron 3 Super:** plain fp16 RN cache gives up to 37% more verbosity. SR fixes it (Philox). This shows the RN bias also exists at fp16. Without it, nothing suggests the bias reaches fp16.
  - **E-0118 p2/p5, E-0121 p1:** the incumbents. Dropping them leaves no eligible comparator.
  - **E-0125:** a path change moves accuracy, so every arm is re-run on one path.
  - **arXiv:2610.15139 + 2611.38968 §7.3:** SR is applied only to 16-bit heads, never to the 4-bit heads.
- **first_pass:** Stage-2 gap 1, with the pre-gate attack (S30 control) and both gate rejections folded in. The challenger is now a set of independent candidates with their own pass rule.
- **thesis:** D1 / D-105. At 16 bits, is the state-cost term bias-dominated or resolution-dominated, and does the answer change the cap menu?
- **hypothesis:**
  - **Mechanism (stays the same, but now has its own prediction).**
    - RN drops sub-half-ulp updates on slow heads, leaving a mean error that accumulates as μ/(1−ā). Unbiased noise accumulates only as σ/√(1−ā²).
    - SR sets μ = 0.
    - fp16 has a 10-bit mantissa, about 8× finer than bf16. So the RN bias at fp16 should be smaller than at bf16, but nonzero on heads with ā near 1 (Nemotron 3 Super).
  - **Prediction 1:** ALL16-SR beats ALL16-RN. The gap is smaller than the bf16 gap on the 9B (+14.8 pt), and it is concentrated in slow heads.
  - **Prediction 2:** the SR16 plan beats the best eligible recipe by ≥ 3 at the cap where 16-bit protection frees the most bytes from the budget the incumbent spends on fp32 heads.
  - **Menu element.** SR16 becomes a menu element of the E-0128 joint DP (menu: fp32 / fp16-SR / GGA+PW per head, μ = 0 for SR, per-step σ² at fp16 from the same short pass). The model then predicts a head split: slow μ-dominated heads go to fp16-SR, and the heads where the σ term dominates stay at 4 bits. The head split is a secondary read (below). The DP itself is a conditional step 2b, run only if K1's contest adopts a DP, so K3 does not depend on K1.
  - **Weaker alternative (not kept):** a post-hoc SR-only-on-slow-heads arm. It adds an intervention without a contest, so it is a diagnostic arm in slice 1 only.
- **rival:**
  - **Resolution account** (GGA/PACE/HybridQuant): SR-16 ≈ RN-16 ≤ incumbent, which is KILL.
  - **Breadth account:** more protected heads win regardless of rounding. Then RN16 passes by itself and ships.
  - **Static-cell account:** K3-fp32 or K3×S20 already beats every state plan at that cap.
  - **Counterexample test (attempted):**
    - *Case A.* SR16 +3.1 and RN16 +2.2 over the best incumbent, with pooled WIN firing. The old "RN within 1 point ships" rule would choose RN, which itself fails +3. Repair: candidates are judged independently, and RN is eligible only if RN itself passes. Here SR ships.
    - *Case B.* RN16 +5, SR16 +2. The old rule found neither WIN nor KILL. Repair: RN16 is its own candidate, passes, and ships.
    - *Case C.* SB30-SR passes while 3.2 MB stays fp32. That does not show fp32 is unnecessary. Repair: the "no fp32" claim needs ALL16-SR/RN, which are arms, and they must pass by themselves.
    - *Case D.* A 16-bit plan beats S20/S30 but loses to K3-fp32 at 96–128 MB. K3-fp32 and K3×S20 are now in the incumbent set, so WIN cannot fire.
    - *Case E.* Pooled +3.0 comes from 128 MB (+5) and 160 MB (+1). Per-cap shipping at 160 MB needs the point ≥ +1.0, so that case ships at 128 MB only and the interval at 160 MB is reported as inconclusive.
- **estimand:** For each candidate k, the paired accuracy difference (candidate k − the best eligible incumbent at that cap), pooled over 128 and 160 MB, per cap reported.
- **poc:**
  - **Step 0 (CPU, before any GPU):**
    - Compute the head plans and the byte ledger with the PW queue for SB20/SB30 under fp16-SR and fp16-RN and for ALL16.
    - Confirm the fp16 vs bf16 format of ALL16 from the stored E-0118 p3 config (the HISTORY line says fp16). If it was bf16, the challenger format switches to bf16 and nothing else changes.
    - One-item check that the hash SR draws a fresh seed every decode step and that the stored values match.
  - **Slice 1 (screen):**
    - 120 E-0118 dev items × 3 seeds, caps 128 and 160, all on E125_FQ.
    - Arms: S20, S30, SB20-SR, SB20-RN, SB30-SR, SB30-RN, K3-fp32, K3×S20, ALL16-SR, ALL16-RN, plus the diagnostic SR-on-slow-half arm.
    - This fixes the per-cap best incumbent and screens candidates.
    - A candidate whose slice-1 estimate is < −2 at both caps is dropped.
  - **Decisive slice:**
    - 550 fresh MATH-train items × 3 seeds (1,650 rows per cap).
    - Arms per cap: best incumbent plus up to two surviving candidates.
    - Scorer finalize87, cap 16,384, cap-hit and loop counts reported.
  - **Step 2b (only if K1's DP is adopted):** the joint DP with the fp16-SR menu against the same incumbents.
- **win_kill:**
  - **Pass rule, per candidate, independently:**
    - pooled (candidate − best incumbent) ≥ +3.0;
    - paired 95% lower bound > 0;
    - each cap's point estimate ≥ +1.0.
  - **What ships:**
    - If SR and RN both pass: SR ships if SR − RN ≥ 1.0 pooled. Otherwise RN ships, as it needs no SR kernel.
    - If only one passes: that one ships. This includes RN alone, the case the previous rule missed.
    - If a cap's estimate is < +1.0, that cap keeps its incumbent.
    - A claim that fp32 is unnecessary is made only if ALL16-SR or ALL16-RN passes by itself. Passing mixed plans (3.2 MB fp32) say only that 16-bit protection helps.
  - **KILL:** the simultaneous 95% upper bounds of all candidates are below +3.0. All tested 16-bit state options are retired from the 4B menu at these two caps and these two budgets. The incumbents keep shipping.
  - **Inconclusive:** an interval crossing +3 for the leading candidate. It is reported as unresolved, the incumbent ships, and nothing is retired.
  - **Basis for 3.0:** half the ALL16 − S20 gap, and above the between-incumbent gaps per cap (S20 vs S30: 0.5 and 2.3).
- **secondary:**
  - SR − RN on ALL16 and on SB plans per cap. This is the bias read.
  - Per-head accumulated mean error vs std against ā_h under RN and SR, using the same head placement.
  - Late-position logits, loop share, and cap hits.
  - The slow-half-only SR arm.
  - The predicted DP head split.
  - A bf16 variant is noted but not run.
  - If SR does not reduce the mean error, or RN gives the same gain, the bias explanation is not adopted.
- **arithmetic:**
  - **Slice 1:** 22 arm-caps at about 0.6–1.0 GPU-h each (E-0118 p5 rate on the fast path), so 13–22 GPU-h.
  - **Decisive slice:** 2 caps × 3 arms × about 4.6 GPU-h = about 27.6 GPU-h.
  - **Total:** about 41–50 GPU-h, below the 64 GPU-h cap.
  - **Precision:** paired SE about 2.2 at 360 rows (E-0118) and about 1.0 per cap at 1,650 rows. Pooled over two caps the SE is about 0.7 and the 95% half-width about 1.4, assuming the seed and cap covariance is not worse than independence. That is a projection. The first decisive cap reports the measured covariance, and the study stops there if the half-width exceeds 2.0.
  - **Borrowed:** +14.8 pt (Lost in Rounding, 9B bf16, no KV quantization). It is not assumed to transfer.

```repair
repair:
- {id: "K3", answers: ["S30 missing at 160 MB -> slice 1 runs S20 and S30 at both caps on one path; the per-cap best incumbent comes from that run", "strawman rival: RN within 1 point ships RN even if RN fails +3 -> SR16 and RN16 are independent candidates; RN ships only if RN itself passes", "RN +5 and SR +2 leaves neither WIN nor KILL -> RN16 passes alone and ships", "30 MB mixed plan keeps 3.2 MB fp32, so a win does not remove fp32 -> the 'no fp32' claim needs ALL16-SR / ALL16-RN to pass by themselves", "strong K3-fp32 and the best static joint allocation excluded -> both are in the incumbent set at each cap", "GPU cost for three recipes and covariance missing -> 41-50 GPU-h with 22 arm-caps; covariance measured on the first decisive cap, with a stop rule at half-width 2.0", "bias is read as one score -> separate diagnostic: SR vs RN mean error per head against decay, and the slow-half-only arm", "ALL16 is fp16, not bf16 (Claude gate) -> challenger is fp16-SR, checked in Step 0 from the stored p3 config; Nemotron 3 Super shows the RN bias exists at fp16", "SR16 is only a choice among existing configurations; mechanism read from one total score -> SR16 is a menu element of the DP with mu = 0 and a predicted head split (slow mu-dominated heads to fp16-SR), run as step 2b if K1's DP is adopted, and the split is a secondary read"], changed: "test: independent candidate pass rule, per-cap best incumbent set including K3-fp32 and K3xS20, ALL16 arms for the no-fp32 claim, fp16 format check, fp16-SR menu element with a predicted head split, and a covariance stop rule; mechanism unchanged", dropped: ""}
```

```searches
searches:
- {query: "fp16 SSM state stochastic rounding Nemotron 3 Super mamba cache verbosity fp16 vs bf16 recurrent state rounding", where: "web (arXiv/NVIDIA docs)", hits: ["arXiv:2604.12374 Nemotron 3 Super", "arXiv:2606.15007 Nemotron 3 Ultra", "arXiv:2610.13778 ReplaySSM: Cache SSM Inputs, Not State"], open: "operational fp16 SR cache; no pricing of 16-bit SR protection against fp32 heads under a joint KV+state cap, no 4B W4 reasoning result"}
refs:
- {id: "arXiv:2604.12374", title: "Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", url: "https://arxiv.org/pdf/2604.12374", checked: "2026-12-15"}
papers:
- {id: "arXiv:2604.12374", title: "Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", date: "2026-04", result: "SSM cache default fp32; plain fp16 cast raises verbosity up to 40% with W8A8 and up to 37% with BF16 weights; fp16 with stochastic rounding (Philox<5>) fixes it and avoids block scales", assumption: "RTNE bias accumulates coherently over time; SR turns it into zero-mean noise", endpoint: "verbosity and accuracy of an early Nemotron 3 Super checkpoint", open: "early-checkpoint numbers; no joint KV+state cap, no sub-16-bit protection plan", contradicts: ""}
```

Sources:
- [Nemotron 3 Super](https://arxiv.org/pdf/2604.12374)
- [Nemotron 3 Ultra](https://arxiv.org/pdf/2606.15007)
- [ReplaySSM](https://arxiv.org/pdf/2610.13778)
- [Lost in Rounding](https://arxiv.org/pdf/2611.12127)
