## K3
- **title:** 16-bit stochastic-rounding protection vs the best fp32-head state plan at each cap, each at the incumbent's own byte budget
- **root_question:** On a W4 hybrid under a per-sequence memory cap, take the best fp32-head state plan at that cap (S20 or S30, chosen on the fast path) and re-spend its state bytes on 16-bit stochastic-rounding (SR) heads with the same knapsack. Does that beat the plan by at least 3 accuracy points on long-output reasoning, or is fp32 protection still required?
- **contribution:** If SR16 wins, allocators price protected recurrent heads at 16-bit SR. Under the same state budget they protect many more heads; at 30 MB, all 768 heads fit in bf16 (ALL16 is 26.79 MB). The claim that "the state is the costlier memory per MB" (E-0100) must then be re-measured with unbiased rounding. If SR16 loses to the per-cap best fp32-head plan, 16-bit state options leave the joint menu for 4B, and Lost in Rounding's fix stays a bf16-vs-fp32 result with no use under a joint cap.
- **source_type:** bridge (our observation × a paper's account)
- **source:**
  - **E-0118 p3:** ALL16 scores 5.8/5.6 below S20 at 128/160 MB. This is the measured deficit.
  - **arXiv:2611.12127:** same-width SR fixes bf16 state on Qwen3.5-9B. This supplies the mechanism and the candidate.
  - **E-0118 p2/p5:** per-cap incumbents. At 128 MB, S20 79.4 vs S30 78.9. At 160 MB, S30 83.1 vs S20 80.8.
  - **arXiv:2610.15139 + 2611.38968 §7.3:** SR helps at 16 bits but hurts at 4 bits, so SR is applied only to the 16-bit heads.
  - **E-0125:** a path change shifts accuracy (−1.9 ± 2.3), so every arm is re-run on the fast path.
- **first_pass:** Stage-2 gap 1, repaired for the pre-gate attack. The incumbent is now the best fp32-head plan per cap on the fast path. The challenger spends that incumbent's own budget. Head counts come from the knapsack, replacing the stage-2 figure of "38 heads", which ignored that upgrading a GGA+PW head to bf16 costs only the difference in bytes.
- **thesis:** D1 / D-105. Is the 16-bit state term bias-dominated (μ²/(1−ā)²) or resolution-dominated (σ²/(1−ā²))? It is read through the contest at each cap.
- **hypothesis:**
  - **Mechanism.** Round-to-nearest (RN) on slowly decaying heads drops small updates. That leaves a bias which accumulates as μ/(1−ā), while unbiased noise grows only as σ/√(1−ā²). SR removes the bias at zero bytes.
  - **Arm design.** At each cap, the E-0118 knapsack is offered bf16-SR instead of fp32 as the protection option, under the incumbent's exact state budget.
    - 20 MB → SB20-SR16: many more protected heads than 19.
    - 30 MB → SB30-SR16: about ALL16-SR plus about 3.2 MB of fp32 heads.
    - Exact counts are computed on CPU before slice 1.
  - **Prediction.** The SR16 arm beats the per-cap incumbent by at least 3 points. The same plan with RN (SBx-RN16) scores at or below the incumbent.
- **rival:**
  - **Resolution account** (GGA / PACE / HybridQuant): bf16's 7-bit mantissa loses resolution on slow heads, and rounding is irrelevant. Predicts SBx-SR16 ≈ SBx-RN16 ≤ incumbent, which is KILL.
  - **Breadth account:** more protected heads win whatever the rounding. Then RN16 ties SR16, and the selection clause ships RN16.
  - **Incumbent-choice account** (the attack): S30 already wins at 160 MB by spending more bytes on state. It is now the incumbent at 160 MB if the fast path confirms it, and the challenger there spends S30's budget.
- **estimand:** The paired accuracy difference between the SR16 version of the per-cap incumbent and the incumbent itself, pooled over 128 and 160 MB. Each cap is also reported separately.
- **poc:**
  - **Step 0 (CPU):** knapsack head plans for SB20-SR16 / SB30-SR16 and their RN16 twins. Byte ledger check against the cap.
  - **Slice 1:**
    - 120 E-0118 dev items × 3 seeds on the E125_FQ path, caps 128 and 160.
    - Arms: S20, S30, SB20-SR16, SB30-SR16.
    - Integer-hash SR in the in-place state write-back. One-item smoke and known-answer check first.
    - Lock the incumbent per cap as the better of S20 and S30 on this path. Lock the challenger as that incumbent's SR16 version.
    - Stop the study if challenger − incumbent < −2 at both caps.
  - **Decisive slice:**
    - 550 fresh MATH-train items × 3 seeds (1,650 rows per cap).
    - Per cap: incumbent, its SR16 version, its RN16 version.
    - Scorer finalize87, cap 16,384, cap-hit and loop counts reported.
- **win_kill:**
  - **WIN** (all three must hold):
    - pooled (SR16 version − per-cap incumbent) ≥ +3.0;
    - paired 95% lower bound > 0;
    - each cap's point estimate ≥ +1.0.
  - **Per-cap shipping:** SR16 ships at a cap only if WIN holds and that cap's point estimate is ≥ +1.0. Otherwise that cap keeps its incumbent (for example S30 at 160). If RN16 is within 1.0 of SR16 at a cap, RN16 ships there, since it needs no SR kernel.
  - **KILL:** the 95% upper bound of the pooled (best 16-bit version − incumbent) is below +3.0. fp32 protection stays, and 16-bit state options are dropped from the 4B menu.
  - **Inconclusive:** an interval that crosses +3, reported as such.
  - **Basis for 3.0:** about half the ALL16 − S20 gap, and larger than the S20 vs S30 gaps per cap (0.5 / 2.3), so a smaller gain does not change the per-cap ranking.
- **secondary:**
  - Per-head bias/std ratio of state error against ā_h, under RN vs SR.
  - SR16 − RN16 per cap as the bias read.
  - Split of the differences into cap hits vs loops.
  - Zero-byte dither (2609.39185) noted as a cheaper candidate, not tested.
- **arithmetic:**
  - **Bytes:** the state budget per arm equals the incumbent's (20 or 30 MB), and KV gets the rest of the cap in every arm. One fp32 head ≈ 65.5 KB, one bf16 head ≈ 32.8 KB, ALL16 = 26.79 MB for 768 heads with the pure-write (PW) queue.
  - **Precision:** paired SE is about 2.2 at 360 rows (E-0118) and about 1.0 per cap at 1,650 rows. Pooled SE ≈ 0.7, so the 95% half-width is about 1.4.
  - **GPU-h:**

    | Step | Arm-caps | GPU-h each | GPU-h |
    |---|---|---|---|
    | Slice 1 | 8 | ≈0.8 | ≈6.4 |
    | Decisive | 6 | ≈4.6 | ≈27.6 |
    | **Total** | | | **≈34 (< 64)** |

  - **Borrowed:** +14.8 pt from Lost in Rounding (9B, bf16 state alone, no KV quantization). It is not assumed to transfer in size.

```repair
repair:
- {id: "K3", answers: ["S30 at 160 MB missing as the strongest control -> slice 1 runs S20 and S30 at both caps on the fast path and locks the better one as the per-cap incumbent", "pooled WIN could fire while SR16 loses to S30 at 160 -> the challenger at each cap spends the incumbent's own state budget (SB30-SR16 at 160), and SR16 ships at a cap only if that cap's point estimate is >= +1.0; otherwise the incumbent (e.g. S30) ships there", "old S30 score not usable across paths (E-0125) -> every incumbent and challenger is re-run on E125_FQ"], changed: "test: incumbent chosen per cap (S20/S30) on the fast path; challenger = knapsack re-spend of that incumbent's state budget with a bf16-SR option (head counts computed, replacing the wrong '38 heads' figure); per-cap shipping clause; mechanism unchanged", dropped: ""}
```

```searches
searches: []
refs: []
papers: []
```
I ran no new searches: the added comparator (S30) and the knapsack re-spend are both in-house.
