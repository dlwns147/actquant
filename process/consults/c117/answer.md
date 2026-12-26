No. I’d set bits using **tail loss of answer-token probability under full-size codec perturbations**. Gradients are cheap and can rank small perturbations, but Step 121 shows why that ranking can fail at deployed widths. The 55 heads alone produce essentially zero slip at half size and 6.5 at full size. The effect comes from later writes and concentrates in 4 of 36 texts. I7’s lower KL and worse accuracy show that even measured divergence can reward the wrong plan when thinking tokens dominate the average. HX1017 makes single-head interventions worth testing, but its accuracy-guided layer selection prevents attributing its success to JSD alone.

**Score.** Use 128 calibration thinking traces from the target workload, with matched last-digit variants and fixed prefixes from the exact-state W4 model. Give each text equal weight. Let \(A_i\) be its exact-model answer positions where the top token \(y_{it}\) has probability at least 0.9. For each head \(h\) and width \(b\in\{2,3,4,6,8\}\), run the compensated codec at actual size on every write to that head, with all other heads exact. Measure

\[
d_{ihb}=\frac{100}{|A_i|}\sum_{t\in A_i}
  [p_0(y_{it})-p_{h,b}(y_{it})]_+,\qquad
S(b)=\operatorname{meanTop}_{10\%,\,i}\!\left(\sum_h d_{ihb_h}\right).
\]

Use texts with at least one eligible position. Sum within each text before taking the tail, so heads that hurt the same text count together. Minimize \(S\) with an integer program under the 7 MB cap, charging actual codec bytes. Later, add KV choices to the same sum and byte constraint using analogous full-size KV interventions on the same traces. This assumes additivity within a text. Step 121 supports that approximation for the 55-head block versus the rest, while leaving additivity *inside* the block open. Accuracy stays reserved for the final verdict.

At the stated rate, the exhaustive sweep costs about **1,536 GPU-h**. With 200 GPU-h, measure up to 500 head-width choices, retain the incumbent width elsewhere, and solve over measured choices. Use the gradients and the two existing plans to nominate measurements.

**Kill test.** On 36 fresh thinking traces with last-digit variants, measure the 55 implicated heads and 57 controls individually at 3 bits. Compare each group’s additive text scores against a joint intervention on that group, using the same replay protocol throughout. At linear scaling, 115 forwards including the exact baseline cost about **13 GPU-h** before overhead. If the joint 55-head replay again exceeds the control by at least **3 slip points**, reject the score if the predicted tail gap is under **1 point** or if fewer than **two of the four** worst joint-replay texts appear in its predicted worst four. This tests whether singleton measurements can see the failure before optimizing a plan.

**Published neighbors.** HAWQ-V2 uses Hessian sensitivity for mixed precision. GPTQ uses a local reconstruction objective with compensation. Rockafellar and Uryasev’s *Optimization of Conditional Value-at-Risk* gives the tail objective’s optimization form.