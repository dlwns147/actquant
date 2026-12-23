## A. Best causal account

**HX1017 combines useful forgetting with less destructive write error. These are distinct effects of the same compression decision.**

The 84 DB7-only heads remain plausible sources of damage through their *residual write error*. Protecting their old content tests only one component of that error.

The strongest rival is that the deterministic write law explains most of the deployed advantage, with useful forgetting concentrated in the 22 HX-only heads or small differences among shared heads. Indeed, `E-0192/score5.txt` gives the full deterministic laws 44.5 versus 35.0 closed, reproducing 9.5 of the deployed 13.5-point gap. The corrected DB7 residual result cannot automatically be transferred to deployed DB7.

Results 1–2 reject the predicted 5.8-point rescue from protecting the 84. They also contradict a monotonic total-forgetting explanation. They leave smaller harms, interactions and the identity of beneficial heads open.

## B. CPU check performed

I fitted the three-coefficient matrix-write law separately per head on 15 texts and measured squared residual on the omitted text, rotating through all 16 matched texts.

| Head group | DB7 residual / HX1017 residual | Corrected DB7 / corrected HX |
|---|---:|---:|
| DB7-only 84 | **5.77** | **3.11** |
| Shared 399 | 1.01 | 1.02 |
| HX-only 22 | 0.15 | 0.53 |
| All 768 | 1.10 | 1.02 |

The 84 show greater DB7 residual on **16/16 texts**, deployed and corrected. Their deployed excess squared error is 6,994 against a whole-model excess of 4,058, with offsets elsewhere.

Files under `/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/vsp_{DB7,HX1017}.jsonl.gain.npz` and `experiments/E-0191/calls/law_out/{DB7_u1,HX1017_u2}.jsonl.gain.npz`, field `gram`.

This identifies a concentrated physical difference. Its downstream importance remains unmeasured.

## C. Decisive fixed-width intervention

Run a 2×2 factorial on deployed DB7, retaining its widths, queue and encoding throughout. Use an exact shadow correction after each write.

- **D** — unchanged DB7.
- **R** — subtract only the 84 heads’ instantaneous matrix-error residual beyond their fitted \(a,b,c\).
- **F** — replace only the 22 HX-only heads’ \(a\) coefficients with HX values.
- **RF** — both.

Use paired prompts/seeds, closure primary, correctness secondary. Verify realized coefficients and residual removal on forced texts first.

Predeclare a meaningful rescue as ≥5 closure points with paired 95% CI above zero, negligible if upper bound <3. Estimate both factorial main effects and interaction.

Residual account predicts R rescues. Selective-forgetting rival predicts F rescues and R is negligible. Both rescuing supports two mechanisms. Neither implicates other heads or omitted error components.

## D. Accuracy-free property

Measure **signed downstream influence of write errors**. Propagate isolated old-content loss and residual separately through subsequent decay and key erasure, project onto actual future queries, then measure their effects on advancement versus reconsideration logits and ordinary next-token KL.

Decay alone predicts retention duration. It misses error magnitude, query alignment and whether retained information encourages progress. Freeze these measurements before predicting a genuinely unseen plan.

## E. Unsupported claims

The 84 must remember, the 22 cause the gain, residual means independent rounding noise, forced closure establishes better solving, and HG7 shares DB7’s mechanism are all unproven. W5S already has a distinct demonstrated weak-update mechanism. **The held-out prediction criterion remains unmet.**