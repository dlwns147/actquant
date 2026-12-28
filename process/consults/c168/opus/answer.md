# Round 7: entropy-curvature price (Claude Opus)

## 1. Root cause

Notation: slow head h, state S_t = S_{t−1}·α_t(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ. A b-bit write gives Ŝ_t = S_t + E_t, and the read is o_t = Ŝ_t q_t = S_t q_t + E_t q_t.

- **Which read fails.** A slow head holds many bindings on top of each other. A lookup returns v_i(k_iᵀq) + Σ_{j≠i} v_j(k_jᵀq) + E_t q. The margin against the other bindings is already thin. E_t lasts as long as the head's half-life, so it acts as a steady bias, not as fresh noise.
- **At which tokens.** The lookup only decides the next token where the model is choosing between candidate values: house and clue digits, and attribute values. That is where entropy rose (.209 → .254–.334; .370 → .432–.571).
  - In V, C and D at 2 bit these reads carry the bindings that the deduction uses, so solving falls.
  - W heads carry exact wording (key strings) and the "have I checked?" trace. Losing them breaks key spelling and stops re-checking, but they do not feed deduction.
- **Why one step shows nothing.** Per token, the effect is a slightly blurred choice: entropy +.001 to +.004 on the first ~95 tokens. But each blurred pick is written back into the state as a new, conflicting binding. That adds cross-talk, so the next lookup is worse. The loop runs through the model's own text, and the entropy rise compounds.
- **Why X misses it.** X = ½·E_t[δz_tᵀ F_t δz_t] on given text, where δz_t is the logit change at token t and F_t the Fisher matrix.
  - It is an average over all tokens, and decisive lookups are a small share of them.
  - It is open loop, so there is no write-back.
  - F has no sign. A change that moves mass between competing values (flattening) and one that shifts a confident logit cost the same. So V at 3 bit (.0146) and W at 2 bit (.012) look alike.

## 2. The score

Per head h and width b:

**S(h,b) = ½ · E_{x∼p₈}[ Σ_{t≤2048} tr(∇²_z H(p_t) · J_t Σ_{h,b} J_tᵀ) ] / 2048**

- **Texts:** free continuations by the 8-bit model of the 200 calibration prompts. Label-free, no grading, no benchmark items.
- **J_t:** the Jacobian of the logits with respect to head h's read.
- **Σ_{h,b}:** the codec error covariance of E_t q_t. Estimate it by drawing the b-bit codec error at each write (Hutchinson trace, 4 draws).
- This is the second-order *entropy* change of the model's own law, not the Fisher. It is signed: flattening counts positive, sharpening negative. It has no threshold, and it uses the same backward passes as X.
- **KV heads:** the same formula, with Σ taken from the 4-bit/2-bit KV codec error on that head's keys and values.
- **Queue:** X's trigger stays (memory full), and so does its greedy order by price per byte freed. S(h,b) replaces X. If the forecast holds, W lands at 2 bit from the start and V is held at 8 bit. That costs 1.79 MB, paid for by the 1.87 MB W frees.

Exact wording is a separate failure: it shows up as confident flips, and W even has −.003 entropy. S does not price it. A flip-count term would also charge W for stopping re-checks, so I leave it out rather than mix the two.

## 3. Decisive test (about 1.5 GPU-hours)

- Replay the 7 known cuts open loop on 100 calibration puzzle continuations of 2,048 tokens each, storing per-token logits. Measure the open-loop entropy change per arm.
- Also sum the per-head S over each arm's heads.
- **Must separate:** A, W at 2 bit and D at 3 bit below V at 3 bit, C at 2 and 3 bit, and D at 2 bit, on both the replay and ΣS.
- **Kill:** any overlap between the two groups in either measure, or Spearman ρ < 0.75 (6 of 7 pairs ordered) between ΣS and the closed-loop entropy rises already measured.
- **Forecast:** ~60 % that the open-loop replay separates them. Most of the risk is that the signal only appears after write-back. ~45 % that ΣS also passes, since adding heads up may break.

## 4. The maths side (re-checking that does not stop)

Nothing goes into the score. W's +52 on maths comes from the end of re-checking, not from more solving. Any score that calls this a gain would need labels, and the user rules that out. The method should only stop *pricing* it as harm, which S does at W −.003. That it pays off stays a verdict of the accuracy runs.

## 5. Nearest papers

- HAWQ-V2, Hessian-trace bit allocation: https://arxiv.org/abs/1911.03852 — Hessian of the *loss* on given data.
- Quamba, quantizing SSM state: https://arxiv.org/abs/2410.13229 — uniform state precision, no per-head price.
- Gated DeltaNet, the state equation used here: https://arxiv.org/abs/2412.06464

I know of no work that prices a recurrent-state codec per head by the entropy curvature of the model's own law on its own text. It looks like ours, but I have not checked further.
