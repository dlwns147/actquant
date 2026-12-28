I read the prompt and facts and searched for the nearest papers; here is my blind proposal.

## 1. ROOT CAUSE

X minimises squared damage, but a text is lost only when its own end time T falls past the wall, and the state's error moves T with a sign that a squared price cannot see.

- **Wall:** L* = (B − s_min − window) / ρ₂, with ρ₂ the 2-bit KV bytes per token. It does not depend on the plan, so right ⇔ T(π) ≤ L*, since ended texts are 95–100 % right in every arm.
- **State:** M̂ₜ₊₁ = Q_w(M̂ₜ + D(M̂ₜ) + Eₜ). The write loss has a mean, E[Q_w(S) − S] = −μ_{u,w} ≠ 0, and it is fed back through D(M̂). The error is therefore a drift that grows with time held, not zero-mean noise.
- **End hazard:** with hₜ = p(end token | state, KV), T is the first passage and Δlog hₜ ≈ Σ_u ⟨∂log hₜ/∂M_u, μ_{u,w}·a(age)⟩ + O(σ²). This is first order and signed.
- **What X drops:** X prices ½(g·e)², which is even in e, so it discards exactly this term. KV error is written once, has no feedback and stays flat, so its signed term is about 0.

Supporting facts:
- Tasks go opposite ways: maths −6.9 and puzzles +3.4 when cuts come later.
- V was forecast to gain but made puzzles 1,300 tokens longer.
- The price over-forecast V, T and the write correction.
- State damage is 1.45× at 10,200 tokens held; KV is flat.
- Equal-byte plans differ by 1,393 tokens in length.

Against:
- "Lowering the state's bits itself lengthened nothing measurable."
- Within-wall choice was estimated at 0–2 points, though that estimate used the squared price.

## 2. SOLUTION: reach pricing

- **Calibration:** use the backward pass X already runs, with loss log hₜ (end-of-reasoning token) instead of next-token log-prob. Store one signed loading per head and width: a_{u,w} = E⟨∂log h/∂M_u, μ_{u,w}⟩. That is 768 × 5 floats, about 15 KB.
- **Online, per text:** the sign depends on the text, so estimate one scalar z by recursive least squares (a one-state Kalman filter). Regress the observed shift in running log hₜ, which is already in the logits, on the summed loadings of the cuts made so far. This costs 2 floats and O(1) per token.
- **Rule when memory is full:** lower the unit that maximises the forecast Δlog P(T ≤ L*) per freed byte, i.e. ẑ·a_{u,w} + (Δbytes/ρ₂)·ĥ. X's squared price is kept only as a constraint.
- **Difference from X:** the same cuts at the same times, but the state-versus-KV order becomes text-dependent. Hazard-raising heads go first where forgetting shortens the text (maths); the state is held and KV goes first where it lengthens (puzzles). No cut is made before memory is full, so no forgetting is added.

Side observation: about a third of the 4K floor is not codes. The exact window is 4.2 MB, queue, scales and other non-code bytes are about 2.6 MB (7,488 − 4,096 B a head), and KV overhead is about .07 MB per 128 tokens (my inference from the three byte figures). That is roughly 1,400 tokens of reach.

## 3. WHY OURS

- [Lotfi et al. 2606.00206](https://arxiv.org/abs/2606.00206) and [2606.25519](https://arxiv.org/pdf/2606.25519): weight quantization lengthens reasoning, fixed by a logit penalty. They use static weights, edit the output distribution, and have no memory wall or choice of what to lower.
- [PM-KVQ 2505.18610](https://arxiv.org/abs/2505.18610): progressive KV by distortion, with no signed term.
- [Predictive Scheduling 2602.01237](https://arxiv.org/html/2602.01237): predicts length before generation and does not act on precision.

It cannot arise with KV alone, because there is no feedback, so μ-drift and the hazard effect are about 0. It cannot arise with fixed widths, because T(π) is then a constant with nothing to order. It needs two stores with different signed effects on T under one byte budget.

## 4. SIZE at .50

About +3 at 4K, +3 at 8K and +2 at 16K. This is roughly half of the measured per-task timing effects (maths 6.9, puzzles 3.4, each task half the items), capped by the 32–40 % of texts at the wall. I did not see these effects reproduced under controlled order, so treat the numbers as rough.

## 5. KILL TEST (at most 3 GPU-h)

Run 100 items × 1 seed at 4K .50 with two fixed orders: state-to-floor-first and KV-first. Take the per-item best of the two (oracle) against X.

- Kill if oracle − X < 3 points, or if the per-task preference is not opposite.
- I predict oracle +5, with maths preferring state-first and puzzles KV-first.
- The running FORK gives the same sign check for free: state-alone must change remaining length with opposite task signs, and KV-alone by less than a third as much.

## 6. Confidence: 25 %

Weakest point: the end-token hazard thousands of tokens before the end may be too small and noisy for a_{u,w} and ẑ to carry signal. Second: ordering the state first because it shortens maths may be read as the excluded "added forgetting" or as a score made from non-ending. The user should rule on that before any run.

Sources:
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (2606.00206)](https://arxiv.org/abs/2606.00206)
- [Quantization Inflates Reasoning (2606.25519)](https://arxiv.org/pdf/2606.25519)
- [PM-KVQ (2505.18610)](https://arxiv.org/abs/2505.18610)
- [Predictive Scheduling for Efficient Inference-Time Reasoning (2602.01237)](https://arxiv.org/html/2602.01237)
- [Quantization Hurts Reasoning? (2504.04823)](https://arxiv.org/html/2504.04823v2)
- [SpecExit (2509.24248)](https://arxiv.org/abs/2509.24248v2)
