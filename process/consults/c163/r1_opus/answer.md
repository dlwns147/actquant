**1. ROOT CAUSE**

Our price assumes that any error is harm. In fact a state cut matters to answers only through how long the text runs, it can push that length either way, and only the growing KV cache turns length into bytes.

Mechanism:
- **How a cut changes a head.** Head u's stored state is S = M + D(M̂) + E. The decay and erase D are recomputed from the stored M̂, so a lost erase is asked for again. The width's error therefore acts mostly as a change in the head's memory span, Δκ_{u,w}, not as zero-mean noise.
- **How that changes length.** The remaining length is L(κ), and the change from one cut is ΔL_u ≈ (∂L/∂κ_u)·Δκ_{u,w}. Its sign depends on the text: forgetting shortens maths and lengthens puzzles. It builds up for as long as the cut is held, because the shifted span acts at every later token.
- **What decides right answers.** Right ≈ .97·P(T_end ≤ T_wall), with T_wall = t + B_free/k(t), where k is the KV bytes added per token. So the value of cut u in tokens of reach is ΔR_u = ΔB_u/k − ΔL_u.
- **What X measures instead.** X's price ½(g·ε)² is even in ε, so it cannot see the sign of ΔL_u.

For it:
- Ended texts are 95–100 % right in every arm, so all loss is length.
- Tasks go opposite ways: .60 against .50 gives maths −6.9 and puzzles +3.4; an exact state costs maths −28.7 points.
- Equal-byte plans differ by 1,393 tokens in answer length.
- Damage grows for 10,000 tokens (×1.45); KV damage is flat.
- KL orders state plans against answers.
- The price over-forecast V, T and the write correction.

Against:
- Lowering the state's bits lengthened nothing measurable *on average*. My reply is that the per-text signs could cancel, but that is untested.
- "Within the wall a better choice of cuts wins 0–2 points." That estimate was made under the squared price.

**2. SOLUTION: a reach price (net tokens of reach)**

Stored:
- A linear probe ℓ(h) ≈ log remaining tokens, read from a mid-layer residual (TRAIL-style). It is trained on calibration generations made under X's plans. Size about 5 KB.
- A table of span shifts Δκ_{u,w}, one per head and width, fitted on calibration text the same way as b and c. Size about 15 KB.
- One horizon gain H, fitted by regressing measured ΔL on predicted ΔL across calibration forks.

At each memory-full event:
1. Run one backward pass from ℓ_t to all 768 state heads. This gives s_u = ⟨∇_{S_u} ℓ, ∂S_u/∂κ_u⟩, the derivative along "old content lost". It costs about 3 token-forwards per decision, under 1 % of compute.
2. Predict each cut's length effect for this text: ΔL_u = H·L̂·s_u·Δκ_{u,w}. KV units take ΔL ≈ 0, which the flat .011 supports.
3. Lower the unit with the largest ΔR_u = ΔB_u/k(t) − ΔL_u.

What changes from X: the queue, trigger, codec and widths stay the same; only the price changes.
- Cuts that shorten *this* text are taken before byte-cheaper ones.
- Cuts that lengthen it are deferred even when their squared damage is small.
- No forgetting is added. We only choose which of the codec's own, unavoidable span shifts to accept.

**3. WHY OURS**

- **Fuel Gauge ([2603.10335](https://arxiv.org/pdf/2603.10335))** predicts chain-of-thought length to size the KV cache and to steer length. It never asks how a compression decision changes the length.
- **TRAIL ([2410.01035](https://arxiv.org/pdf/2410.01035))** predicts remaining length to schedule requests. Its length is something it reads, never something it controls.
- **Gradient price + DP ([2610.39931](https://arxiv.org/abs/2610.39931)) and PM-KVQ ([2505.18610](https://arxiv.org/abs/2505.18610))** use fidelity prices, which are even in the error and so blind to its sign.

Why the problem cannot arise elsewhere:
- **Fixed widths:** there is no decision, and Δκ is constant.
- **KV alone:** there is no recurrence and no span, so the error does not change L persistently.
- **State alone:** its bytes do not grow, so length costs nothing.

Only when both are lowered together does a recurrent error's signed, growing effect on L get converted, at k bytes per token, into the memory wall.

**4. SIZE**

The room:
- Texts ending beyond the .50 wall account for 9.2 / 8.1 / 5.1 points of .60's gain at 4K / 8K / 16K.
- The task-opposite effect is about 10 points between maths and puzzles.
- Equal-byte plans are 1,393 tokens apart.

If a signed, per-text choice recovers about a third of the length lost to wrongly signed cuts, I expect **+3 / +2.5 / +1.5 right at .50, 4K / 8K / 16K**. The gain shrinks at 16K because there the wall is mostly the lowest setting's bytes.

**5. KILL TEST (about 2 GPU-h)**

1. Train the probe on existing calibration generations (about 0.3 GPU-h).
2. Use the fork set (100 maths and 100 puzzle texts, same first 6,144 tokens). At token 6,144, compute s_u and build two equal-byte cut sets of 96 heads to 2 bit: one predicted to shorten the text most, one predicted to lengthen it most.
3. Free-run both arms up to 8K more tokens (about 1.5 GPU-h in vLLM).

Prediction: the shorten arm ends at least 600 tokens earlier at the median, with the right sign on both tasks, and ended texts stay equally right.

**Kill** if the median length gap is under 200 tokens, the sign is wrong on either task, or the per-text Spearman between predicted and measured ΔL is under 0.2.

**6. Confidence: 25 %**

Weakest point: ΔL is a first-order, one-token derivative of a probe. It may not predict closed-loop length changes that are carried through the model's own words. A second risk is that reviewers read the method as "forgetting by choice". The defence is that it only picks among the codec's own span shifts.
