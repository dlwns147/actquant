**1. Harm.** A cut harms when it moves next-token chance onto tokens the uncut model had ruled out, because one such emission is absorbing (a grid never reached, an unclosed string, a missing comma), while moving chance among tokens the uncut model held open is only another sample.
- It explains the thinking table (the p ≥ .999 row orders the forks almost exactly), the cancellation (W's sharpening at choices is harmless) and the comma (one forced place).
- Refuted if W's lost comma mass lands on tokens with uncut p > .05, or if the price restricted to places with uncut p < .5 orders the forks as well as the full price.

**2. Price.** Per token, the uncut model's surprise at what the cut model emits, over its own baseline:

Δ_t = Σ_x (q_t(x) − p_t(x))·(−log p_t(x)) = KL(q_t‖p_t) + H(q_t) − H(p_t)

- The entropy price was the visible half of this; the log-odds weight replaces the .999 threshold.
- Text price = Σ_t max(0, Δ_t), a sum and not a mean, with the top single-token term reported beside it.
- Why this sum: breaks are absorbing, so log survival adds over tokens, and being surer at token 100 cannot repair token 5,000, so credits may not cross tokens.
- Predicted order, thinking only: A < G < W < Q < D2 ≈ P < V < C2 ≈ F.
- On whole texts W jumps to the top: about 4 nats at one place against G's ≈ .3.

**3. Head prices in 12 GPU-hours (≈14,400 rows).**
- **Single heads at 2 bit:** 832 cells × 6 texts ≈ 5,000 rows, 4.2 h, with duplicate uncut rows as the noise floor.
- **Noise:** I expect signal-to-noise ≈ 2–3 for a W-class head, above 10 for C heads, and A-class heads only bounded above, which is enough for a queue.
- **Other widths:** 3.3 h of random 10% subsets at mixed widths, fitted additively, to get the width exponent per layer group (rounding power is ×4 a bit).
- **Additivity:** 1.5 h on A, W, Q and 20 random 32-head sets, group price against the sum of head prices. Pass if the ratio is in [.7, 1.4] and Spearman ≥ .8. Independent rounding errors make cross terms zero in expectation.
- **Remainder:** 3 h for the onset rows of point 5.
- **Not the adjoint:** the comma is finite accumulated drift, not local curvature.

**4. When.** Cut when memory is full, never before.
- Harm is a hazard rate times the tokens after the cut, so an early cut buys only exposure while memory is free.
- At a fill, take the cut with the least hazard rate per byte freed. Every candidate's harm multiplies the same unknown remaining length, so it cancels and the end need not be known.
- KV cuts also free future bytes: credit them for a remaining length equal to the elapsed length (the ski-rental guess, 2-competitive). So state cuts come first and KV cuts become cheaper later.

**5. Decisive test.** Take 60 fresh uncut whole texts from new task families with other closings (XML, code fence, list bracket), none from calibration or benchmark. Freeze the price from replay, then compare it with the unparseable-closure rate of each cut's free runs (used in the test only, never in the score).
- **Kill:** Spearman over the nine cuts < .8, or W's top token carries < 50% of its text price, or the price of W with onset at mid-text exceeds .7 of full W.
- **Forecast:** Spearman ≈ .9, top-token share ≥ 60%, mid-onset ratio ≈ .5, and W at 3 bit under .3 nat a text.

**Nearest papers** (IDs from memory, not searched this round):
- [HAWQ-V2](https://arxiv.org/abs/1911.03852): second-order mixed-precision sensitivity.
- [SqueezeLLM](https://arxiv.org/abs/2306.07629): sensitivity-weighted LLM quantization.
- [KVQuant](https://arxiv.org/abs/2401.18079): KV-cache quantization.
- [Scheduled sampling](https://arxiv.org/abs/1506.03099): error accumulation in free-running generation.
- [PM-KVQ](https://arxiv.org/abs/2505.18610): from your facts file.
