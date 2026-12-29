**1. What is left at layer / head level**

Nothing, as a method. Three reasons:

- **Allocation is not the lead.** Every arm that beat X is reproduced by forgetting alone on a fixed 8-bit state (fact 1).
- **X's lead over PM-KVQ is reach.** X releases the state's bytes to the KV; any rule that does so gets the same reach, because every order ends in the same all-2-bit state at the same length. With equal treatment the lead falls to 6 points at 8K.
- **Price refinements are closed.** Fitted prices, tokens left and write correction all failed (fact 5), and head-level price and joint static budget are published.

What survives is a finding (one budget buys length, not better tokens), not a method.

**2. The one problem I would bet on: fossil error**

A state head's rounding error is transient in the state, decaying with that head's half-life. But the attention layers above it write that token's K and V rows from the contaminated stream, and there the error never decays and is stored at full KV width.

So each KV row carries a noise floor set by the state widths at the moment it was written. X ignores this twice:

- it prices a KV head as one unit over rows with very different floors;
- it adds state and KV damage as if independent, though softmax matching saturates, so a row that is already noisy loses less from a coarser code.

It cannot arise for state alone, because nothing keeps an error past the half-life. It cannot arise for KV alone, because no second memory injects fresh error at each write. Fact 3 fits it but does not prove it: a 128-token stretch leaves 14.6 nats behind, with the split between state residue and KV fossil unmeasured.

**3. The method**

- **Measured online, no labels:** each state head's relative rounding error e_s(t) = ‖S − Q(S)‖² / ‖S‖², which the codec already computes at every token.
- **Measured offline, from the paired replays:**
  - a gain table J[h,s], the squared deviation of KV head h's rows per unit e_s;
  - a saturation constant c_h per KV head, fitted from that head's own KL at 4 / 3 / 2 bit.
- **Floor of block b:** n_hb = Σ_s J[h,s] · mean of e_s(t) over the tokens of b.
- **Price of taking block b from width w to w′** (δ_w is the codec's error variance at width w, p_h is X's head price, m_b is the block's share of attention mass):

  D_hb = p_h · m_b · [ f_h(n_hb + δ_w′) − f_h(n_hb + δ_w) ], with f_h(x) = x / (x + c_h)

- **Entry into the queue:** KV units become (head, block). Each enters the same queue at D_hb per freed byte, beside the state heads. As c_h → ∞ this reduces to X.

Nearest published work is PM-KVQ, the joint static budget (2611.38968) and token-saliency KV widths, which I cite from memory. None of them sets a row's width from the error another memory wrote into it.

**4. Where it can win**

Only at .50 or below, at 4K to 8K, where texts stop on memory and X is at 58 to 64. At .60 and above no text stops on memory and X is level with the mixed rival, so expect 0.

Reach is fixed by the end state, so the gain can come only from better tokens on the way, which fact 2 says is the minor part. The ceiling is about 10 points. My forecast is +2 to +3 at 8K .50, close to the noise of 400 texts, so the verdict must be paired.

**5. Cheapest first test**

It needs head-and-time widths only, about 1.5 GPU-hours on the 40 texts.

- **Arm A:** state heads with half-life 32 to 128 at 2 bit for 128 tokens, then restored.
- **Arm B:** all KV at 2 bit instead of 4.
- **Arm AB:** both.

Two readings:

- **Fossil share** = A's KL per token at 1,536 to 2,048 tokens after the stretch (state residue below 2⁻¹²), divided by its KL in the first 128 tokens after.
- **Additivity** ρ = [KL(AB) − KL(B)] / KL(A).

Before any GPU time, check X's existing per-head KV points: if damage at 4 / 3 / 2 bit is linear in δ_w, there is no saturation and the method is dead.

Kill if fossil share is below 10 % or ρ is above 0.85. My forecast is fossil share 12 % (range 5 to 30) and ρ 0.9, so about a 30 % chance of passing both.

If it fails, the state–KV coupling is not there, and the user's later token-position stage becomes a KV-only problem that is largely published.
