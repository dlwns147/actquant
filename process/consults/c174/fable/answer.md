**1. Root problem and claim**

State error is a flow and KV error is a stock. The state is re-encoded at every token, so its write error stops the moment the width rises, while a lowered KV block is damaged for good. Our queue treats both as stock, lowering only and using one price per head for the whole text, so it locks 162 heads at 2 bit just when their price jumps from .0003 nats a token to 1.6 nats at one place.

The fact supports this claim: XW's puzzle loss is answer-time write error and is repairable, so state width should move both ways, with bytes lent and reclaimed.

Not yet supported:
- **Pays under a cap:** the rise gave only +7.1 where the 1.2 MB fits.
- **Moment found without `</think>`:** the rise was placed there by hand.
- **Which heads and what width:** raising every head gave the same 90.8, so the needed subset and width (4 bit may do) are unknown.
- **Unclosed texts:** the 196 items all had closed thinking.
- **KV payment:** paying with earlier KV cuts may hurt the thinking or the maths gain.

**2. Method: rent against purchase, one queue**

- **Measurement:** pulse replays on given text. Lower head h to width w for 64 tokens, restore it, and sum KL(uncut‖cut) over the next 2,048 tokens. Divided by 64, this is the rent r_h(w, c) in nats per token. Pulses start at sampled positions over whole texts.
- **Context c:** cluster pulse windows by their rent vectors, not by token identity, into two classes. I expect the split to fall on `</think>` in over 95 % of windows. Then the token is a measured change-point, legitimate as a format token the model itself emits, like the end-of-text token already used. If the split does not fall there, use the cluster's own nearest-centroid detector.
- **State, every token:** widths solve min Σ r_h(w_h, c) subject to bytes, greedy by Δr per byte with shadow price λ_c. This is cheap because it is reversible.
- **KV, one-way:** cut unit u when d_u / b_u < λ̄ = π_think·λ_think + π_ans·λ_ans. Here d_u is the permanent damage per token, b_u the bytes freed, and π the measured token shares.
- **Who pays:** because a KV cut outlives the phase, the answer's high λ makes KV go down earlier, which reserves the 1.2 MB. The payers are KV units with the least d/b and state heads with low answer rent.
- **The 162 heads during thinking:** only half explained. The rent (.0003) says 2 bit is nearly free, but no given-text price says to lower before memory is full. The shortening (maths 40 to 90) stays an empirical fact. I would state that openly.

**3. Nearest published work**

- **Nearest:** PM-KVQ (one-way, KV only), STEPQuant and GGA+PW (offline lifetime price, static), 2611.38968 (static joint budget), LoopKV (KL replays), 2610.15139 (scale feedback).
- **Outside LLMs:** timestep-dependent bit-widths for diffusion models (TDQ).
- **Ours:** the stock/flow asymmetry in a hybrid, reversible state width as lending inside one queue with irreversible KV, and pulse-measured rent with a measured change-point.

**4. Convincing comparison and rivals**

Run 8K .50, where the cap binds, with 400 texts and paired seeds: XW + rise paid by KV against XW with the same 162 heads fixed at 3 bit and at 4 bit from token one.

- **Most dangerous rival:** the fixed width. If fixed 4 bit keeps maths near 90 and puzzles near 85, the rise is worth nothing.
- **Second rival:** PM-KVQ given the same answer-time rise. If it gains equally, the contribution is "more bits for answers", not the joint queue.
- **Placebo:** the same rise of equal length at a random thinking position. It should gain about 0.

**5. Forecast and kill number**

These are judgment forecasts, not computed.

| Cell | Maths (XW now) | Puzzles (XW now) |
|---|---|---|
| 8K .60 | 90 (90) | 84 (72) |
| 8K .50 | 90 (91) | 77 (70) |
| 16K .50 | 87 (88) | 77 (68) |

Kill if any of these holds:
- 8K .60 puzzles below 80, which is no better than the fit-only +7.1.
- Maths falls more than 3 points in any cell.
- Fixed 4 bit comes within 3 points on both families at 8K .50.
