**Review of the candidate: clamped Weyl subtractive dither (Weyl‑SD) for the GGA+PW state codec**

**1. Is the mechanism right for this codec? No.**

How the codec actually steps (`ref163.py:80-95`, `gate169.py:29-43`):

- Every token, every element of every quantized head is encoded again: `U_t = A_t(X̂_t) + W_t` and `X̂_{t+1} = Q_t(U_t)`.
- `A_t(X) = a_t(I − β k kᵀ)X` applies a scalar decay plus a rank‑1 erase.
- `W_t` is the FP8 write popped from the queue, eight tokens late.
- `Q_t` is `fit_parts`. It refits row factors `rf` and column factors `c` from the tile every token, with signed symmetric levels (`qmax = 2^(b−1)−1`, a special path at width 2). There is no zero point and no `[0, 2^b−1]` grid.
- So a pure decay is absorbed by the refit scale. Between two encodes, an element changes only by the erase term, its share of the write, and any scale drift.
- With round‑to‑nearest (RTN), an element that gets no write is re‑encoded to the same code, so it receives no new error. A write smaller than half a step is lost every token. That loss is the dead band.

Error recurrence, per element in a scalar model (`a` = decay per token, `τ = 1/(1−a)`, `w` = steady write in level units, `d_t` = the dither at step t):

- **RTN:** `e_{t+1} = a·e_t + ε_t`. When `|w| < Δ/2` the code is stuck, `ε_t = −w`, and the error settles at a bias of `wτ`. With no write, `ε = 0`.
- **Dither fixed in time** (`d = ψ_ij`): the stored value lies on a grid shifted by ψ. Then `round(c − ψ + w + ψ) = c` for `|w| < ½`. This is RTN on a shifted grid, with the same dead band. It gains nothing over RTN.
- **Candidate (time‑varying Weyl dither, subtractive):** re‑encoding an unchanged value gives `X̂_{t+1} − X̂_t = Δ[round(δd) − δd]`, where `δd = d_{t+1} − d_t ∈ {φ, φ−1}`. That is `+0.382Δ` in both cases, every token, on every element, with the same sign.
  - The golden‑ratio sequence makes the requantization residual a constant, not something that averages out over time. The result is a coherent drift `e → 0.382Δ·τ`, larger than RTN's `wτ` whenever `w < 0.38Δ`.
  - The candidate's "Fourier harmonics away from DC" argument applies to `frac(u + d_t)` with a fixed input. It does not apply to an encode loop that feeds the reconstruction back in.
- **i.i.d. subtractive dither (Rand‑SD):** unbiased, but it injects a fresh `Δ²/12` on every element every token. Steady‑state variance is `Δ²/(12(1−a²)) ≈ Δ²τ/24`, about 42Δ² (rms 6.5Δ) at a = 0.999.

Which rule wins where:

- RTN wins wherever writes are sparse, large compared with the step (widths 4 to 8), or the head decays fast.
- Rand‑SD wins only for slow 2‑bit heads with persistent, same‑sign sub‑step writes, when `w > Δ/√(24τ)`. Even there, its noise raises the amax and so the scale. That is the feedback seen in E‑0169 p1's control.
- The candidate's Weyl rule wins in no regime of this codec. The fixed dither ties RTN.

Numbers in the candidate that contradict the packet:

- "Write‑back flush every 8 tokens" and α_eff = 0.999⁸ = 0.992. The packet (`areas.md:2`, `ref163.step`) re‑encodes every token. That changes every steady‑state figure, for example 3,906Δ² becomes about 250,000Δ².
- "44.6 % of write energy lost in the dead band." 44.6 % is how much the rank‑1 carry *reduced* the lost energy (`p1.md:6`), not the share that is lost.
- `u ∈ [0, q_max]`, `q_max = 2^b − 1`, zero point `z_t`. The codec is symmetric, with rank‑1 `rf × c` scales.
- "4 B/seq flush counter." The engine already knows each sequence's position, so this costs 0 bytes.
- E‑0128 p3d, E‑0142, the 25.2 MB figure and the +5.25 nats are not in this packet, so I could not verify them.

**2. Closest earlier work of ours**

- `earlier_records.md`: E‑0063, E‑0064 and E‑0067 tested zero‑byte Weyl rounding. At about 4.75 b it does not recover RTN's loss and it hurts inside PW‑S8. The 12‑15 batch rejected K3 SR16. G‑0090 (graveyard) found that "KV dither is not independent".
- The most direct measurement is `p1.md:9`. A zero‑mean perturbation the size of the carry, injected every token through this exact loop, gave 2.9× DB7's lost‑write energy (LEW) and diverged in layer 22. Rand‑SD is that kind of perturbation.

**3. Strongest objection, and whether a small change removes it**

The objection: subtractive dither inside a loop that re‑encodes every token has a dilemma.
- A fixed dither equals RTN, dead band included.
- A dither that moves either drifts coherently (Weyl) or injects `Δ²/12` per token into a near‑integrator (i.i.d.).

A small change removes the drift but not the noise. Changed rule: `d_t(i,j) = frac(t²·φ + t·ψ_ij) − ½`, so that `δd` is equidistributed and `E[ε] = 0`. The fresh variance on elements that receive no write remains.

The only form that injects noise just where writes are lost is "dither only the write increment". That is the carry family, already dropped by its frozen gate.

**4. Cheapest check without a benchmark** (use `gate169.py` as is: forced traces, exact fp32 `S*`)

- **Arms (5):** DB7 (RTN), fixed‑ψ SD, Weyl‑SD as written, Rand‑SD (seeded), and the quadratic‑Weyl variant above.
- **How to implement each arm:** run `fit_parts(U)` to get `rf, c`. Then compute `z = clamp(round(U/(rf·c) + d), ±qmax)` and decode `rf·c·(z − d)`. At width 2, d must be measured in the level spacing.
- **Statistic:** the relative squared logical‑state error on width‑2 heads at t = 511, which the gate already computes. DB7 = 0.568.
- **Threshold, frozen before running:** keep a dither arm only if it is at least 20 % below DB7 at both t = 255 and t = 511, and its mean signed error per element is within ±0.05Δ.
- **My prediction:** fixed‑ψ is about equal to DB7. Weyl‑SD comes out worse than DB7, with drift visible in the signed error. Rand‑SD is worse in slow layers.
- **Pre‑check:** a scalar CPU simulation of the loop reproduces the 0.382Δ drift in seconds.
- **Cost:** about 1 hour of code and about 20 min on one free GPU (the gate takes 11 min for 3 arms).

**5. Hardware**

- **Encode, per element per token:** about 6 to 8 ALU operations (hash ψ, multiply‑add t·φ, int‑to‑float, add before rounding, clamp).
- **Decode:** about 4 operations to recompute d and subtract it.
- **Memory traffic:** no extra HBM bytes, and no extra matrix‑vector products.
- **Fit:** it all fits in the existing `_sts` pass. That kernel is bandwidth‑bound (46 % of the step) and has ALU slack. Rand‑SD's Philox (about 15 to 20 operations) probably also fits. Hardware is not the obstacle.

I wrote the review only; nothing was run, and the 0.382Δ drift is an algebraic derivation not yet confirmed by the scalar simulation. I did not search the web, and the candidate's arXiv references are unverified.

verdict: DROP - the codec re‑encodes every token, so a fixed dither equals RTN and the golden‑ratio dither adds a coherent +0.382Δ drift per token, which removes the stated mechanism (the 20‑minute gate check above can confirm before anyone revives it).
