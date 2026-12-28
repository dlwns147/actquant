**1. Root cause**

A cut adds the same extra forgetting rate to every head, whatever its half life. The harm or help of that rate depends on the lags at which a task keeps useful content versus stale content. In equations:

- A b-bit write loses a share ρ_b of old content, so the half life τ becomes τ′: 1/τ′ = 1/τ + ρ_b/ln2. With ρ₂ = .0445 this gives 72 → 12.8 and 5.6 → 4.1, which matches the record.
- The relative loss of reach is τ·ρ_b/ln2: 0.36 for fast heads and 4.6 for slow heads.
- The value of a cut is Δ_h(b) = Σ_k [2^(−k/τ) − 2^(−k/τ′)]·g(k) − κ·P_h(b). Here g(k) is the signed use of content at lag k, and P is X's squared noise price.

Fast heads only lose content a few tokens old. That content is still exact in the KV, so it is mostly the phrase that starts the next repeat, and losing it shortens the loop in both tasks. Slow heads lose content 13 to 1,000 tokens old. In puzzles that content is deduced facts, so g(k) > 0. In maths it is mostly earlier attempts, so g(k) < 0.

**What would refute it:** cut the 347 slow heads to their widths but restore their retention. To do this, rescale old content by 1/(1−ρ_b,h), measured on calibration replay; this adds no forgetting. If puzzle harm stays above 80 % of −50.5, the root cause is wrong and the harm comes from noise.

**2. Method: a signed lag-kernel price**

- **Inputs per head (calibration text replay):** the keep factor λ_h, and ρ_b for b = 6, 4, 3, 2.
- **Estimating g (calibration items only):** run paired free forks that cut half-life octave bins by halving. Each bin's fork effect is y_i = Σ_j A_ij·g_j + noise, where A_ij is the summed retention loss of bin i's heads at lag bin j. g and the scale κ come from least squares; κ is also fitted on one fork with all KV at 2 bit. This fits about 8 numbers on about 660 maths and 420 puzzle items.
- **Each single head then gets its own value Δ_h(b)** from its λ_h. A KV unit gets Δ = −κ·P_u, since KV damage is flat in time.
- **One queue:** priority = −Δ_u(b)/bytes freed.
  - Any cut with Δ > 0 is taken at once, at the first token. Zero is the only threshold; no value is set by hand.
  - All other cuts wait until memory is full, then the lowest priority is taken first.
- **Why this is more than decay-weighted bit allocation** (DAMP, STEPQuant): those methods treat a long-lived error as monotone harm and are unsigned and likelihood-based. Here the cut is modelled as a change in reach, ρ_b/ln2, whose value can be positive, and it is calibrated on accuracy. That matters because likelihood differs by only .0001 nats while closing chances differ by 10 %.

**3. Is it ours?**

- [DAMP 2608.27513](https://arxiv.org/pdf/2608.27513) and [STEPQuant 2609.38169](https://arxiv.org/pdf/2609.38169): static and unsigned; they cannot say a cut helps.
- [COAR 2404.11534](https://arxiv.org/abs/2404.11534): a signed linear attribution over components, refitted for each example. It has no shared physical kernel over half life, does not set when to cut, and has no byte queue.
- [GGA 2610.39931](https://arxiv.org/pdf/2610.39931): reports shorter outputs, but its price is a gradient loss.

The claim is thin. It amounts to X plus a learned signed kernel and cut-at-once. What is new is the forgetting identity (1/τ′ above) and the inversion through the lag kernel. g may differ by task mix, and a mixed calibration set blurs it.

**4. Forecasts and tests**

- **The running 55-head fork:** I expect the harm to be spread across the slow heads. Keeping the named 55 should be at most a few points better than keeping 55 others: puzzles about 9 against 5, difference +4 [−4, 12]. Maths gains in both arms about equally.
- **Next test (≤3 GPU-h):** 60 calibration puzzles and 60 maths train items, forked at 6,144 tokens, 2 continuations each. Arms: fU against fU with retention restored.
  - Kill: restoring retention brings back fewer than 10 puzzle points.
  - Prediction: puzzles rise from about 2 % to 30 % or more, and the maths gain shrinks from +19.5 to +8 or less.
- **Accuracy test:** X against X+S at .50, at 4K, 8K and 16K, with 200 items and 2 seeds, verdict frozen in advance. The owed controls are the same rule forced to wait for full memory, and random cuts of equal bytes taken at once.

**5. Expected gain over X at .50**

| 4K | 8K | 16K |
|---|---|---|
| +1.5 [−3, 6] | +2.5 | +3.5 |

The gain comes from three things:
1. The fast-head gain starts at token 0 instead of at .36 to .56 of the length limit. In the head-split fork the gain was +14 / +11.
2. KV cuts are pushed later, because the 4.7 MB the fast heads free becomes available early. The KV cut costs puzzles −12.5, and X's squared price ranks it below the helpful fast-head cuts.
3. Shorter texts that end move the length wall a little; the wall stops 32 to 40 % of texts.

The gain should be larger at long lengths because the cut has more tokens to act on. Confidence is low to moderate.

**Weakest point:** X already cuts most of the 421 fast heads. If their benefit fills up within a few thousand tokens, which the fL fork does not show, cutting earlier buys about 0 and the method is X again.
