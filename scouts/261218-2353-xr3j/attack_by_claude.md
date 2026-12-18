## K2

**1. Cause.** One case found. The rival is direct recurrent damage in layers 10-17, with old keys playing no part.

The selector prices a head by how much its late writes move the old 112 decoded keys. That movement can only pass through new-key changes that land on a per-channel extremum. Two consequences follow:
- **The offset term cancels.** In the candidate's own identity, K_i = m + s·c_i, the shift Δm is common to every token in the group. It drops out of q·(ΔK_i − ΔK_j) for both old slots. Only c_i·Δs and code flips remain.
- **The price ranks heads like a downstream-influence price.** With Hadamard-rotated channels, an extremum falls in the last 16 of 128 tokens with probability about 1/8 per bound, and boundary phase is item-specific. A static plan therefore sees each head's expected old-key response as about a constant times its influence on the new keys. That is a downstream-influence ranking, and p73 says it favours the layer-10-17 heads (+17.9 ± 2.2 for protecting layers 10-17, line 352; my memory note on p73 records the gain as "layers 10-17, KV on is the factor").

Concrete outcome: the locked price protects layer-10-17 heads, completion is +6.5 [+5.3, +7.7] over DP Eq. 8 at equal measured peak, throughput holds, and long input is within 0.01 (E-0108 shows RULER/HELMET never separate cells). Every WIN clause fires: the lower bound exceeds +5, plus the peak, throughput and long-input clauses. Meanwhile the old-key-only transplant sits at sham level. That is expected, because state-width actions are tiny per token: one head fp32→int8 gives KL 4e-7, against 2.4e-4 for a K3 group (E-0117). The old-key path is a sub-fraction of that. The candidate puts mediation in `secondary`, so WIN attributes the gain to a mechanism that did not operate.

**2. Method.** Three problems.

(a) **Wrong binding incumbent.** The binding state incumbent is our per-head DP (A7 39.4 vs G7 23.1, +16.2 ± 2.5 at K3 / 7 MB; E-0128 p13), and D-144 names "our DP vs GGA+PW rule" as the state contest. DP over GGA Eq. 8 is a weaker arm. Selecting outcome: challenger minus our DP falls inside ±5 while challenger minus Eq. 8 DP exceeds +5. Our DP is then selected at no fork cost.

(b) **Uncharged cost.** The price needs sampled 512-token forks for every legal 3↔4 swap screened. With 96 head groups, swaps in early and middle layers number in the thousands, each at 32 prefixes × 4 arms. The arithmetic covers one diagnostic, not the selection search.

(c) **The objective's sign has already failed here.** The objective is change in reasoning-close-token probability. The drop in log p(</think>) at the closing position had the wrong sign for GGA+PW (−0.24) and PACE48 (−0.13) (E-0073). The cap-gap traces also already stated the answer: 48% [32, 62] (E-0153 p5). Termination failure is not read from close-token probability. Selecting outcome: cap rates move the other way from the objective's prediction, and teacher-forced whole-trace dNLL (rho 0.77-0.93 to cap rates, E-0073) picks the better plan.
