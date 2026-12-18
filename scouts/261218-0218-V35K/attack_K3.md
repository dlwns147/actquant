```K3
Strongest omitted recipe: GGA Eq. 8 with a replay-divergence screen
(no 2-bit width for any state unit whose replay norm diverges). It costs
minutes of replay per plan, not about 3-4 GPU-h per exchange.

Rival mechanism. The swap trades 2-bit and 4-bit widths between two
units. Our own records show that some Qwen3.5-4B GDN heads are unstable
at 2 bits under the real codec. E-0142: layer 22 head 16 at 2 bits
reaches 3,824x the fp32 state norm, and 4 heads diverge under replay
(E-0139 p3). Eq. 8 is a first-order price on the reference trajectory,
so it cannot see this blow-up. Suppose one of the two swapped units is
a diverging head. The Eq. 8 choice then puts it at 2 bits, its state
runs away, and thinking fails to terminate (caps).
- The coupling estimator will see large weighted first disagreements
  on that branch, lock the opposite choice, and win held-out by more
  than 2 points.
- The win comes from state-norm divergence inside the state codec
  (scale feedback), not from K3 code crossings or finite-width
  first-disagreement risk.
- Every WIN clause still passes: equal bytes, a locked choice opposite
  to both Eq. 8 controls, and a lower bound above +2.

Expected numbers. In E-0142 the carried 7 MB DB7 state lost 29.9 points
to an fp32 rebuild. If even a fraction of that runs through one
divergent head, the paired gap is several points, mostly
capped-to-correct swaps. Where neither swapped unit diverges, I expect
a tie inside ±2.

Uncharged cost. The candidate does not say how the one tested pair is
chosen from 768 heads. Screening candidate pairs until an
"opposite-choice" swap appears is selection cost and should be charged.
If the pair is picked by norm growth, the screen has already made the
decision.

One separating intervention. Add a third arm: Eq. 8 plus the replay
screen at the same packed bytes. Run the locked swap once with K3 and
once with bf16 KV.
- If the screened Eq. 8 arm matches the coupling choice and the gain
  survives with K3 off, select the screen. The finite-width estimator
  adds nothing at about 3-4 GPU-h per exchange, and its named cause is
  not acting.
- The candidate is supported only if the coupling choice beats the
  screened arm by at least 2 points with K3 on and the edge shrinks
  with bf16 KV.
```
