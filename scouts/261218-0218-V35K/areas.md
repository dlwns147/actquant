- Direction: process/decisions_calls/1218-next-axis
- Areas (slice keys): recurrent state; gated deltanet; linear attention; kv cache quantization; error propagation
- Topics (Codex own choice, 1218-next-axis): resume the STATE model first from the K3 code-flip fact: derive the conditions under which
  low-bit repeated quantization of the recurrent state and scale feedback (state error -> attention/KV codes -> later reads) change the
  state allocation order. Frontier state rows (GGA+PW, PACE, STEPQuant, LoReS, Gramian, window-corrected Fisher) all price state error
  first-order and independently of the KV codec.
- Scope: STATE side of D1 (G-81 first); candidates are mathematical models grounded in the newest papers' limits (G-76, G-77); KV only as
  the channel that carries state error; experiments only where the model needs them (D-138).
- New fact: E-0145 p1 (12-18): with real K3 KV writes open, any state injection on L1 h25 / L12 h6 (even 1e-3 of the residual) flips KV codes
  and gives a finite output response ~100x the linear Eq. 8 price, heavy-tailed (top-3 of 32 windows carry 56% / 83%); with K3 off the
  response is linear (ratio 1.03). E-0144: pricing Eq. 8 at the K3 operating point (straight-through) changes only 3-4% of 7 MB widths.
- Closed (do not re-propose): norm / feature-region stability bounds (stb1, G-0173); OP-Eq8 (G-0174); replay re-injection price (srp1);
  per-step re-rounding residual with scale move (drr1, known); write-cancellation vs read factorial on one exchange (C-0174 PARK, SE too large).
- Families: (a) gradient-weighted state allocation (GGA+PW 2610.39931, Eq. 8; our 2K head DP beats its rule at 7-9 MB: +16..+19 / +3.7 pt); (b) lifetime / window-corrected importance (2612.12939; STEPQuant 2609.38169); (c) forward observability weights (2609.30950).
