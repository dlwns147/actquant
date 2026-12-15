The strongest omitted recipe is a change to the eviction rule inside the incumbent cell, and it costs no state bytes.

```attack
Strongest omitted eligible recipe: the incumbent cell (K3-S30 at 96 MB) with a different eviction rule (uniform random, prompt and sinks kept, or a GDN-signal score) in place of its SnapKV-D fallback (observations E-0118 p1: "KV g128 PK schedule + SnapKV-D fallback").

Why it is eligible and close: K1's gain comes entirely through eviction. It frees up to 19.97 MB, about 3,000 K3 slots, and its planning target uses c = -2.79 pt per 1K evicted tokens (E-0132 p2, K1 arithmetic). A rule that lowers the loss per evicted token goes after the same deficit with zero state change, zero projector buffers, no basis calibration and no new kernel. Published evidence says the incumbent's rule is weak. Random Attention (arXiv:2609.03430) finds random per-head eviction matches the strongest scorer on reasoning traces with Qwen3-4B/14B/32B. BreadthKV (arXiv:2610.05685) finds random >= SnapKV-D on Qwen3-8B. GateSight (arXiv:2610.14754) beats SnapKV by about 36 pt mean (54.4 -> 90.6) on hybrid AIME decode.

Outcome that selects it: the compact recurrence gains +3.4 over K3-S30 (SnapKV-D), while K3-S30 with random eviction gains +3.1 at the same measured 96 MB, higher throughput and no build cost. K1's rival list (K3-S30, KIVI g128, PM-KVQ, GGA+PW, SPARE v3, Plane/Ruiz, BASS control) contains no eviction-rule variant, so its WIN clause ("+3 vs strongest eligible matched-cost incumbent") fires against SnapKV-D cells, and a costlier method is adopted for gains a free rule change provides. The two might also partly stack, but K1 cannot attribute its +3 without that arm.

Repair: add K3-S30 + random eviction (and, if available, a GDN-signal score) to the incumbent set at 96 MB, in the same item x seed pairing. Require K1 to beat the better of these, or to add >= 3 pt on top of the better rule.

Secondary uncharged cost: computing U^T A_t U per token and per head in the decode path. The S20 codec kernel is already the goodput blocker (E-0130 p1: 39 % of roofline, 1.56x R16 time; E-0126 p10 still running), so the D3 6,000 tok/s clause may fail for the challenger alone.
```
