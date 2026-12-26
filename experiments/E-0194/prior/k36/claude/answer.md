```
VERDICT: STOP
The usable core is already published. GGA scores each state head by an adjoint of the later loss. The joint paper sets one KV+state budget and finds the two memories allocate almost independently. The new part, "few bits on purpose for superseded content", points the wrong way: low-bit nearest rounding keeps old state rather than erasing it.

Closest works
- GGA+PW, arXiv:2610.39931 (2026-10, full HTML). Eq. 8 weights each head's residual by the squared writeback adjoint G^wb, "greater weight to quantization residuals at loss-sensitive coordinates" (§4.2.2). The adjoint runs through A_t, which includes forgetting and the delta-rule correction (§4.2.1), so erased content already gets a small weight. Shares: the score is read by later tokens. Differs: state only; App. B.5 "excludes ... full-attention KV caches"; no explicit superseded term.
- Joint KV-Cache and Recurrent-State Quantization, arXiv:2611.38968 (2026-11, full HTML). §4.5 eq. 14 "b_kv|KV|(T)+b_s|S| ≤ B"; §7.1 the memories "can be allocated almost independently"; §4.3 under small updates "the stored state freezes". Shares: one budget for both memories. Differs: one uniform width per memory, found by a grid.
- STEPQuant, arXiv:2609.38169 (2026-09, HTML; text after char 100k not read). Eq. 7 lifetime L_u=Σexp(2jℓ_u), "accounts for both the magnitude ... and how long it persists" (§3.2). Erasure by the delta rule is described in §3.1 only, not in the score. Differs: lifetime comes from decay, not from what later tokens read.
- Positions Are Not Facts, arXiv:2609.33759 (2026-09, abstract only). Masking an obsolete record helps in controlled edits, but "text-detector-selected masks show no clear advantage over random masks at the same rate" on natural text.
- SleepGate, arXiv:2603.14517 (2026-03, HTML). A learned supersession gate: "entries are downweighted, not deleted" (§8.5). Tested only on a 793K-parameter synthetic model. No precision allocation.
- Listing only: PI-LLM 2506.08184; TRIM-KV 2512.03324 (abstract).

Ids
2610.39931 part (step: read-weighted score)
2611.38968 part (shared budget)
2609.38169 part (lifetime, no reads)
2612.29580 same-direction evidence against (step: superseded→few bits; seen in file note only: fp32 on the slowest 10% of heads removes 88% of excess budget hits)
2611.12127 part (bf16 state lengthens reasoning)
2604.12374 part (RTN cast raises verbosity)
2609.33759 part (superseded content)
2609.38866 part (stale values)
2609.30950 part (Gramian readout)
2610.15139 different (scale feedback)
2608.27513 different (decay rule)
2609.04098 different (overwrite stated qualitatively)
2610.15709 different (write-only rule)
2609.04490 different (GRU write-back)
2612.11121 different (video retention)
2510.00636 part (future-query KV scoring)
2610.14754 different (GDN signals for eviction)
2605.08317 part (KV-only rate-distortion)
2611.07552 / 2612.28739 different (rank, not bits)
2605.07755 different (error-control theory)

Is the need real?
Serving a hybrid under a fixed memory cap is a real need. Today people tune uniform KV and state widths by grid (2611.38968) or use GGA+PW for the state. The superseded term has no measured payoff. On natural text, choosing what to hide by detector does no better than random (2609.33759). For the recurrent state, low bits stall forgetting (2611.38968 §4.3; 2612.29580). So starving a head whose content is superseded keeps that content alive instead of removing it.

Strongest baseline to beat
GGA+PW-S8 for the state (4B: 69.83 vs STEP+PW 63.67), with the KV width chosen on a measured joint (b_kv, b_s) Pareto grid at equal packed bytes.
```

Sources: [GGA+PW](https://arxiv.org/html/2610.39931) · [Joint KV/state](https://arxiv.org/html/2611.38968) · [STEPQuant](https://arxiv.org/html/2609.38169) · [Positions Are Not Facts](https://arxiv.org/abs/2609.33759) · [SleepGate](https://arxiv.org/html/2603.14517v1) · [PI-LLM](https://arxiv.org/abs/2506.08184) · [TRIM-KV](https://arxiv.org/abs/2512.03324) · [QueEn](https://arxiv.org/html/2612.23010) · [AvoKV-E](https://arxiv.org/abs/2610.03007) · [RDKV](https://arxiv.org/pdf/2605.08317) · [ARKV](https://arxiv.org/html/2603.08727v1)
