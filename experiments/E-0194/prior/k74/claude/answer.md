```
VERDICT: GO. Nobody has published a per-head recurrent-state width that goes back UP during one text, by phase, paid for from the same cap as the KV cache. The gain over a fixed per-head GGA+PW plan at equal bytes is size unknown, so the first thing to measure is each head's damage per token in thinking versus answer at 2–8 bit with PW. The closest published evidence points against the planned direction (2612.29580 App. C, below).

Closest works
- arXiv 2610.39931 GGA+PW (2026-10, HTML): "GGA determines head bit widths and FP16 pivots offline… Deployment directly uses the frozen… bit-width table" (§4.1, §4.2.3); "the bit width of every head [is] frozen" (B.5). KV is left out of the accounting. Shared: per-head state widths with PW. Differs at: widths never change, no phase.
- arXiv 2612.29580 (2612): "slowest 10% of heads in fp32 removes most of the degradation" (§4.3). "Across nine of the ten models, bf16's excess budget hits occur while still thinking". Answers cut after </think> "change by less than 1 point" (App. C, Tab. 10). Shared: slow heads, damage split by phase. Differs at: bf16 only, no schedule. It puts the slow-head damage in thinking, where the plan holds them at 2 bit.
- arXiv 2510.01290 ThinKV (2025-10, ICLR 2026): "We assign R, E, and T thought tokens to 8-, 4-, and 2-bit" (§4.2), used as R4E4T2 (§6.3). A width is set once when the token is written and never re-quantized. Shared: precision chosen by text phase. Differs at: KV only, no upward change, no recurrent state.
- arXiv 2505.18610 PM-KVQ (v2 2026-07): KV bits step down over time under a memory limit. Shared: widths that change over time under a cap. Differs at: only downward, no state.
- Zenodo 19500668 (2026-04, landing page only): a think/answer bit gap for KV, fixed allocation, no state.

Ids
2610.39931 part (static widths) | 2612.29580 part (phase of damage) | 2510.01290 part (KV, one-way) | 2505.18610 part (downward only) | 2612.18060 Downshift part (KV demote only) | 2603.08727 ARKV part (online KV demote) | 2607.16184 PagedWeight part (runtime weight precision vs KV, no schedule within one generation) | rStation/1 part (upgrades KV pages from a host copy, not state) | 2611.38968 different (uniform, static) | 2611.12127 different (16-bit state, from token 0) | 2510.08525 RLKV different (fixed heads) | 2609.02029 different | 2612.28739, 2611.07552 different (rank, not width) | 2610.15709, 2610.15139, 2611.01864 different (codec) | 2604.12374, 2606.15007 different (SR at 16 bit)

Is the need real: yes. Hybrid servers keep the running state in fp32 or bf16. arXiv 2612.07603 (abstract only) says compressing it "costs up to 11 points" and keeps it fp32 inside one pool shared with KV.

Strongest baseline to compare with: GGA+PW at fixed per-head widths at the same cap (arm G). Also a reversed schedule: wide state early, while KV is small, narrowing as the cap binds. That is PM-KVQ's logic, and it spends bytes when they are free. Raising width at the answer start spends them near the KV peak.

Settings
- Sampling temperature 1 / top_k 20 / top_p .95: the model card, OPEN in your notes until read off the code.
- PW queue m=8, FP8: 2610.39931 B.4 (inherited).
- Exact first token: PM-KVQ keeps it besides the window; the effect inside our setup was not measured.
- Running state fp32: 2612.07603 (up to 11 pts lost when compressed); 2612.29580: fp32 on the slowest 10% of heads recovers most of the bf16 loss.
- Others (W4 AWQ, KIVI+Hadamard, cap by ledger, natural-end metric): no published work found that sets them otherwise.

Seen only in a listing or abstract: Zenodo 19500668, 2612.07603, 2610.05685, DAMP 2608.27513. The 2610.39931 PDF would not parse, so I read the HTML version.
```

Sources:
- [ThinKV](https://arxiv.org/html/2510.01290)
- [GGA+PW 2610.39931](https://arxiv.org/html/2610.39931)
- [2612.29580](https://arxiv.org/html/2612.29580)
- [Think Less, Store Smarter (Zenodo)](https://zenodo.org/records/19500668)
- [Run Exact, Rest Compressed](https://arxiv.org/abs/2612.07603)
- [Spend Bytes on Breadth](https://arxiv.org/abs/2610.05685)
- [DAMP](https://arxiv.org/pdf/2608.27513)
- [2611.38968](https://arxiv.org/pdf/2611.38968)
