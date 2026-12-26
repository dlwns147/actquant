```
VERDICT: GO — No one has tested whether (rounding error) × (read strength) × (time at that width), computed without accuracy, puts static and lowered-when-full KV plans in the same order as measured damage. Size unknown. The first measurement is the rank correlation between this score and measured damage over plans with equal bytes.

Closest works (method or full text opened):
- PM-KVQ, arXiv:2505.18610v2 (2025-05, rev. 2026-07), §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy". §3.2 Eq.5: s = ||G_K ⊙ (K − Q_b(K))||_1 + the same term for V. The gradient already carries all later reads, so this is error × read in one number. Shared: lowering when full, and a per-block error × sensitivity score. Differs at the time step: one width per block is chosen by an integer program, and no static-vs-progressive comparison is made at equal memory (App. C.3 says it is not strictly equal memory). Table 4: how the shrink is done alone moves AIME24 pass@1 from 12.08 to 38.33. So the schedule matters a lot, but nothing predicts it.
- Geodesia-KV, arXiv:2608.23599 (2026-08), §3.3 Eq.3: min Σ m_b·e_b(L_b), with attention mass taken as an EMA (§3.1). §3.2: after retire_after, "its assigned precision becomes immutable". Shared: mass × error, one-way demotion of 64-token pages. Differs: no duration term, no static-vs-demote comparison, and no check that the score ranks plans. Results are PPL and KL only.
- RDKV, arXiv:2605.08317 (2026-05), Eq.2/5: w_t = Σ_τ a_{τ,t}, ΔD = Σ w_u σ_u 2^(−b_u). Shared: attention × error as a cost. Differs: allocation is "frozen after prefill" (streaming re-budgeting is listed as future work), and the score is never checked against accuracy.
- Downshift, arXiv:2612.18060 (2026-12, abstract only): lowers blocks under memory pressure, but the abstract does not say how blocks are chosen.

Ids from the files:
2505.18610(v2) part: lowering when full + grad×error; no time term or plan ordering
2608.23599 part: mass×error, demotion; no duration or ordering check
2605.08317 part: attention×error; static only
2612.18060 part: when to lower; no damage score (abstract only)
2603.08727 ARKV part: demote BF16→FP8 by importance; no prediction test
2611.29497 Gossamer part: utility-based quantize action at the cap
2608.05326 QEvict part: promote/demote by attention drift
2611.10096, 2512.19206, 2612.22714, 2605.06675, 2502.04420, HqeKV findings-acl.201, 2608.28911 different: static allocation
2610.11245 ReadKV different: read width per query, nothing stored is lowered
2606.08635 SpectrumKV different: transfer tiers, single pass
2609.33536 ElasticKV, 2510.01290 ThinKV part: pressure-driven fidelity; no damage law
2611.35589, OpenReview:34VlQmtqkM, 2608.06564 part: these predict damage, but for weights, a margin or a decision, not KV time
2610.02235 part: mass × gap for eviction only

Is the need real? Yes. PM-KVQ, ARKV, Gossamer, Downshift and Geodesia all ship or propose lowering when full. Each picks blocks by attention or gradient heuristics, and each is judged only by end accuracy or PPL. None checks that its score predicts the damage.

Strongest comparator: PM-KVQ's gradient-weighted block score with an integer-program allocation, plus its Equivalent Right Shift (Table 4). Also compare against Geodesia's mass × error demotion, and add a static RDKV-style allocation at equal bytes.

What I did not see in full: RDKV past character 100k, Downshift (abstract only), and READKV, QAQ, ZipCache and MiKV (seen only in search snippets).
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v2), [Geodesia-KV](https://arxiv.org/html/2608.23599v1), [RDKV](https://arxiv.org/html/2605.08317v1), [Downshift](https://arxiv.org/abs/2612.18060), [ReadKV](https://arxiv.org/pdf/2610.11245), [TriAxialKV](https://arxiv.org/pdf/2605.17170), [MixKVQ](https://arxiv.org/pdf/2512.19206), [SpectrumKV](https://arxiv.org/html/2606.08635v1), [LowRAM](https://arxiv.org/pdf/2611.07025), [KV-CoRE](https://arxiv.org/pdf/2602.05929), [MoE-nD](https://arxiv.org/pdf/2604.17695)
