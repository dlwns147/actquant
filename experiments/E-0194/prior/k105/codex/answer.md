```text
VERDICT: GO — Whether retention and residual size improve on rounding every stalled entry stochastically at 2–8 bits remains unmeasured. Size unknown. Measure that difference first.

What is already published

1. Compute the recurrent update, round to nearest, and identify entries whose stored code would remain unchanged.
2. Measure the discarded displacement and the retention of the state.
3. At write-back, use both to decide which stalled entries receive stochastic rounding (SR). Leave other entries at nearest.
4. Test correctly completed answers under equal runtime memory.

The first step and much of the third are already published.

December 2026 — Cannot Forget, Cannot Stop
https://arxiv.org/html/2612.29580v1
Appendix E, Table 14: “bf16, only stalled entries rounded stochastically” reaches 60.5% accuracy versus 22.1% nearest and 58.1% FP32 on Qwen3.5-9B. Table 15 shows every stall receives SR. Residual size already determines movement probability. Retention is studied separately.

October 2026 — Preserving Updates
https://arxiv.org/html/2610.15709v1
§3.2: “we correct a reversal only when |d|>ε_B Δ_t.” Selective, deterministic directional correction. §2.3 finds 68–96% of nonzero updates lost at four bits.

November 2026 — LoReS
https://arxiv.org/html/2611.01864v1
§5: “we use decay-based precision allocation to assign fewer bits to quickly decaying heads or channels.” Retention determines width. SR applies across entries.

September 2026 — Low-Discrepancy Dither
https://arxiv.org/html/2609.39185v1
Table 2 discussion: “the Weyl dither lowers per-step KL relative to sr by 29–37% at FP8 and INT4”. Deterministic thresholds vary with time.

November 2026 — Joint KV-Cache and Recurrent-State Quantization
https://arxiv.org/html/2611.38968v1
§7.3: “Stochastic rounding is the worst option of all”. Four-bit excess loss rises from 1.105 to 5.248 nats. Global SR can be harmful.

Need and comparison

Serving operators encounter premature budget exhaustion. Compare directly against stalls-only SR, ordinary SR, nearest, Weyl and directional rounding with identical widths, queues and peak bytes. Ablate retention and residual selection separately. Selecting entries alone saves no stored bits.

Settings

Weights — GGA uses BF16. W4 interaction unknown.
Items — Cannot Forget uses 153 held-out problems ×8. Selection effect unknown.
Sampling, inherited — GGA matches 1/.95/20. Engine settings unverified.
Cap and metric — Cannot Forget §4.3 recovers roughly half the accuracy loss doubling 32K to 64K.
Exact window — KIVI Table 5, 32 versus 128 gives 20.62 versus 20.77 GSM8K.
KV groups — 32 versus 128 gives 20.77 versus 17.29.
https://arxiv.org/html/2402.02750v1
State — GGA four-bit PW8 raises 9B AIME 66→84%.
https://arxiv.org/html/2610.39931v1
Inherited clip .5 and lambda .05 — independent effects unknown.
Forgetting — κ=2 shortens held-out thinking 11.7–18.6%.
https://arxiv.org/html/2611.40077v1
PM-KVQ — restore sensitivity and optimization. Published menus {4,8} or {2,4}. Port loss unknown.
https://arxiv.org/html/2505.18610v1
GGA — uniform two-bit removes allocation choice.
Joint grid — feedback raises KV4/S6 GSM8K 10→55.5%, costing 16 extra bits per active state entry.

IDs († supplied listing only; all five closest texts opened)

2612.29580 | part | SR on every stalled entry.
2610.15709 | part | thresholded deterministic reversal repair.
2611.01864 | part | retention selects precision.
2609.39185 | part | time-dependent rounding threshold.
2611.38968 | part | global SR and residual feedback.
2611.12127 | part | SR across BF16 state.
2609.30950 | part | decay-weighted bit allocation.
2609.38166 | part | postpones rounding.
2610.39931 | part | head allocation and delayed writes.
2611.40077 | part | changes retention directly.
2505.18610 | different | KV precision scheduling.
2402.02750 | different | KV grouping and windows.
2608.27513† | part | decay selects widths.
2609.38169† | part | lifetime selects widths.
2610.15139† | part | scale feedback changes write-back.
NeurIPS2026-LCFM-173810† | part | same scale feedback study.
NeurIPS2026:173810† | part | same scale feedback study.
2609.04490† | part | recurrent error feedback.
2610.29545† | part | periodic rounding.
2606.15007† | part | FP16 stochastic storage.
2603.06060† | part | random-bit precision.
1901.06588† | part | lost small accumulations.
2608.30386† | different | decay selects checkpoint compression.
2610.39418† | different | rotates state coordinates.
2612.02307† | different | adaptive projection residual.
2611.36893† | different | compresses checkpoint changes.
2611.07552† | different | fixed state projection.
2612.28739† | different | low-rank state representation.
2610.18139† | different | model quantization feedback.
sglang#51531† | part | BF16 serving failure.
```