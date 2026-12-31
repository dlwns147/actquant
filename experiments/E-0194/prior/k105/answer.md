# Codex: GO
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

# Claude: GO
```
VERDICT: GO — the core is published at bf16: 2612.29580 App. E uses stochastic rounding only where nearest rounding would leave the stored value unchanged, and this matches fp32. A retention gate was also tried and failed (2609.39185 App. D). What remains open: whether stall-gated rounding beats both full SR and nearest rounding at 2–8 bit with the FP8 write queue (PW), at the same bytes. Size unknown; nobody measured it, so that is the first measurement.

Closest works
- Cannot Forget, Cannot Stop, https://arxiv.org/html/2612.29580 (Dec 2026). App. E: "rounds every entry to nearest except stalled entries". On Qwen3.5-9B "the stalls-only arm itself matches fp32 on both models". Its decay-only skip gives "0.99 of the full skip". Shares: the unchanged-code test and the role of retention. Differs: bf16 state only, no 2–8 bit width, no KV.
- Low-Discrepancy Dither, https://arxiv.org/html/2609.39185 (Sep 2026). App. D: "rtn for entries with time constant below τ∗ and the Weyl dither otherwise", "better in 0 of 15" cells. App. C "Gated" rule (by magnitude) loses to plain nearest rounding in 4/4 Granite cells. Shares: a per-entry choice of rounding rule by retention. Differs: no residual or unchanged-code gate.
- Quantizing Recurrent LMs Is Easier, https://arxiv.org/html/2611.01864 (Nov 2026). §4.3: "SR can introduce larger fresh rounding errors than RTN". INT6 Mamba-2 is worse with SR (0.0352 vs 0.0270). Shares: why stochastic rounding works. Differs: rounds the whole state one way; no gate.
- BDR, arXiv 2610.15709 (abstract only): "rounds reversed elements toward their updates". It gates on reversal, not on a stall.

Ids
- 2612.29580 same (bf16 step)
- 2609.39185 part (retention gate)
- 2611.01864 part (whole-state SR)
- 2611.12127 part (same-width SR restores bf16)
- 2606.15007 Nemotron 3 part (fp16 SR; search snippet only)
- StateQuant part (offers nearest, SR and BDR; no gate)
- 2610.15709 part (gate by reversal)
- 2603.06060 different (summation theory)
- 2608.27513 DAMP, 2610.39931 GGA+PW, 2611.38968 different (they allocate width, not the rounding rule)
- all others different

Is the need real: yes. Low-bit state stalls forgetting and lengthens traces (2612.29580, 2611.12127). Today people use full stochastic rounding, Nemotron's fp16+SR, or fp32 for the slowest heads. The gate only pays if full SR's fresh noise hurts at low width. The evidence on that is mixed: on Granite, plain nearest rounding beats SR (KL 7.98 vs 24.7 ×10⁻³ at INT8), while on Qwen SR wins.

Strongest baseline to compare with: full-state stochastic rounding on the same codec with PW, plus 2612.29580's stalls-only arm ported to the INT grid. Also report nearest rounding.

Settings
- State codec: FP8 + PW in every arm. Published stall results are bf16 without a write queue. PW may absorb some stalls, so the effect could come out otherwise (inherited).
- Weights at W4: all the rounding papers use BF16 weights; effect unknown (inherited).
- Sampling: the model card's 1/.95/20 matches 2612.29580; inherited, OPEN until the engine code is read.
- Metric: 2612.29580 counts budget hits at a 32K budget. Your capped natural-end metric may weigh stalls differently (inherited).
- Others (items, cap, exact window, KV code, PM-KVQ, S arm): no published work sets them otherwise for this question.

Opened in full text: 2612.29580 and 2609.39185 (both parts), 2611.01864 HTML (first 100K characters only; App. G Table 20 not reached).
Seen only partly: StateQuant docs (methods page only); 2610.15709 (abstract only).
Did not open: the 2611.01864 PDF (unreadable).
```

Sources:
- https://arxiv.org/html/2612.29580
- https://arxiv.org/html/2609.39185
- https://arxiv.org/html/2611.01864
- https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md
- https://arxiv.org/abs/2610.15709

