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
