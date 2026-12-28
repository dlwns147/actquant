```
VERDICT: GO
Remaining open decision: nobody has measured whether ranking units by price × the error build-up still to
come in the tokens left (state) and price × tokens left (KV), under one shared cap, beats the best static
joint plan. Size unknown. The first measurement is X vs G/S/N at the same cap on the locked items.

Closest works (full text opened unless marked)
- arXiv:2611.38968 (2026-11). §4.5: the optimum comes from "reading off the Pareto frontier ... rather than
  by solving"; §2: "uniform group quantization within each memory"; §6.3 states as a manual rule "the state
  should be the last memory to lose bits at long context, and the KV cache the first". Shares the joint
  KV+state memory. Differs at steps 1–2: one width per memory, static, no per-unit online choice.
- PM-KVQ arXiv:2505.18610v2 (ICLR 2026). §3.1: "Once the memory budget is fully utilized, we apply a
  bit-width shrinking strategy". Fixed 16>8>4>2 schedule per block. Eq.5 gradient sensitivity and an
  integer program sized "based on the maximum context length". Shares demotion at the cap. Differs: KV only,
  whole blocks, no use of the tokens left.
- GGA+PW arXiv:2610.39931 (2026-10). Eq.8 adjoint cost per layer/head. Offline DP on average bits; App.B.5
  storage "excludes ... full-attention KV caches". No dependence on decode length. Differs: state only,
  static, no horizon.
- STEPQuant arXiv:2609.38169 (2026-09, found on the web). Eq.7 lifetime weight L_u=Σ_{j<H} exp(2jℓ_u), the
  nearest form of "the share of build-up still to come". But H is a fixed constant, allocation is "determined
  during offline calibration", and the KV cache is not in the budget.

Ids on file
2611.38968 part (no per-unit online rule) | 2505.18610v2 part (cap-triggered, no horizon, no state) |
2610.39931 part (static, state only) | 2603.08727 ARKV part (online demotion under a cap, by token
importance, no state) | 2611.29497 Gossamer part (utility per action under a cap, no state, no horizon) |
2605.08317 RDKV different (static rate-distortion, KV only) | 2609.07966 MetaKV different (picked once at
admission) | 2607.05316 part (remaining length can be predicted; not used for memory plans) | 2610.15139
different (per layer, no allocation) | 2612.29580, 2611.12127 different (16-bit SR/FP32) | 2611.40077
different (forgetting) | 2510.10964, 2512.01953 different (static grids, dense models) | 2609.24298,
2502.04420, 2610.25431, 2611.35589 different (static KV/weight allocators) | 2609.02029 different
(residency, state native) | chao-dyn/9606014 part (finite-size error growth saturating with scale; no
allocation) | 1901.06588 different (swamping of accumulators)

Need: real. Hybrid serving today uses a static state width plus a uniform KV width (2611.38968's grid, GGA
DP beside 2-bit KV) or PM-KVQ progressive KV. The 2611.38968 rule is written but untested.

Strongest baseline: GGA+PW state DP plus best uniform KV at the same cap (arm G), and 2611.38968's
least-loss grid point (arm S). Arm N (PM-KVQ) is secondary.

Settings that published work sets otherwise
- Exact tokens: PM-KVQ keeps the first and last 128 tokens in INT16 (§4.1.2); ours drops the sink (told).
- PM-KVQ widths 16/8/4/2 (ours 4/3/2, from the user).
- GGA: 32 FP16 pivot heads; STEPQuant: pivots on 1.39% of heads give +6.7 pts at 4 bit (§5.3). Pivots are
  absent from the arms as written. Check they are in G.
- Error feedback: 8-bit state GSM8K .345→.600 (2611.38968 §6.6). Left out of S; the cost is told.
- GGA PW m=8: inherited. Clip/lambda: inherited, OPEN.
Others (AWQ W4, KIVI g128, the cap ratio, the metric) are not contradicted by what I opened.
Sampling: OPEN until read off the code.

Marks: the 2611.38968 PDF would not parse; the HTML opened. STEPQuant was read only to 100k characters, so
App. C.2 (its error-growth measurement) was not seen. GGA was read to 100k characters. ARKV, Gossamer and
RDKV were seen only in file notes and listings.
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968), [PM-KVQ](https://arxiv.org/html/2505.18610v2), [GGA+PW](https://arxiv.org/html/2610.39931), [STEPQuant](https://arxiv.org/html/2609.38169), [RDKV](https://arxiv.org/html/2605.08317), [ARKV](https://arxiv.org/pdf/2603.08727v1), [ReCo](https://arxiv.org/html/2608.04771)
