```
VERDICT: GO
Remaining decision: whether a per-head write-queue length, lowered during generation and priced against state bits and KV bits at one cap, beats today's practice: PM-KVQ for the KV with a static GGA+PW state at a fixed queue of 8. Nobody has measured this, so the size is unknown and it is the first measurement. The only related number is GGA §5.3: a fixed queue of 8 gains 0.4–3.3 points over @55 for about 0.1 more bit per value. The queue length was never swept.

Closest works
- GGA+PW, arXiv 2610.39931 (2026-10), HTML, read the first 100k characters (the PDF would not open). App. B.5: "both the window length and the bit width of every head are frozen". The KV cache is excluded from the budget. §6: "Systematic experiments on … window length … remain incomplete". Shared: per-head squared-gradient cost, a DP over bits, the queue charged as bytes. Differs at: the queue as a variable, the online timing, the KV competing in one queue.
- PM-KVQ, arXiv 2505.18610v2 (rev. 2026-07), §3.1: "Once the memory budget is fully utilized" it shrinks bits 16→8→4→2 per block. §3.2: an integer program over gradient-weighted sensitivity. Shared: lowering bits as memory fills. Differs at: KV only, whole blocks, no state.
- Joint KV/state, arXiv 2611.38968 (2026-11), §2: "uniform group quantization within each memory". §7.1: the two memories "can be allocated almost independently". There is no dynamic precision. Shared: one budget across both memories. Differs at: uniform, static, no queue.
- LeapQuant, arXiv 2609.38166 (2026-09), §4.1: "window of p=16" is fixed. Table 3: p 4→16 gives AIME 86.2→87.9 at 8 bit. Its window length is never traded against bits.
- Geodesia-KV, arXiv 2608.23599 (2026-08), §3.3: a Lagrange price and one-way demotion during decode. KV pages only.
- STEPQuant, arXiv 2609.38169 (seen on the web only, not on file), §3.2: offline lifetime-weighted head bits, "fixed across requests".

Ids from the files
2610.39931 part (online/queue/KV) | 2505.18610 (both versions on file) part (state, head unit) | 2611.38968 part (static uniform) | 2609.38166 part (fixed p) | 2610.29545 PACE part, listing only | 2608.23599 part (KV only) | 2603.08727 ARKV part (KV demotion only) | 2612.18060 Downshift part (KV only) | 2611.29497 Gossamer part (KV actions) | 2609.07966 MetaKV part (chosen once, at admission) | 2607.16184 PagedWeight part (weights vs KV) | 2609.02029 HeadWiseKV part (state left native) | 2512.01953 KV Pareto part (static) | 2609.24298 KV-COBRA part (offline KV) | OpenReview:Ha1JYBbjAn part (static KV per head) | 2611.35589, 2609.25916, 2611.37751 different (weights) | github:tomalmog/carrykernel different (state codec only: residual, scaling) | 2611.40077 different (a setting) | all others different (no allocation decision).

Is the need real
Yes. 2611.38968 shows the memory dominance swaps near 768 tokens on the 4B model. vLLM sizes the state pool separately by a ratio. Practitioners today pick a static split, or PM-KVQ for the KV with fixed state bits.

Baseline a plan must beat
GGA+PW (DP, queue of 8) plus PM-KVQ-style KV lowering at the same cap. For the price step, also beat a Geodesia-style Lagrange split.

Settings
- PW queue 8 (inherited from GGA+PW). Published work fixes 8 (GGA) or 16 (LeapQuant). LeapQuant shows p matters: +1.7 AIME going 4→16, saturating at 32.
- Error feedback left out of arm S. 2611.38968 shows it matters: 4-bit state GSM8K .045→.345, 8-bit .345→.600. Its grid was measured without PW.
- PM-KVQ widths 4>3>2 (inherited from the user). The paper uses 16>8>4>2 and keeps the first tokens exact. The learned K scaling is left out (its size was not isolated in what I read).
- Added forgetting κ=2 (2611.40077, from the file note only): doubling the decay cut length 11.7–18.6% and raised 2B MATH-Dev accuracy 66.5→76.0.
- Clip .5 / λ .05 (inherited, OPEN): no published value found.
- Others (W4 AWQ, KIVI groups of 128, signs, sampling, cap ledger, natural-end metric): no published work sets them otherwise.

Seen only in a listing: Trans-KV 2612.16389, RAPID 2612.32443, COMIXKV 2611.10096, DAMP 2608.27513, the MLA adaptive-precision repo. Read only partly: GGA and STEPQuant (first 100k characters of each).
```

Sources:
- [arXiv 2610.39931 (GGA+PW)](https://arxiv.org/html/2610.39931v1)
- [arXiv 2505.18610v2 (PM-KVQ)](https://arxiv.org/html/2505.18610v2)
- [arXiv 2611.38968 (joint KV/state)](https://arxiv.org/html/2611.38968v1)
- [arXiv 2609.38166 (LeapQuant)](https://arxiv.org/html/2609.38166)
- [arXiv 2608.23599 (Geodesia-KV)](https://arxiv.org/html/2608.23599)
- [arXiv 2609.38169 (STEPQuant)](https://arxiv.org/html/2609.38169)
- [Trans-KV](https://arxiv.org/pdf/2612.16389), [RAPID](https://arxiv.org/html/2612.32443), [COMIXKV](https://arxiv.org/pdf/2611.10096), [DAMP](https://arxiv.org/pdf/2608.27513), [MLA adaptive precision](https://github.com/Flowming-ai/mla-adaptive-precision): seen only in search listings
- [vLLM Mamba pool note](https://tensormesh.ai/learn/mamba-kv-cache/)
