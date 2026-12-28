```
VERDICT: GO
What is still open: choosing each head's queue length K together with its bit width under one byte cap, and lowering either of them during generation, has not been done anywhere I could find. The closest paper names it as future work. It also shows the queue/bit trade is worth +0.4 to +3.3 macro points at about equal bytes, but with one global K=8. The gain from choosing per head and the cost of lowering at run time are unmeasured, so those are the first measurements to make.

Closest works
- arXiv:2610.39931, GGA+PW (Oct 2026, full text opened). It shares the codec (per-head low-bit codes plus a queue of FP8 write pairs) and the bit allocation under a model-wide budget. It differs in the steps that choose K and lower K or bits:
  - App. B.5: "both the window length and the bit width of every head are frozen".
  - §5.1: the queue is "PW-S8", one m=8 shared by all heads, costing 1.03 bit/value.
  - §6 plans to "further investigate joint optimization of window maintenance and global precision allocation". It also says window-length experiments are incomplete.
  - §5.3: @44+PW-S8 beats @55 by +2.61 (4B GGA) and +0.41 (9B GGA) at 5.78 vs 5.68 bit/value.
- arXiv:2609.38166, LeapQuant (Sep 2026, full text). It shares a high-precision buffer of recent updates. It differs in using one global p and no allocation. §4.1: "we use a window of p=16 tokens". Table 3 (9B) gives AIME 86.2 at p=4 and 87.9 at p=16, flat at p=32. So buffer length matters, but only as a global setting.
- arXiv:2608.27513, DAMP (Aug 2026, full text). It shares mixed precision under a storage budget. It differs in having no queue and being static: "calibrated once and reused throughout inference".
- arXiv:2603.08727 ARKV and arXiv:2612.18060 Downshift (both from file notes only). They share lowering precision at run time under a cap, but for attention KV only, not recurrent state.

Ids from the files
- 2610.39931: part (choice of K per head, runtime lowering)
- 2609.38166: part (global p, no allocation)
- 2610.29545 PACE: part (buffered periodic rounding, fixed, listing only)
- 2611.38968: part (uniform widths, KV/state split)
- 2610.15139 / NeurIPS-173810: part (per-layer learned allocation collapses onto the first layers)
- 2612.07603: different (FP32 running slot)
- 2611.07552 SPARE: part (per-head rank allocation, static)
- 2612.28739 FastRebase: part (per-head rank, 4 recent associations fixed)
- 2603.08727 ARKV: part (runtime demotion, KV only)
- 2612.18060 Downshift: part (runtime reclaim, KV only)
- 2609.07966 MetaKV: different (configuration picked once at admission)
- 2610.15709 BDR+LRB: different (rounding plus low-rank bypass)
- 2612.02307: part (adaptive residual, abstract only)
- 2608.27513 DAMP: part (static, no queue)
- All other near.md ids: different (KV eviction or precision, weights, mechanism studies)

Is the need real
Yes. The 4B/9B Qwen3.5 GDN papers trade queue bytes against bit bytes under a fixed cap, and GGA+PW names joint allocation as its own next step. Today people run GGA bit allocation plus one global PW-S8 queue, with everything frozen during generation.

Baseline a plan must beat
GGA+PW-S8 at equal packed bytes, plus "spend the queue bytes on bits" (@55, the same paper's control). For the runtime-lowering part, add a uniform or global lowering rule as the comparator.

Settings: question.md has no Settings line.

Caveats
- Seen only in listings or abstracts: PACE, ARKV, Downshift, 2612.02307 (its PDF would not decode), 2609.30950.
- The last ~21K characters of the GGA+PW HTML (the appendix tables) were not read.
- Two web searches found no work that sets K per head or lowers state precision during decoding. Sources: arxiv.org/html/2610.39931, arxiv.org/html/2609.38166, arxiv.org/html/2608.27513v1, arxiv.org/abs/2612.02307, arxiv.org/abs/2609.30950.
```
