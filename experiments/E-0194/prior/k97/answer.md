# Codex: GO
```text
VERDICT: GO — Whether dynamically trading buffered writes against recurrent-state and KV precision improves naturally completed correct answers at equal peak memory remains unmeasured, size unknown.

The proposed decision
1. Estimate each head’s future log-probability damage for each matrix width and write-buffer length, and separately for K and V widths.
2. Retain the lower convex hull of damage against bytes.
3. As generation consumes memory, take the cheapest available downgrade per byte across all three resources.

Closest published work

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, §4.1. “GGA determines head bit widths and FP16 pivots offline; PW maintains recent branches online”. Table 7 already compares spending on precision versus writes. On 4B, 5.678 bits/value scores 67.23 versus 69.83 at 5.784 with PW-S8. Its sliding window merges individual writes, unlike periodic flushing.

[PACE](https://arxiv.org/pdf/2610.29545), October 2026, Figure 4. “Each line is one width, with dP = 1, 8, 32 from left to right”. This already studies the proposed format pair and charges buffer storage. §5.3 assigns head widths once per checkpoint. No joint online allocation.

[Joint KV and state quantization](https://arxiv.org/pdf/2611.38968), November 2026, §2. “use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.” Establishes the shared budget and length-dependent frontier.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), July 2026 revision, §3.1. “progressively reducing the bit-width of the existing KV Cache.” Allocates transformer blocks, excluding recurrent memory.

[MultiAlloc](https://arxiv.org/pdf/2610.18642), October 2026, §1. “All allocation decisions are derived offline”. Jointly budgets layer precision and token protection. Table 1 gives 46.35 versus PM-KVQ’s 44.95 at 423 MB.

File IDs — five works above checked in full text, remaining entries assessed from supplied listings.

arXiv:2610.39931 | part | future gradients, head widths and fixed write window
arXiv:2610.29545 | part | width-period frontier and static head allocation
arXiv:2611.38968 | part | joint memory split at specified lengths
arXiv:2505.18610v2 | part | progressive block downgrades
arXiv:2505.18610 | part | original progressive KV method
arXiv:2610.18642 | part | static shared KV budget
arXiv:2610.15709 | part | periodically merged write bypass
arXiv:2609.38169 | part | propagated state error
arXiv:2609.30950 | part | future readout distortion
arXiv:2608.27513 | part | decay-based state precision
arXiv:2612.29580 | part | protects selected recurrent heads
arXiv:2612.28739 | part | head rank and periodic rebasing
arXiv:2611.07552 | different | projected state representation
arXiv:2611.14246 | different | adaptive state rank
arXiv:2610.36617 | part | spectral state rank allocation
arXiv:2605.06675 | part | rate-distortion KV allocation
arXiv:2605.08317 | part | eviction and precision share a budget
arXiv:2608.23599 | part | irreversible page demotion
arXiv:2611.29497 | part | competing online KV actions
arXiv:2603.08727 | part | online precision demotion and eviction
arXiv:2612.18060 | part | dynamic physical KV reclamation
arXiv:2612.14202 | part | serving mixed KV policies
arXiv:2609.02029 | part | hybrid head residency
arXiv:2609.07966 | part | prompt-specific constrained compression
arXiv:2610.25431 | part | decoder-layer cache allocation
arXiv:2609.24298 | part | joint KV bit and rank choices
arXiv:2502.04420 | part | separate layer K/V widths
arXiv:2506.08018 | part | gradient-guided KV allocation
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2610.05685 | part | precision versus retention
arXiv:2612.21564 | part | residual codec bit allocation
arXiv:2606.24033 | part | key distortion allocation
arXiv:2612.22714 | part | query-weighted historical precision
arXiv:2512.19206 | part | query-aware mixed KV widths
arXiv:2610.19605 | part | mixed key precision
OpenReview:Ha1JYBbjAn | part | head-specific K/V sensitivity
OpenReview:yjr2jX41qO | part | channel precision protection
2026.findings-acl.201 | part | eviction and quantization
ACL:2026.findings-acl.201 | part | same HqeKV publication
acl:2026.findings-acl.201 | part | same HqeKV publication
arXiv:2610.41508 | different | prefix checkpoints and eviction
arXiv:2612.17776 | different | hybrid serving cache placement
arXiv:2611.26153 | different | migration and checkpoint scheduling
arXiv:2612.07603 | different | resting versus running state
arXiv:2610.14754v2 | different | recurrent signals guide KV eviction
arXiv:2609.27470 | different | state-guided video eviction
OpenReview:b47jrUdTcU | different | recurrent updates guide KV retention
arXiv:2611.35589 | part | Fisher-weighted allocation
arXiv:2609.25916 | part | discrete distortion optimization
arXiv:2605.18475 | part | global precision budget
arXiv:2607.17568 | part | Fisher interactions across removals
arXiv:2611.40077 | different | changes forgetting directly
arXiv:2402.02750 | different | underlying KV codec

Need and strongest comparison

Hybrid serving teams must accommodate growing KV alongside fixed recurrent storage. Compare against a tuned static joint split using PACE periods, GGA head costs and progressive KV, plus the identical allocator with fixed periods. Measure packed peak memory and paired completion accuracy first.

Settings

Weights — PM-KVQ §4.1 uses BF16. W4 interaction unknown.
Items — Joint Appendix B uses 200 GSM8K problems, seed 0. Selection effect unknown.
Sampling, inherited — Joint matches 1/.95/20. PM-KVQ uses .6/.95. Engine unverified.
Cap — Joint Figure 4 excludes feedback storage. Peak difference unknown.
Exact window — PM-KVQ §4.1 retains first and recent 128 tokens in INT16. Effect unknown.
KV — PM-KVQ uses asymmetric groups of 128. Random-sign effect unknown.
State — PACE Appendix A, 4B INT4, periods 1→8 raise mean 76.7→84.1 at 4.60→5.28 bits/value.
Inherited correction — clip .5 and lambda .05 unverified.
Forgetting — 2611.40077 listing reports doubled decay shortens reasoning 11.7–18.6%.
N — published 16→8→4→2. Port effect unknown.
G — Table 7 shows +2.60 points with PW.
S — Joint §6.6 feedback raises KV4/S6 GSM8K .100→.555, costing 16 extra state bits/value.
Metric — PACE uses greedy capped extraction. Natural-end effect unknown.
```

# Claude: GO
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

