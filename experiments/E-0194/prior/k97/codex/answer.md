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