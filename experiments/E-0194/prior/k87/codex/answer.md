```text
VERDICT: GO
Whether sacrificing recurrent rows after precision cuts run out buys more naturally completed correct answers than pruning earlier or evicting attention entries remains unresolved. Size unknown.

Steps
1. Observe whether the next KV block fits the shared runtime budget.
2. Follow the existing precision reductions until none can accommodate it.
3. Rank recurrent key rows by their effect on subsequent prediction loss.
4. Remove enough low-impact rows to continue decoding. Repeat under pressure.

Closest full texts

[PM-KVQ](https://arxiv.org/pdf/2505.18610), July 2026 revision, p.4. “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens”. Establishes steps 1–2 for KV, ending at two bits.

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, p.3. “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.” §4.5 selects a split at specified length from a measured grid.

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, §4.2.1. “GGA uses gradients of the language-model loss to construct candidate quantization risks and allocates bit widths across the entire model.” Future writeback sensitivity is established. The integer menu bottoms at two bits.

[On State Reduction](https://arxiv.org/pdf/2602.04852), September 2026 revision, p.6. “We quantify the importance of the j-th key dimension using the first-order Taylor expansion of the loss on a calibration set”. Establishes loss-ranked structural removal, with uniform head capacities.

[Corrected Fisher](https://arxiv.org/pdf/2612.12939), December 2026, p.6. “all channels retained under a smaller budget are also retained under a larger budget.” Its nested ranking already supports successive cuts. Table 3, Qwen3.5-2B at 50% retention, reports RULER16K 67.56 versus Fisher 63.32 and dense 85.97. These are fixed-mask retrieval results.

Need and decisive comparison

Hybrid serving has a real allocation problem. Joint quantization Table 1 reports Qwen3.5-4B GSM8K 55.5% at 32% nominal memory with feedback versus 60% dense. This does not measure the proposed gain.

The strongest comparator combines the same precision schedule and PW with Corrected Fisher’s nested masks. Compare delayed removal against upfront removal at identical final capacity, and against continuing through KV eviction. Measure actual peak bytes including repacking and queues, trigger frequency, additional tokens and paired natural-end accuracy on fresh items. The timing decision is the defensible contribution.

IDs († supplied listing only; all five selected PDFs opened)

arXiv:2505.18610v2 | part | 1–2 progressive KV cuts
arXiv:2505.18610 | part | 1–2 earlier version
arXiv:2611.38968 | part | 1 shared budget, fixed split
arXiv:2610.39931 | part | 3 future gradients, head precision
arXiv:2602.04852 | part | 3–4 calibrated key pruning
arXiv:2612.12939 | part | 3–4 nested loss-ranked pruning, fixed deployment
arXiv:2611.07552 † | part | 4 projected key ranks
arXiv:2612.28739 † | part | 4 online basis changes, calibrated ranks
arXiv:2602.02195 † | part | 4 rank-based head removal
arXiv:2610.36617 † | part | 4 spectral state allocation
arXiv:2611.14246 † | part | 4 online state factorization
arXiv:2612.02307 † | part | 4 value-basis compression
arXiv:2608.27513 † | part | 3 decay-ranked state channels
arXiv:2609.38169 † | part | 3 propagated readout error
arXiv:2609.30950 † | part | 3 Gramian-weighted state error
arXiv:2608.30386 † | different | checkpoint compression
arXiv:2609.33051 † | different | retains full write state
arXiv:2612.07603 † | different | compresses resting states
arXiv:2612.18060 † | part | 1–2 pressure-triggered KV reclamation
arXiv:2603.08727 † | part | 1–2,4 KV demotion and eviction
arXiv:2611.29497 † | part | 1,4 competing KV actions
arXiv:2605.08317 † | part | 2,4 joint KV deletion and precision
2026.findings-acl.201 † | part | 2,4 offline KV allocation
ACL:2026.findings-acl.201 † | part | same HqeKV record
acl:2026.findings-acl.201 † | part | same HqeKV record
arXiv:2610.05685 † | part | 2,4 KV precision versus count
arXiv:2608.05326 † | part | 4 recoverable KV eviction
arXiv:2610.03007 † | part | 3 future KV deletion cost
arXiv:2610.14754v2 † | different | recurrence scores KV victims
arXiv:2610.14754 † | different | same GateSight record
arXiv:2609.27470 † | different | recurrence guides video KV eviction
arXiv:2609.02029 † | different | KV residency only
arXiv:2610.18642 † | part | 2 gradient-based KV allocation
arXiv:2609.24298 † | part | 2,4 KV bit-rank allocation
arXiv:2407.21018 † | different | attention key channels
arXiv:2508.15212 † | different | recoverable attention sparsity
arXiv:2612.17776 † | different | prefix reuse scheduling
arXiv:2611.26153 † | different | migration scheduling
```