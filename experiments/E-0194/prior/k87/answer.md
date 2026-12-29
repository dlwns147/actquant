# Codex: GO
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

# Claude: GO
```
VERDICT: GO. Nobody has published a runtime cascade under one hybrid memory cap: precision cuts first, then recurrent-state key rows dropped by measured effect. The step it would buy (items that end correctly instead of hitting the cap) has not been measured, so size unknown and that is the first measurement. The one measured price of dropping rows is large: 50 % key channels kept on the GDN layers of Qwen3.5-2B takes RULER16K from 85.97 to 67.56 (2612.12939 Table 3).

Closest works (full text opened unless marked):
- arXiv:2612.12939 (2026-12), §3.2 Eq. 6: "Structured pruning removes channels along the shared query–key dimension". The score is the summed squared mask gradient of next-token loss. Shares the row unit and the ranking by measured effect. Differs at the trigger: one offline cut, no KV, no cap, no long generation. PDF would not open; HTML did.
- arXiv:2611.07552 SPARE (2026-11), §3: "projection bases and rank allocations are determined through offline calibration and remain fixed during inference". Table 1: SPARE-H 61.55 vs native-channel DRRQR 45.71 at the same 12.656 MiB. Shares per-head state budget. Differs: projected basis, static, no KV, 48-token answers.
- arXiv:2602.04852 (2026-02), Table 2: at 50 % key channels before recovery fine-tuning, GDN-1.3B Grad scores 17.4 Wikitext vs 26.5 for L1. A gradient ranking is the strong row criterion. Pure GDN, no cap.
- arXiv:2603.08727 ARKV (2026-03), §IV-F: tokens are ranked once into BF16 / FP8 / "Evict remaining tokens". This is a one-shot partition, not demote-then-evict. Dense models only, no state.

Ids from the files:
2612.12939 part (static trigger) | 2611.07552 part (static, basis) | 2602.02195 part (whole heads) | 2612.28739 part (online rank by energy, not effect) | 2611.14246 part (SVD, FP32; notes only) | 2608.30386 part (checkpoints, decay heuristic; notes only) | 2610.36617 part (Mamba-2 basis) | 2612.02307 part (value basis) | 2612.12939-adjacent 2610.39931 GGA part (same gradient-cost idea, widths not rows) | 2611.38968 part (uniform widths) | 2505.18610 PM-KVQ part (the schedule itself, no state) | 2603.08727 part (no cascade, no state) | 2605.08317 part (KV-only joint evict+quant) | 2612.18060 part (runtime KV reclaim, no state) | 2510.10964 part (evict vs quant flips at size) | NeurIPS2026-LCFM-173810 part ("worth no more than dropping the state" at 32K) | 2609.02029, 2610.14754, 2611.40486 different (KV tokens/heads).

Is the need real? Yes. Anyone serving a hybrid at a hard cap with long outputs meets it. Today they either take a fixed lower state width (GGA+PW 2 bit) or pick an offline per-head rank (SPARE-H, Corrected Fisher). After that the run cuts off, and in your metric a cut-off counts as wrong.

Strongest comparison: at the cap where the PM-KVQ schedule stalls, (a) a GGA+PW state width step down and (b) a static Corrected-Fisher or SPARE-H cut set at the same bytes. The cascade must beat both, not only the no-drop arm.

Settings published work sets otherwise or shows to matter:
- Ranking horizon: Fisher from a 2K window undervalues long-memory heads (RULER16K 63.32 vs 67.56 corrected vs 66.98 from a 32K window; 2612.12939). Your "later token" horizon must be stated.
- Row basis: projected beats native channels by 15.8 points (SPARE Table 1). Dropping native rows is the weaker choice. Key-side rotation is an exact GDN invariance (2610.39418, notes only).
- Error feedback (S arm): raises 4-bit state accuracy from .045 to .345 (2611.38968). Leaving it out is the inherited choice.
- Exact first token: PM-KVQ keeps it. Your 128-token window differs (inherited).
- Cap by ledger, not peak: prefill chunking moved peak by 23 % at 128K (2512.01953 / eacl-industry.9). The peak is still owed.
- Sampling: OPEN (inherited, unread).
- Others (W4 AWQ, KIVI Hadamard code, PW queue 8, item selection, metric): no published work sets them otherwise.

Seen only in listings or notes: DASC, FastRebase, SinkState, LinQuant, LCFM-173810.
```

Sources:
- [arXiv:2612.12939](https://arxiv.org/html/2612.12939)
- [arXiv:2611.07552 SPARE](https://arxiv.org/html/2611.07552)
- [arXiv:2602.04852](https://arxiv.org/html/2602.04852v1)
- [arXiv:2603.08727 ARKV](https://arxiv.org/html/2603.08727)
- [arXiv:2602.02195](https://arxiv.org/abs/2602.02195)
- [arXiv:2608.30386 DASC](https://arxiv.org/pdf/2608.30386)
- [arXiv:2612.28739 FastRebase](https://arxiv.org/pdf/2612.28739)
- [arXiv:2611.38968](https://arxiv.org/pdf/2611.38968)

