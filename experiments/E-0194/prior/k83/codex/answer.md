```text
VERDICT: GO
Whether spending the next byte on recurrent rank, recurrent precision or KV precision improves naturally completed correct answers over the best separate allocation remains unmeasured. Size unknown. Measure that difference first at matched peak memory.

THE DECISION
1. Calibrate a fixed key-side subspace for each recurrent head.
2. Measure output damage for alternative ranks and widths, including KV widths.
3. Divide incremental damage by actual bytes released.
4. At memory pressure, execute the cheapest eligible reduction across both memories and update the available choices.

CLOSEST FULL TEXTS

SPARE, Nov 2026, §§3.1–3.2, Table 1
https://arxiv.org/html/2611.07552v3
“The resulting bases remain fixed throughout inference, avoiding online matrix decomposition.”
Already implements step 1 and heterogeneous ranks. OLMo Hybrid 7B scores 61.55 versus 60.02 uniform at 12.656 MiB. Spectral allocation fixes ranks offline.

KV-COBRA, Sep 2026, §§3.2–3.3, Appendix C
https://arxiv.org/html/2609.24298v1
“marginal distortions equalize at the optimum.”
Already combines rank and precision per head with global redistribution. Its distortion model concerns attention caches. The allocation principle itself is established.

GGA+PW, Oct 2026, §4.2, Appendix B
https://arxiv.org/html/2610.39931v1
“Both stages are solved by global dynamic programming”
Allocates recurrent head precision using writeback gradients. Table 1 gives 69.83 versus STEP+PW 63.67 on 4B at nominal four bits. Neither rank nor KV competes.

PM-KVQ, May 2025, §§3.1–3.2
https://arxiv.org/html/2505.18610v2
“we progressively shrink the bit-width of KV Cache to fully utilize the memory budget.”
Figure 1 establishes step 4’s trigger. Integer programming assigns KV block widths alone.

Joint KV-Cache and Recurrent-State Quantization, Nov 2026, §§2, 6.3–6.6
https://arxiv.org/html/2611.38968v1
“We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Directly answers the coarse split through a measured grid. Qwen3.5-4B GSM8K falls from 60.0% to 34.5% with eight-bit state despite only 0.004 extra NLL. This establishes the risk of optimizing the wrong observable.

NEED AND COMPARISON

Hybrid serving operators must accommodate growing attention history alongside repeatedly rewritten state. Existing work supplies separate practical solutions. Compare against an optimized joint split using GGA+PW, PM-KVQ and SPARE ranks, plus offline joint dynamic programming over the identical measured candidate menu. Isolate the benefit of online decisions. Charge projections, metadata, write buffers and conversion peaks. Include fresh prompts where the original fails to finish.

ID AUDIT
Full texts above. Remaining IDs assessed from supplied listings only. No selected full text failed to open.

2611.07552 | part | fixed state projection and heterogeneous ranks
2609.24298 | part | joint rank-width allocation within KV
2610.39931 | part | global recurrent precision allocation
2505.18610v2 | part | progressive KV block demotion
2505.18610 | part | same progressive KV method
2611.38968 | part | joint uniform memory split
2612.28739 | part | online state basis recycling, fixed rank profile
2610.36617 | part | spectral state rank allocation
2612.02307 | part | shared value basis and adaptive residual
2611.14246 | part | adaptive state SVD
2602.04852 | part | state dimension pruning
2602.02195 | part | rank-guided head elimination
2612.12939 | part | sensitivity-guided state pruning
2610.39418 | part | recurrent key-side transformation
2608.27513 | part | decay-guided state precision
2609.38169 | part | propagated writeback damage
2609.30950 | part | readout-weighted state distortion
2610.15709 | part | low-rank update bypass
2609.38166 | part | delayed recurrent quantization
2608.30386 | different | checkpoint compression
2612.07603 | different | running versus resting state
2611.36893 | different | checkpoint deltas
2612.17776 | different | joint prefix reuse scheduling
2610.19605 | part | mixed key precision
2605.03562 | part | output-visible KV distortion
2609.02029 | part | hybrid per-head KV residency
2609.07966 | part | constrained KV policy selection
2603.08727 | part | online KV demotion or eviction
2612.18060 | part | pressure-triggered KV reclamation
2610.18642 | part | budgeted KV precision
2502.04420 | part | layerwise KV sensitivity search
2605.08317 | part | joint KV eviction and precision
2605.06675 | part | rate-distortion KV allocation
2606.24033 | part | frequency-aware KV bit allocation
2506.08018 | part | gradient-ranked KV layers
2608.23599 | part | graded KV rate allocation
2612.22714 | part | query-weighted KV distortion
OpenReview:Ha1JYBbjAn | part | per-head KV precision interactions
2610.25431 | part | layerwise cache budget search
2611.29497 | part | fixed-budget KV utility
2612.14202 | part | executable mixed KV policies
2611.10096 | part | coordinated KV precision
2612.21564 | part | measured residual codec bit choices
2610.06479 | part | output KL for eviction
2610.05685 | part | precision versus retained token count
2605.18475 | part | global weight precision allocation
2611.35589 | part | Fisher-weighted compression allocation
2602.22268 | part | joint weight precision and adapter rank
2611.28318 | part | equal-byte precision search
2410.14649 | part | discrete compression-level exchanges
2609.33923 | part | sensitivity-based weight budgeting
2609.01587 | different | weight damage distribution
2501.19392 | different | cross-layer cache prediction
2512.01953 | part | measured weight/KV memory frontier
```