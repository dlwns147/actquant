```text
VERDICT: GO — Whether jointly allocating head precision and write-window length, then shrinking either during generation, improves answer accuracy over frozen GGA+PW at identical resident bytes remains unmeasured. Size unknown.

The decision has four steps
1. Store low-bit recurrent history and recent FP8 writes.
2. Estimate subsequent prediction damage from reducing either resource.
3. Choose both resources per head under one byte cap.
4. During decoding, reclaim bytes through the least damaging available reduction per byte.

Closest full texts

[Huang et al., October 2026](https://arxiv.org/pdf/2610.39931), §4 and §5.1 — “GGA determines head bit widths and FP16 pivots offline” and “each combination uses the frozen precision configuration”. This establishes step 1 and the precision component of steps 2–3. Table 7 compares GGA@5 against GGA@4+PW-S8. Qwen3.5-4B scores 67.23 versus 69.83 at 5.678 versus 5.784 bits/value. On 9B, 78.22 versus 78.63 at 5.679 versus 5.780. The queue wins at slightly higher storage. Neither comparison identifies the best individual head to shrink.

[Preserving Updates, October 2026](https://arxiv.org/pdf/2610.15709), Appendix Table 9 — “perplexity improves steadily as the bypass grows, but with diminishing returns.” GDN 8K perplexity falls from 29.18 to 26.07 over 8–24 bypass columns. Periodic merging, globally chosen capacity.

[STEPQuant, September 2026](https://arxiv.org/pdf/2609.38169), §4.4 — “fixing the packed layout across requests.” Future error propagation informs offline precision allocation.

[FastRebase, December 2026](https://arxiv.org/pdf/2612.28739), §5.1 — “We retain ℓ = 4 recent associations for compressed heads and use a rebase interval of p = 16.” Head-specific ranks and online basis adaptation, shared retention settings.

[Gossamer, November 2026](https://arxiv.org/pdf/2611.29497), Fig. 7 discussion — “A comparator unit then selects the single action that yields the highest utility”. Online eviction, merging and quantization concern attention tokens with separate precision capacities.

Need and decisive comparison

Hybrid-model serving operators already face accuracy and excessive generation costs under compressed state storage. STEPQuant implements packed SGLang storage. Huang et al. §6 leave efficient PW kernels open.

Compare against GGA+PW with the best globally tuned K at each actual byte cap. Separately test frozen joint allocation and online reductions. Measure paired long-generation accuracy, termination, peak bytes including metadata and repacking, and latency. A fixed-size recurrent state needs an explicit reclamation trigger to justify online changes.

Candidate IDs — full text inspected above
arXiv:2610.39931 | part | frozen bits and shared K
arXiv:2610.15709 | part | global bypass size
arXiv:2609.38169 | part | offline bits
arXiv:2612.28739 | part | head ranks and shared buffer
arXiv:2611.29497 | part | online KV action selection

Remaining IDs — local listings only
arXiv:2609.38166 | part | periodic buffered writes
arXiv:2610.29545 | part | buffered re-encoding
arXiv:2608.27513 | part | decay-guided channel precision
arXiv:2609.30950 | part | propagated readout damage
arXiv:2610.15139 | part | recurrent damage diagnosis
NeurIPS2026-LCFM-173810 | part | same scale-feedback diagnosis
NeurIPS2026:173810 | part | same scale-feedback diagnosis
arXiv:2611.01864 | different | rounding intervention
arXiv:2611.38968 | different | uniform state precision
arXiv:2612.12939 | part | future-sensitive pruning
arXiv:2611.07552 | part | heterogeneous state ranks
arXiv:2612.02307 | part | adaptive state residual
arXiv:2611.14246 | part | online rank adaptation
arXiv:2610.36617 | part | spectral rank allocation
arXiv:2608.30386 | different | checkpoint compression
arXiv:2611.36893 | different | checkpoint changes
arXiv:2612.07603 | different | resting-state compression
arXiv:2612.18060 | part | live KV precision reclamation
arXiv:2609.33536 | part | runtime KV fidelity
arXiv:2609.02029 | part | head residency budgets
OpenReview:Ha1JYBbjAn | part | head KV precision
arXiv:2609.24298 | part | joint bit–rank allocation
arXiv:2603.08727 | part | online demotion or eviction
arXiv:2605.08317 | part | joint eviction and bits
arXiv:2605.06675 | part | distortion-based allocation
arXiv:2608.23599 | part | online precision demotion
arXiv:2610.05685 | part | precision–count tradeoff
arXiv:2510.10964 | part | eviction versus precision
2026.findings-acl.201 | part | offline eviction and precision
ACL:2026.findings-acl.201 | part | same offline search
acl:2026.findings-acl.201 | part | same offline search
arXiv:2505.18610 | part | progressive KV quantization
arXiv:2505.18610v2 | part | progressive KV quantization
arXiv:2610.18642 | part | gradient-based KV allocation
arXiv:2609.37988 | part | learned precision and depth
arXiv:2609.07966 | part | prompt-level policy selection
arXiv:2510.01290 | part | thought-level KV adaptation
arXiv:2612.14202 | different | KV policy infrastructure
arXiv:2610.25431 | part | layer retention allocation
arXiv:2612.21564 | different | cross-loop residual bits
arXiv:2612.22714 | part | query-weighted KV precision
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2605.18475 | part | global bit allocation
arXiv:2611.35589 | part | Fisher-guided allocation

All five selected PDFs opened.
```