```text
VERDICT: GO
Whether delaying demotion improves solved problems over protecting the earliest blocks with the same codec remains unknown. Size unknown — measure that paired accuracy difference first.

The decision
1. Reserve recurrent-state bytes within 60 MB and budget KV for the prompt plus 8,192 generated tokens.
2. Compare high initial precision followed by demotion at capacity against immediate 2-bit storage with a fixed 3-bit prefix.
3. Hold the codec and peak bytes constant. Measure final correctness on hard mathematics and puzzles, including failures to finish.

Closest full texts

PM-KVQ, July 2026 revision
https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. This publishes the intervention. Its 16→8→4→2 schedule uses transformer-block sensitivity. Table 4 compares shrinking implementations, leaving the static temporal allocation unanswered.

MultiAlloc, October 2026
https://arxiv.org/pdf/2610.18642
Appendix D.3: “tokens are ranked using the predefined importance metric and preserved according to the assigned top-k capacity.”
Table 1 gives MultiAlloc 46.35 versus PM-KVQ 44.95 at 423 MB on Llama-3-8B. Static allocation already wins there by 1.40 points, combining layer allocation and input-dependent token selection.

Spend Bytes on Breadth, October 2026
https://arxiv.org/pdf/2610.05685
§3, Budget: “The prompt is kept in full and not counted, for every method.”
Directly studies reasoning under matched decode bytes. Its accounting removes a central cost of the proposed prefix.

Gossamer, November 2026
https://arxiv.org/pdf/2611.29497
§V: “we adopt 75% entries in full precision and 25% entries quantized.”
Uses 8,192 generated tokens on MATH-500. Overflow triggers a choice among merging, eviction and quantization.

Downshift, December 2026
https://arxiv.org/pdf/2612.18060
Figure 11: “of its 36 layers are demoted from INT4 to K4V2”.
Demonstrates pressure-driven physical reclamation and compares layer orders. Serving pressure and KL divergence leave the proposed accuracy decision open.

File IDs — † listing only

arXiv:2505.18610v2 | part | publishes capacity-triggered shrinking.
arXiv:2505.18610 | part | same PM-KVQ work.
arXiv:2610.18642 | part | static layer and token allocation versus progressive.
arXiv:2610.05685 | part | matched decode bytes, prompt excluded.
arXiv:2611.29497 | part | overflow intervention includes eviction and merging.
arXiv:2612.18060 | part | workload-triggered layer demotion.
arXiv:2609.07966 † | part | admission-time configuration selection.
arXiv:2610.19605 † | part | static channel allocation on long reasoning.
arXiv:2603.08727 † | part | online demotion and eviction, protects recent tokens.
arXiv:2608.23599 † | part | one-way page demotion evaluated on perplexity.
arXiv:2510.01290 † | part | thought-dependent precision.
arXiv:2508.04257 † | part | protects attention sinks.
arXiv:2403.01241 † | part | preserves pivot-token KV.
arXiv:2505.10938 † | part | protects outlier tokens.
arXiv:2608.28911 † | part | fractional-bit token allocation.
arXiv:2605.08317 † | part | joint eviction and precision allocation.
arXiv:2605.06675 † | part | offline rate-distortion allocation.
arXiv:2502.04420 † | part | static layer comparator.
arXiv:2506.08018 † | part | gradient-selected layer precision.
arXiv:2402.02750 † | part | two-bit codec with recent residual window.
arXiv:2611.38968 † | part | joint hybrid-state quantization.
arXiv:2612.14202 † | part | common mixed-precision serving infrastructure.
arXiv:2609.33536 † | part | temporary reduced-fidelity execution.
arXiv:2612.16389 † | part | streaming allocation by geometry.
arXiv:2612.22714 † | part | query-calibrated historical precision.
arXiv:2512.19206 † | part | query-aware mixed precision.
arXiv:2609.03430 † | part | prompt protection with eviction.
arXiv:2512.12008 † | different | reasoning eviction alone.
arXiv:2605.23200 † | different | retained-position allocation.
arXiv:2607.28495 † | different | prefix reconstruction experiment.
arXiv:2609.32663 † | different | distance-based retention.
OpenReview:b47jrUdTcU † | different | hybrid token retention.
rStation:kv_cache_pareto_frontier/1 † | part | selected page upgrades over two-bit storage.
rStation:kv_cache_pareto_frontier/8 † | part | hybrid baseline accounting.
rStation:kv_cache_pareto_frontier/9 † | different | decode cost and state crossover.

Need and strongest comparison

Memory-constrained reasoning inference is a demonstrated need. Existing practitioners can progressively shrink, preserve selected tokens, or trade precision for retention. The five papers opened establish no advantage at the specified joint cap.

Compare against MultiAlloc, PM-KVQ and the proposed static prefix using identical 2-bit encoding. Charge scales, metadata, recurrent state and conversion buffers. Report paired correctness intervals, completion rates and measured peak bytes. The decisive result is whether dynamic reclamation earns its implementation cost against that simple prefix.
```