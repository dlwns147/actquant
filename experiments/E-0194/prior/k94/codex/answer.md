```text
VERDICT: GO — The gain from choosing each head’s rounding schedule and precision together under one KV-plus-state cap is size unknown. That is the first measurement.

What is already published

1. Measure accumulated output damage separately under each write rule. Pan et al., [LeapQuant](https://arxiv.org/pdf/2609.38166), September 2026, Appendix p.15: “Per-window quantization rounds the accumulated updates only once”. Table 2 reports INT8 AIME accuracy rising from 7.1% to 82.4% with windowing. The period is shared.

2. Keep recent writes separate while rounding history every step. Huang et al., [GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, p.2: “the old state is still quantized at every step.” Section 6 explicitly leaves “joint optimization of window maintenance and global precision allocation” for future work. Table 7 gives 69.83% versus 67.23% at 5.784 versus 5.678 bits/value on 4B.

3. Combine periodic rounding with head precision. Haller et al., [PACE](https://arxiv.org/pdf/2610.29545), October 2026, §5.3: “We hold the heads that retain rounding error longest at eight bits and the rest at four”. Appendix A, Table 3a reports INT4 averages of 76.7% and 84.1% at periods 1 and 8, costing 4.60 and 5.28 bits/value. Neither establishes the slow-head INT2 exception.

4. Rank reductions by output damage per byte. Kotlar, [KV calibration](https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget), October 2026, allocation section: “priority = added calibration KL / bytes saved”. This is already implemented for teacher-forced KV heads.

5. Share the memory budget. Shin, [Joint KV and state quantization](https://arxiv.org/pdf/2611.38968), November 2026, p.3: “use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”

The need is real. Shin §6 reports Qwen3.5-4B GSM8K accuracy falling from 60% to 34.5% with eight-bit state. Error feedback restores six-bit accuracy to 56%, costing another 16 bits/value.

Strongest comparison

Use the same joint allocator with all rolling, all periodic, and selectable schedules. Also compare GGA+PW and PACE. Charge identical buffers and metadata. Measure held-out naturally finished correct answers, peak bytes and paired slow-head INT2 damage. Separate schedule selection from better pricing.

Settings that matter

Sampling inherited — GGA p.9 matches 1/.95/20. Engine inheritance unverified.
State inherited — clipping .5 and lambda .05 remain unverified.
Metric — GGA allows 100K tokens and repetition stops. PACE disables thinking. Transfer size unknown.
PM-KVQ — [§§3–4](https://arxiv.org/pdf/2505.18610v2) uses 16/8/4/2 and protects initial and recent tokens. Port effect unknown.
Other settings — W4, selected items, cap, KV codec, forgetting and grid adaptations lack matched estimates.

IDs, with listing-only evidence marked *

2610.39931 | part | rolling writes and global head allocation
2609.38166 | part | periodic folding
2610.29545 | part | periodic folding and head widths
2611.38968 | part | shared budget
2609.38169 | part | lifetime-weighted precision
2608.27513 | part | slow-head precision
2610.15709 | part | periodic low-rank merges
2605.06675 | part | greedy KV distortion allocation
2505.18610v2 | part | progressive block reductions
2505.18610* | part | earlier PM-KVQ
2610.13778* | part | periodic checkpoint replay
2609.30950* | part | propagated readout error
2612.29580* | part | slow-head protection
2611.12127* | part | recurrent rounding damage
2611.01864* | part | reinforcing rounding errors
2610.15139* | part | scale feedback
NeurIPS2026-LCFM-173810* | part | scale feedback
NeurIPS2026:173810* | part | scale feedback
2609.39185* | part | alternative rounding
2609.04490* | part | isolated writeback damage
github:tomalmog/carrykernel* | part | residual feedback
2610.39418* | different | state rotation
2611.40077* | different | changes forgetting
2608.30386* | different | checkpoint compression
2611.36893* | different | checkpoint residuals
2612.28739* | different | rank allocation
2611.07552* | different | projected state
2609.33051* | different | retains full writes
2612.02307* | different | adaptive residual rank
2610.36617* | different | state subspace rank
1901.06588* | part | accumulation precision
2609.24298* | part | joint KV bit/rank menu
2605.08317* | part | eviction/precision menu
2610.18642* | part | budgeted KV sensitivity
2612.22714* | part | query-calibrated KV costs
OpenReview:Ha1JYBbjAn* | part | per-head KV interactions
2502.04420* | part | mixed KV search
2506.08018* | part | gradient KV allocation
2608.23599* | part | KV rate-distortion allocation
2610.25431* | part | cache budget search
2609.02029* | part | hybrid head residency
2609.07966* | part | capped completion
2605.18475* | different | weight allocation
2611.35589* | different | weight sensitivity
2612.14202* | different | KV execution backend
```