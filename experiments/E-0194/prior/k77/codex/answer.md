```text
VERDICT: GO — Whether delaying demotion of the recurrent heads selected at the tightest budget improves naturally completed correct answers over immediate allocation at equal measured peak memory remains open; size unknown.

The steps
1. Predict damage for each recurrent head and candidate precision.
2. Solve the tightest planned allocation and identify minimum-width heads.
3. Keep those heads temporarily above their assigned precision.
4. When growing KV first fills shared memory, demote them together.

Closest works — full texts opened

GGA+PW, October 2026 https://arxiv.org/pdf/2610.39931
§4, p.5, “GGA determines head bit widths and FP16 pivots offline; PW maintains recent branches online”. Shares steps 1–2. PW delays individual writes by age, independently of KV pressure.

STEPQuant, November 2026 revision https://arxiv.org/pdf/2609.38169
§3.2, “The pivot selection and bit allocation are determined during offline calibration and fixed across requests.” Shares steps 1–2 using error lifetime.

PM-KVQ, July 2026 revision https://arxiv.org/pdf/2505.18610v2
§3.1, “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens”. Shares terminal planning and delayed demotion, applied to KV blocks.

Joint KV/State, November 2026 https://arxiv.org/pdf/2611.38968
§2, “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.” Shares the joint budget, compares static splits.

PagedWeight, July 2026 https://arxiv.org/pdf/2607.16184
§3.3, “When pressure exceeds the threshold, the planner chooses the newest plan destination bitwidth for selected linear-blocks.” Closest cross-memory precedent. Replans reversible expert-weight demotions using current demand.

File IDs — † project listing only
2610.39931 | part | offline head allocation
2609.38169 | part | fixed lifetime-sensitive allocation
2505.18610v2 | part | progressive KV demotion
2505.18610 | part | same work, earlier version†
2611.38968 | part | static joint split
2607.16184 | part | pressure-triggered expert demotion
2608.27513 | part | fixed high-risk state channels
2612.18060 | part | pressure-triggered KV request demotion
2610.18642 | part | static KV allocation
2611.07552† | part | heterogeneous state ranks
2612.28739† | part | fixed head ranks, changing bases
2610.36617† | part | spectral state-rank allocation
2612.12939† | part | lifetime-sensitive state pruning
2609.30950† | part | predicted state distortion
2609.02029† | part | calibrated KV-head residency
2603.08727† | part | online KV demotion
2608.23599† | part | irreversible KV-page demotion
2609.33536† | part | pressure-dependent KV fidelity
2612.07603† | part | state precision changes with activity
2609.07966† | part | admission-time budget selection
2502.04420† | part | KV sensitivity allocation
2506.08018† | part | gradient-based KV allocation
2605.06675† | part | KV rate-distortion allocation
2605.08317† | part | joint KV eviction and precision
OpenReview:Ha1JYBbjAn† | part | per-head KV precision
2607.23047† | part | sensitivity across weight budgets
2605.18475† | part | global mixed-precision allocation
2610.25431† | different | static eviction search
2610.14754v2† | different | recurrence predicts KV eviction
2610.14754† | different | same intervention
2612.17776† | different | prefix reuse scheduling
2611.26153† | different | migration scheduling
2609.38166† | different | periodic state requantization
2610.15709† | different | periodic bypass merging
2610.29545† | different | periodic state encoding
2610.15139† | different | scale feedback diagnosis
2612.29580† | different | rounding-induced stopping failure
2611.12127† | different | fixed precision affects length
2611.40077 | different | changes forgetting
2402.02750† | different | recent KV protection

Need and strongest comparison

Hybrid serving operators face a real allocation problem. GGA Table 1 reports 69.83 versus 63.67 on Qwen3.5-4B with identical PW, establishing that allocation matters. It does not establish a timing gain.

Compare against tuned static GGA+PW combined with progressive PM-KVQ, and identical terminal head assignments applied immediately. Include staged pressure-driven demotion. Measure paired natural-end accuracy, actual packed peak including transition workspace, and trigger frequency on fresh items. At .50 all heads reach two bits, so that comparison isolates timing.

Settings
Weights — Joint leaves weights untouched; W4 interaction unknown.
Items — GGA §5.1 samples independently of completion, 2–5 responses; selection effect unknown.
Sampling inherited — GGA matches 1/.95/20; engine unverified.
Cap/state — GGA Appendix B charges 5.784 effective bits for @4+PW on 4B.
Window — PM-KVQ protects first token additionally; isolated effect unknown.
KV/PM — 16→8→4→2; Table 4 equivalent versus direct shifting gains 26.25 AIME points.
Correction inherited — clip .5, λ .05 unverified; exclude from primary comparison.
Forgetting — κ=2 reduces total generation 3.1–21.7% (2611.40077 §4); match across arms.
Joint — feedback raises S6 GSM8K .105→.560, costs 16 extra bits/value.
Metric — GGA Appendix D uses 100K plus repetition stops; 4B GGA@4+PW reaches EOS 94.93%.
Remaining protocol effects unknown.

No selected full text failed to open.
```