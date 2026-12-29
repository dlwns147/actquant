# Codex: GO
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

# Claude: GO
```
VERDICT: GO — nobody has measured what is lost when the GGA-chosen low-bit state heads run at their final width from token 0 instead of only after the KV first fills the cap. The size is unknown. The first measurement is X against G (GGA+PW static at the same cap), per class N4/N8/N16. Items that end before the drop point should gain the most.

Closest works
- PM-KVQ, arXiv 2505.18610 (2025-05; v2 2026-07), HTML §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy… 16, 8, 4, and 2 bits." Shares: high precision until the budget fills, then lower. Differs: applies this to KV blocks only, with no state. It has no progressive-vs-direct ablation (Table 4 compares only shift methods: 38.33 vs 12.08 pass@1). So the value of the delay itself is unmeasured even for KV.
- GGA+PW, arXiv 2610.39931 (2026-10), App. B.3: "Inference uses the frozen bit widths and pivots for each configuration." Shares: picks per-head state widths from predicted damage at a budget (Eq. 8, DP). Differs: widths are constant over decoding. KV is excluded from the budget (App. B.5).
- arXiv 2611.38968 (2026-11), §6.3: "the state should be the last memory to lose bits at long context, and the KV cache the first"; crossover at 768 tokens (§1). Shares the reasoning. Differs: one state width per run (Sec. 2, "uniform group quantization"), with no schedule tested.
- Downshift, arXiv 2612.18060 (2026-12): "adapts the KV precision of running requests to memory pressure." KV only, no hybrids. Abstract only.

Ids
2505.18610(v2): part — same delay-then-lower schedule, on KV, at the decide step
2610.39931: part — same head selection, static in time
2611.38968: part — recommends this order, fixed per length, uniform widths
2612.18060: part — lowers on memory pressure, KV only
2603.08727 ARKV: part — demotes BF16→FP8 under a cap, KV tokens
2611.29497 Gossamer: part — chooses quantize/evict once the cap is exceeded, KV
2609.33536 ElasticKV: part — KV fidelity lowered under pressure
2612.07603: different — running state stays exact
2609.38166 LeapQuant, 2610.29545 PACE: different — periodic requantization, not a cap trigger
2609.38169, 2610.15139, NeurIPS-LCFM: different — static allocation
2611.12127, 2612.29580: different — show that state error from token 0 matters (evidence for the need)
2609.39185: different — full-precision prefill then quantized decode as a protocol only
2612.18060-like weight swapping (2607.16184, MorphServe 2506.02006, seen in a listing): different — weights
Rest of near.md/near_rest.md: different

Is the need real?
Yes. 2611.12127 shows bf16 state from token 0 cutting Qwen3.5-9B accuracy from 85.6 to 70.8. 2612.07603 shows BF16 running state costing 11.1 points. Today people deploy static GGA+PW or a uniform width.

Caveat: with GDN decay, error from before the drop fades. After the drop, the error level should approach the static plan's within a few decay horizons. The gain may therefore come only from items that finish before the drop, or from slow heads.

Baseline to beat: GGA+PW static at the tightest cap (arm G), and PM-KVQ-style progressive shrinking applied to the state (all heads lowered at the drop) as the ablation.

Settings
- PM-KVQ widths: paper uses 16>8>4>2 with B={2,4}; ours uses 4>3>2 (user). Inherited.
- PM-KVQ shrinking: paper uses Equivalent Right Shift (Table 4: 38.33 vs 12.08 for a direct shift). Check how our drop requantizes.
- 2611.38968: its error feedback is left out (charged ≥18 bit). Its grid losses were measured at 512 tokens without PW (§6.3). Inherited.
- GGA paper: no KV in the budget; our cap adds it. Ours.
- Others (items, sampling OPEN, ledger cap, exact window, KV code, metric): not set otherwise by any published work.

Opening status
PM-KVQ, GGA (first 100k chars), and 2611.38968 opened as HTML; the 2611.38968 PDF did not decode. Downshift: abstract only. MorphServe and FineServe: listing only.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610), [GGA+PW](https://arxiv.org/html/2610.39931), [2611.38968](https://arxiv.org/html/2611.38968), [Downshift](https://arxiv.org/abs/2612.18060), [MorphServe](https://arxiv.org/pdf/2506.02006), [FineServe](https://arxiv.org/html/2509.06261v2), [STEPQuant](https://arxiv.org/pdf/2609.38169), [LeapQuant](https://arxiv.org/pdf/2609.38166), [Dither](https://arxiv.org/pdf/2609.39185), [Nemotron 3 Super](https://arxiv.org/pdf/2604.12374), [Nemotron 3 Ultra](https://arxiv.org/pdf/2606.15007), [SGLang hybrid blog](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)

