# Codex: GO
```text
VERDICT: GO — Whether relative head-output angular error improves the choice between state precision, row removal, rotated rank and KV compression at equal peak memory remains unmeasured; size unknown.

The proposed sequence
1. Measure each candidate representation’s head-output direction error.
2. Divide by the dense same-width error and rescale the existing quantization damage estimate.
3. Rank alternative reductions by incremental damage per byte freed.
4. Reallocate between recurrent state and growing KV during generation.

Closest full texts

Joint KV-State Quantization, Nov 2026
https://arxiv.org/pdf/2611.38968
§2: “use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
§4.5 already optimizes both memories against context length using measured loss grids. No heterogeneous representation exchange.

GGA+PW, Oct 2026
https://arxiv.org/pdf/2610.39931
§4.2.3: “Both stages are solved by global dynamic programming”
Gradient-weighted candidate damage and head allocation already exist. Appendix D Table 7, 4B: “GGA@4+PW-S8 5.784 69.83 29.07” versus STEP+PW 63.67% at 5.790 bits/value. Frozen widths.

Corrected Fisher, Dec 2026
https://arxiv.org/pdf/2612.12939
§3.3: “use the corrected importance only for the capacity allocation.”
Already rescales head importance and selects key channels. Correction uses memory lifetime. Table 3, 50% retention, RULER16K 63.32→67.56.

SPARE, Nov 2026
https://arxiv.org/pdf/2611.07552
§3: “rank allocations are determined through offline calibration and remain fixed during inference.”
State-derived rotated projections and heterogeneous ranks. Table 1, OLMo retrieval 61.55 versus uniform 60.02.

PM-KVQ, May 2025
https://arxiv.org/pdf/2505.18610
§3.1: “decreasing them in the order of 16, 8, 4, and 2 bits.”
Already responds to cache growth. Only KV changes.

File IDs — † denotes project listing only

2611.38968 | part | joint width grid
2610.39931 | part | gradient damage and head DP
2612.12939 | part | corrected channel allocation
2611.07552 | part | projected head ranks
2505.18610 | part | progressive KV demotion
2505.18610v2 | part | same progressive method
2609.24298 | part | rotated KV bit-rank marginal distortion
2609.38169† | part | readout-weighted state damage
2609.30950† | part | Gramian readout distortion
2608.27513† | part | decay-weighted precision
2610.36617† | part | spectral state rank allocation
2612.28739† | part | adaptive state basis
2612.02307† | part | shared basis and residual
2611.14246† | part | online state SVD
2602.04852† | part | QR channel removal
2602.02195† | part | rank-guided head removal
2609.33051† | different | full-state writes retained
2610.39418† | part | key rotation invariance
2610.15709† | different | preserves updates
2611.01864† | different | rounding-error dynamics
2610.15139† | different | scale feedback
2608.30386† | different | checkpoint compression
2611.36893† | different | checkpoint residuals
2611.40077 | different | modifies forgetting
2611.29497† | part | online competing KV actions
2603.08727† | part | preserve, demote or evict KV
2609.02029† | part | hybrid head residency
2609.37988† | part | learned precision/rank selection
2605.08317† | part | joint eviction and precision
2608.23599† | part | progressive distortion allocation
2610.18642† | part | gradient KV allocation
2610.25431† | part | layer cache search
2612.22714† | part | query-weighted precision
2605.06675† | part | rate-distortion KV allocation
2502.04420† | part | layer precision search
2611.35589† | part | Fisher-weighted distortion
2612.14202† | different | KV execution framework

Need and decisive comparison

Hybrid reasoning operators face real losses. Joint §6.6 reports Qwen3.5-4B GSM8K 60.0%→34.5% with eight-bit state despite negligible NLL change. Compare against a jointly tuned GGA+PW/PM-KVQ frontier, Corrected Fisher and SPARE, plus identical actions without angular rescaling. Measure paired naturally completed correctness and actual peak bytes first.

Settings requiring attention

Weights — GGA and PM use BF16; W4 transfer unknown.
Items — GGA uses fixed benchmark lists; completion-selection bias unknown.
Sampling inherited — GGA matches 1/.95/20; engine unverified.
Cap — Joint Eq.14 counts nominal bits; peak discrepancy unknown.
Exact window — PM §4.1.2 protects first and recent tokens; isolated effect unknown.
KV code — PM Table 4 equivalent versus direct shift 38.33 versus 12.08 pass@1.
State — GGA retains 32 FP16 heads; inherited clip .5/lambda .05 unverified.
Forgetting — 2611.40077 κ=2 shortens MATH-500 thinking 11.7–18.6%.
PM — original ladder above; omitted scaling effect unknown.
G — published @4 versus proposed two-bit floor; effect unknown.
S — §6.6 feedback raises joint KV4/S6 10.0→55.5%; charge residual storage.
Metric — GGA stops periodic repetitions, allows 100K tokens; effect unknown.

All five closest PDFs opened.
```

# Claude: GO
```
VERDICT: GO
No published method ranks a hybrid's per-head choices across state width, KV width, key-row
eviction and rotated-basis rank by damage per byte freed, and none adjusts state damage for the
error in the head-output direction. How much this adds over GGA+PW plus uniform 2-bit KV is size
unknown, so that is the first measurement. One hint it matters: KV-COBRA §7 finds the
surrogate, not the solver, is the limit (exact DP cut summed distortion 12–16 % but raised
PPL ~0.5).

Closest works
- KV-COBRA, arxiv.org/html/2609.24298 (2026-09), §3.2–3.3: per head, picks rank r and bits
  b=round(B/r); across heads it "redistributes so that every head sits at the same marginal
  distortion". Basis reordered by attention-KL. Same: bit vs rank per head in a rotated
  basis. Differs: KV only (dense GQA), no eviction, no state.
- GGA+PW, arxiv.org/html/2610.39931 (2026-10), §4.2.2 Eq. 8: C = Σ‖G^wb ⊙ ΔS^(b)‖²_F,
  "diagonal sensitivity weighting"; App. B.5 leaves out the full-attention KV. Same: per-head
  state damage plus DP (our "existing estimate"). Differs: no direction term, no KV actions.
- Joint KV+state quantization, arxiv.org/html/2611.38968 (2026-11), §2: "uniform group
  quantization within each memory"; §7.2 leaves mixed precision to future work. Same: one
  budget split between KV and state. Differs: one width per memory, no per-head choice.
- Gossamer, arxiv.org/html/2611.29497 (2026-11), §III-D Eq. 8: picks the action "with the
  highest (least negative) utility" among evict, merge and quantize. Utilities are not divided
  by the bytes they free. Differs: KV only, per token.
- Seen only in listing/abstract: HqeKV (FP16 / 3 quant levels / evict per KV pair) and
  RDKV 2605.08317 (eviction = 0 bits, reverse water-filling). Both KV only.

Ids
2609.24298 part (cross-memory step) | 2610.39931 part (direction, KV) | 2611.38968 part (per head)
2611.29497 part (per byte, state) | 2603.08727 ARKV part (state) | 2026.findings-acl.201 HqeKV part (listing)
2605.08317 part (abstract) | 2611.07552 SPARE part (state rank only) | 2612.28739 part (state rank only)
2609.02029 different (residency only) | 2609.26621 part (output-head direction explains flips; not allocation)
2606.19558 part (KLD misranks; no allocator) | 2609.25916 CASA part (scalar-proxy distortion; weights only)
2610.15139, 2610.15709, 2610.36617, 2609.33051, 2612.12939, 2502.04420, 2610.19605, 2612.22714,
2608.05326, 2510.10964, 2612.04275: different (one memory or one action)
QBitDelta (Research Square; listing only, page would not open): part (per-GDN-head bits, KL)

Is the need real: yes. Serving engines (SGLang unified arena, JustFit) share one memory pool
across KV and state. What people do today is use uniform widths or a split chosen from a grid
(2611.38968), or GGA+PW for state only.

Strongest comparison: GGA+PW with DP over the bytes left beside 2-bit KV (arm G, which equals
2611.38968's plan on our menu). Add a KV-COBRA-style equal-marginal bit/rank split for the KV side.

Settings
- Exact window: Kitty (2511.18643) keeps the first 32 tokens FP16, +8.28 avg; PM-KVQ keeps the
  first token. Our K 0–127 covers sinks. Inherited (user KIVI).
- KV code: KIVI uses per-channel K / per-token V; Kitty says key bits beat value bits; KVTuner
  picks K/V pairs per layer. Hadamard + random signs is ours; uniform K=V widths inherited.
- State codec: 2611.38968 error feedback, 6-bit GSM8K .105→.560. Omitted (bytes). Nemotron
  uses stochastic rounding. PW inherited.
- Weights W4: KV Pareto (2512.01953) at AWQ-4 chose K8V8 on 7B, K4V4 on 3B. Inherited.
- Metric: 2611.12127 shows state rounding lengthens output ×1.265, so the natural-end metric matters.
- Sampling, items, cap: no published work sets these otherwise.
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968), [2609.24298](https://arxiv.org/html/2609.24298), [2611.29497](https://arxiv.org/html/2611.29497), [2610.39931](https://arxiv.org/html/2610.39931), [2605.08317](https://arxiv.org/abs/2605.08317), [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1), [HqeKV](https://aclanthology.org/2026.findings-acl.201.pdf), [ARKV](https://arxiv.org/html/2603.08727v1), [JustFit](https://arxiv.org/pdf/2609.17475), [SGLang unified memory](https://www.lmsys.org/blog/2026-11-11-unified-memory), [MixedDimKV](https://arxiv.org/pdf/2603.20616), [HeadWiseKV](https://arxiv.org/pdf/2609.02029)

