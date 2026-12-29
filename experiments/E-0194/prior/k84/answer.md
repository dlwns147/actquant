# Codex: GO
```text
VERDICT: GO
Whether sacrificing recurrent rows buys more useful precision than retaining every row under the same runtime bytes remains unresolved. Size unknown. First measure paired, naturally completed correct answers at equal packed peak memory.

Steps
1. Calibrate native key-row importance as query energy times state-row energy.
2. Measure prediction damage for candidate retained counts and widths.
3. Allocate those pairs across heads under one memory constraint, then decode.

Closest full texts
[ThinK](https://arxiv.org/pdf/2407.21018), 2024-07, p4: “∥Qi[−Sobs :, j]Ki[:, j]ᵀ∥F”. Squaring gives exactly the energy product for cached keys. No recurrent update or joint allocation.

[Beyond the Calibration Window](https://arxiv.org/pdf/2612.12939), 2026-12, §3: “we jointly optimize the allocation and selection.” Native recurrent channels, unequal head capacities, corrected Fisher. Quantization evaluated separately. §4.4 attributes 68–74% of retrieval improvement to allocation.

[KV-COBRA](https://arxiv.org/pdf/2609.24298), 2026-09, §3: “KV-COBRA jointly optimizes the retained rank and bit budget of each head”. Closest optimization precedent. SVD-transformed KV, reconstruction or attention KL, no recurrent writeback.

[DAMP](https://arxiv.org/pdf/2608.27513), 2026-08, §5.1: “We use the same count across layers and heads”. Decay-weighted quantization risk assigns FP16/INT8 recurrent rows, retaining all.

[GGA+PW](https://arxiv.org/pdf/2610.39931), 2026-10, §4.2.3: “selecting an integer bit width from B for each remaining head.” Gradient-weighted residuals, no row removal. Table 1, Qwen3.5-4B @4+PW: 69.83 versus STEP 63.67.

IDs († listing/project notes only)
2407.21018 | part | identical score algebra, KV
2612.12939 | part | native row selection and allocation
2609.24298 | part | per-head rank/bit optimization
2608.27513 | part | recurrent row precision
2610.39931 | part | recurrent head precision
2611.07552 | part | heterogeneous projected ranks
2610.36617 | part | balanced subspaces and spectral allocation
2611.38968 | part | measured joint uniform grid
2505.18610 | part | layer KV sensitivity
2505.18610v2 | part | progressive KV allocation
2402.02750 | different | fixed KV codec
2611.40077 | different | changes forgetting
2602.04852† | part | uniform native channel pruning
2612.28739† | part | adaptive value-basis ranks
2609.38169† | part | recurrent head allocation
2609.30950† | part | readout-weighted state distortion
2608.30386† | part | decay-selected checkpoint units
2612.02307† | part | value basis and residual
2611.14246† | part | state SVD
2609.33051† | different | full resident state
2611.36893† | different | checkpoint changes
2610.29545† | different | periodic encoding
2610.15709† | different | write preservation
2609.38166† | different | buffered writes
2611.01864† | different | rounding correlations
2610.15139† | different | scale feedback
NeurIPS2026-LCFM-173810† | different | scale feedback
NeurIPS2026:173810† | different | scale feedback
ACL:2025.findings-acl.551† | different | fixed state quantization
doi:10.18653/v1/2025.findings-acl.551† | different | fixed state quantization
2508.15212† | part | query-aware KV pruning
2605.19218† | part | rotated key pruning
2025.emnlp-main.1584† | part | learned key mask
doi:10.18653/2025.emnlp-main.1584† | part | learned key mask
2508.02215† | part | learned key mask plus quantization
2602.02599† | part | Fisher rotary-pair pruning
2602.02599v4† | part | rotary-pair pruning
2604.16983† | part | graph channel elimination
2610.09827† | part | rotated low-bit key pruning
2610.19605† | part | norm-guided key precision
2612.22714† | part | query-weighted KV distortion
2512.19206† | part | query-aware KV precision
2610.11245† | different | read bandwidth
2609.02029† | part | head KV residency
2609.32663† | part | head/distance KV precision
2605.08317† | part | joint eviction and bits
2610.05685† | part | KV precision/count tradeoff
2026.findings-acl.201† | part | joint KV eviction/precision
ACL:2026.findings-acl.201† | part | joint KV eviction/precision
acl:2026.findings-acl.201† | part | joint KV eviction/precision
2605.06675† | part | rate-distortion KV allocation
2606.24033† | part | rotary dimension bits
2610.18642† | part | gradient-cost KV allocation
2502.04420† | part | layer precision search
2506.08018† | part | gradient-ranked KV layers
2610.25431† | part | layer cache allocation
OpenReview:yjr2jX41qO† | part | KV channel precision
OpenReview:Ha1JYBbjAn† | part | head KV sensitivity
2605.18475† | part | global weight-bit allocation
2611.35589† | part | Fisher compression rates
OpenReview:34VlQmtqkM† | part | measured compression damage composition

Need and comparison
Hybrid serving operators face real capacity limits. Beyond, p11, raises A5000 maximum batch from 384 to 768 at 50% retention. Compare GGA+PW against corrected-Fisher pruning plus GGA+PW and a KV-COBRA-style joint solver using identical candidate costs. Isolate ranking from allocation.

Settings
Items — GGA §5.1 uses fixed lists, five AIME/HMMT samples, two elsewhere. Completion-selection bias unknown.
Sampling inherited — GGA matches 1/.95/20, allows 100K output. Engine fidelity unverified.
Cap — GGA Appendix C reports @4+PW actually 5.78–5.79 bits/value.
Exact window inherited — [KIVI](https://arxiv.org/pdf/2402.02750) Table 5, R128 versus R64, 20.77 versus 19.86 GSM8K.
KV code — same table, G32 versus G128, 20.77 versus 17.29.
State inherited — PW8 adds 18.91 points over GGA@4. Correction clip/lambda unverified.
Forgetting — [κ=2](https://arxiv.org/pdf/2611.40077) Table 3 shortens thinking 11.7–18.6%.
PM-KVQ — [§3](https://arxiv.org/pdf/2505.18610) uses 16/8/4/2 and exact first token. Port effect unknown.
GGA — published FP16 pivots, unlike all-2-bit floor. Effect unknown.
S — [§6.6](https://arxiv.org/pdf/2611.38968) feedback raises S6 GSM8K 10.5→56%, costing 16 extra bits/value.
Metric — same study, 48.5% BF16 hit 4096 tokens. Natural-end penalty unknown.
Weights — AWQ4 transfer unknown. No full-text access failures among selected works.
```

# Claude: GO
```
VERDICT: GO
What is still open: whether per-head (rows kept × width), with width 0 allowed, beats GGA+PW's per-head width at equal packed bytes on W4 Qwen3.5. Size unknown: nobody has measured row-drop combined with low-bit width, so that equal-byte comparison against arm G is the first measurement.

Closest works:
- STEPQuant 2609.38169 (2026-09, html §method): row score "ω_i = E_cal[g_{t,i}²]", g_t = A_tᵀq_t. That is decay-propagated query energy times row reconstruction distortion. "each unit u is an entire head in Qwen and a key row in KDA". Same as our score and per-row widths (KDA only). Differs: no width 0; proxy cost, not measured damage; whole heads on Qwen.
- Corrected Fisher 2612.12939 (2026-12, Eq. 9, Tables 1/5): drops "rows of H_t" (key dim) per head under budget B, greedy. Its "state energy ×τ" baseline lost to Fisher at 30% keep: PPL 24.11 vs 18.88, 0-shot 53.35 vs 58.35. Same unit and budget. Differs: no bit widths; pruning and GGA quantization tested apart; GDN-1.3B and Qwen3.5-2B, short outputs.
- GGA+PW 2610.39931 (2026-10, Eq. 8, Eq. 22): cost per coordinate weighted by squared gradient, global DP over heads, widths {2,4,6,8}, 32 FP16 pivots. "Width 0" is not considered. 4B @44: 69.83 vs STEP+PW 63.67. Same measured-cost DP. Differs: the head is the unit; no rows dropped.
- SPARE 2611.07552 (2026-11, Eq. 7–8, Table 1): rotated basis, per-head rank by spectral energy. OLMo 61.55 vs uniform 60.02 vs DRRQR 45.71; outputs ≤48 tokens; FP32 state, no quantization.

Ids:
2612.12939 part (drops rows, no widths) | 2609.38169 part (score + row widths, no drop) | 2610.39931 part (DP, head unit) | 2611.38968 different (uniform widths) | 2611.07552 part (rotated basis, rank only) | 2612.28739 different (online SVD basis) | 2602.04852 part (key channels by L1/Wanda/Grad/DRRQR, no quantization; read to 100K chars) | 2610.36617 different (Mamba-2 basis) | 2612.02307 different (value basis) | 2602.02195 different (whole heads) | 2508.15212, 2025.emnlp-main.1584 / 2508.02215 different (KV channels; query×key score is the KV analogue) | 2610.29545, 2609.38166, 2610.15709 different (codec, not allocation) | 2612.01267 different (row/column scales) | DASC 2608.30386 part (drops state units by retention horizon, no widths; abstract only, web only).

Is the need real: yes. Serving under a cap with a 2-bit state floor (GGA+PW at .50 puts all heads at 2 bit). Today people pick per-head widths (GGA+PW, STEPQuant + pivots) or prune rows (Corrected Fisher), never both. Corrected Fisher at 50% keep stays close to dense on retrieval (Avg 38.25 vs 37.54; RULER2K 45.30 vs 47.10). So "half the rows at 4 bit" vs "all rows at 2 bit" is a real trade nobody has measured.

What to compare against: GGA+PW (arm G) with its pivots. Also add Corrected Fisher row-drop + GGA widths, and STEPQuant's ω as the row score. Corrected Fisher's result warns that an energy score can lose to Fisher/gradient on language quality.

Settings:
- Calibration window: GGA 4-bit on GDN, Avg 35.22 with a 2K window vs 37.64 with 32K. The c(τ,W)² correction recovers 36.63 (2612.12939 Table 5). Matters for any measured-damage table.
- FP16 pivots: STEPQuant protecting 1.39% of heads gives +6.70 points at 4 bit; GGA uses 32 pivot heads. Our menu lists no pivot arm.
- Weights: every source uses BF16; ours W4 (user).
- Error feedback: 2611.38968, 6-bit state .105 → .560 GSM8K with it (left out here, reason given).
- Others (items, cap, KIVI window, sampling = inherited OPEN, metric) are not set by these papers.

Not seen in full: DASC (abstract only), the 2612.12939 PDF (read via html), STEPQuant App. C.2 (beyond 100K chars).
```

