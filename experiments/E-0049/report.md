status: done        # byte-matched rescore 12-09: computed kill, audit_3 pass (kill)

# Report E-0049

## Fix round exec_5 (audit_2, class D: equal stored bytes). Status: running
- **Full run (running):** E-0049-bm-s0 … s5 were launched 2026-12-08 22:12 UTC on gs15 (container 163f1ef530de).
  - Shards s0-s2 run on GPU 6 (pids 10041, 10121, 10201). Shards s3-s5 run on GPU 7 (pids 10218, 10298, 10441).
  - Each shard covers 33-34 items at about 125 s per item (3 processes share each GPU). Expected end is about 23:25 UTC.
  - Logs: results/logs/E-0049-bm-s*.log. Every job appends its own end line to jobs.jsonl.
- **Next step (PI or a new executor call):** once all six logs show `EXIT 0`, run `bash experiments/E-0049/code/finalize.sh`, then `python scripts/score.py experiments/E-0049 --out experiments/E-0049/verdict.json`. Then fill in the result below.
  - The current verdict.json is still the nominal-budget exec_3 result. Its v2 copy is not separately saved; it is reproduced as the `_nominal` rows by the new finalize.
- **What changed:**
  - **Allocator (code/bytealloc.py, CPU).** The GGA costs in results/calib/alloc.json and the two-stage plan are unchanged: the Eq. 10 DP, then 32 FP16 pivots by largest residual risk, then the Eq. 11 DP. The constraint now counts stored bits:
    - INT4/6/8: payload plus FP16 scales (R per key row and c per value column).
    - INT2: payload plus R per key row and 32-value group, plus c.
    - FP16 pivots: charged at 16 bits per value.
    - The budget is uniform's own stored size, total ≤ budget.
  - **Registered rows (code/finalize.py).** `gga_minus_uniform_nll_4bit(_lower95)` now reads **gga4_bm − uni4**. Both values come from the same tf_bm batch at 4.2500 bits per value.
  - **Nominal-budget pair kept separately.** gga4 − uni4 is labelled `gga_minus_uniform_nll_4bit_nominal(_lower95)`.
  - **6-bit descriptive row.** `gga_minus_uniform_nll_6bit` is now gga6_bm − uni6.
  - **Only new arms were run.** They are teacher-forced on the 200 saved FP traces (results/trace; these were present, so nothing was regenerated). The batch holds fp, uni4, gga4, gga4_bm, gga4_bm_eq, uni6 and gga6_bm:
    - uni4, gga4 and uni6 are recomputed only as a same-batch reference and reproduction check.
    - fp is the KL reference.
- **Bits per state value, every arm** (results/calib/alloc_bytes.json; 768 GDN heads × 128×128):

| arm | INT2/4/6/8/FP16 heads | payload | scales | **total** |
|---|---|---|---|---|
| uni4 | 0/768/0/0/0 | 4.0000 | 0.2500 | **4.2500** |
| **gga4_bm** (registered; byte-matched, 32 pivots) | 448/146/108/34/32 | 3.7917 | 0.4583 | **4.2500** |
| gga4_bm_eq (byte-matched, Eq. 10 only) | 373/175/137/83/0 | 3.8177 | 0.4321 | **4.2498** |
| gga4_eq (nominal, Eq. 10 only) | 357/155/155/101/0 | 4.0000 | 0.4243 | 4.4243 |
| gga4 (nominal; previously registered) | 358/156/150/72/32 | 4.3333 | 0.4144 | 4.7477 |
| uni4p | 0/736/0/0/32 | 4.5000 | 0.2396 | 4.7396 |
| uni6 | 0/0/768/0/0 | 6.0000 | 0.2500 | **6.2500** |
| **gga6_bm** (byte-matched, menu {4,6,8}, 32 pivots) | 0/351/190/195/32 | 6.0104 | 0.2396 | **6.2500** |
| gga6_bm_eq = gga6_eq (identical table) | 0/283/202/283/0 | 6.0000 | 0.2500 | 6.2500 |
| gga6 (nominal) | 0/283/202/251/32 | 6.3333 | 0.2396 | 6.5729 |
| uni6p | 0/0/736/0/32 | 6.4167 | 0.2396 | 6.6562 |

  - GGA cost objective (median-normalised, non-pivot heads):
    - @4: gga4_bm_eq 10069 and gga4_bm 20068, against nominal gga4_eq 7449 and gga4 6199. Under byte accounting, the 32 pivots cost 128 units each and leave less for the other heads. The pivot plan's objective is now twice the no-pivot plan's.
    - @6: gga6_bm 812 against gga6 621 and gga6_eq 2366.
  - The byte-matched 4-bit pivot set differs from the nominal one. At 6 bits it is the same.
- **Smoke (E-0049-bm-smoke and E-0049-bm-smoke2, GPU 6, both EXIT 0).** Details are in results/smoke/smoke.md, fix-round section.
  - The regenerated w.pt has segment starts equal to alloc.json and w range [0.431, 4.063], matching the original [0.43, 4.06].
  - Reproduction against the saved tf rows:
    - m0: uni4 0.2067, gga4 0.1820, fp 0.1516 (all equal).
    - m17: uni4 0.2601 and gga4 0.2515 (equal).
  - score.py on 2 items: problems [], lock_ok, both rows have values.
    - win +0.00928 (n 2)
    - kill −0.01781
  - Known-answer contrast: d(m0) −0.00454 and d(m17) +0.02311, which reproduce both values to 1e-9.
  - Code hash of the smoked job code: `9cd6c747b4083c16bd3c6a6ac101cc8874dccc1de0378fbfcf5f1b01fbf19791`. Full-run hash: `201e3ea29811004925070e07371581a43691865603dc97810f6c2305e70c42f1`. Only launch_bm.sh and finalize.sh were added after the smoke.
- **First full-run items (facts, 3 items, not a result):**
  - gga4_bm − uni4: m0 −0.0045, m1 +0.0053, m3 +0.0031.
  - gga4_bm_eq − uni4: −0.0234, −0.0110, −0.0169.
  - gga6_bm − uni6: −0.0039, −0.0020, −0.0040.
  - In the 2-item smoke, m17 gave gga4_bm − uni4 = +0.0231 (GGA worse).
- **Nonblocking reading (audit_2, recorded as instructed).** The nominal-budget gain is a full-trace fidelity gain on Qwen3.5-4B (teacher-forced trace NLL and KL to FP), not an answer-accuracy gain:
  - The gain is strongest late in the trace: +0.0037 in [0,256) (GGA worse), −0.0045 in [256,1024), and −0.0211 from 1024 on.
  - Item 242: gga4 had the better trace NLL (0.1772 vs 0.1965) but answered 32277, while uni4 answered 32348 (correct).
  - 6-bit free-running accuracy gga6 − uni6 = −0.5 pp (7 wins, 8 losses).
  - Free-answer accuracy and lookup confidence are separate, unregistered endpoints.
- **GPU-h:** the original run took 8.8, the smoke ≈ 0.05, and this run is expected to take ≈ 2 × 1.2 = 2.4. Total ≈ 11.3 of the 12 budgeted.
- **Files changed outside the experiment:** none.

### Previous result (nominal budget; superseded as the registered reading by the byte-matched rows above)
Result (verdict.json, re-scored in exec_3 with the v2 per-item contract: `promote`, problems [], notes [], lock_ok):
- Win row `gga_minus_uniform_nll_4bit`: **−0.01166**. It is the mean of 200 paired per-item differences (gga4 − uni4).
  - score.py paired bootstrap ci95: [−0.01280, −0.01057]
  - SE 0.00058
  - Status: met.
- Kill row `gga_minus_uniform_nll_4bit_lower95`: **−0.01279**, n 200. The kill needs > 0. Status: not met.
- Full run: E-0049-full-s0 … s5 on gs15 GPUs 0-5 (RTXPro6000, tf5 image, sdpa in every arm), all EXIT 0.
  - Wall times per shard: 5049-5526 s, about 8.8 GPU-h in total (budget 12).
- Re-finalized 2026-12-09 03:04 KST from the same raw shard files (results/finalize.done). No new GPU run.
- The v1 aggregate files are kept as results/per_unit.v1.jsonl and results/verdict.v1.json. v1 had the same values, but n = 1 per row.

### Scoring contract v2: how the locked predictions rows map (prereg unchanged; lock_ok)
- Unit: one MATH-500 teacher-forced trace item, id `m<idx>@4` (200 items).
- `trace_nll_4bit` (new, descriptive): one row per item and arm. Groups: uni4, uni4p, gga4_eq, gga4. Value: per-token NLL over the ≤ 2048-token FP thinking trace.
- Win row `gga_minus_uniform_nll_4bit` (group all): one row per item, value d_i = NLL_gga4(i) − NLL_uni4(i).
  - score.py's value is the mean of d_i, which is the paired mean difference.
  - Its ci95 is a bootstrap over items, which gives the paired interval.
- Kill row `gga_minus_uniform_nll_4bit_lower95` (group all): one row per item, value d_i − 1.96·SE(d).
  - SE = sd(d)/√200, computed over all 200 items.
  - The mean over items is therefore mean(d) − 1.96·SE(d), the normal lower 95% bound of the paired distribution: −0.01279.
  - The nonparametric cross-check is the bootstrap lower end of the win row, −0.01280. Both give the same decision.
  - The intervals score.py prints for this row (and for its per-level cells) reuse the global SE. Only its value is the registered quantity.
- The 6-bit counterpart is descriptive (not registered), with rows `trace_nll_6bit` and `gga_minus_uniform_nll_6bit` (unit `m<idx>@6`).
  - gga6 − uni6 = −0.00472, lower95 −0.00504, SE 0.00016, n 200.
- "Units per arm: 1" in the prereg is a minimum: 200 ≥ 1, so units_short is empty.

### Scope of the effect (nonblocking readings from audit_1)
- (a) Payload bits. The 32 FP16 pivots add 0.333 payload bits per value over the nominal budget: 32·(16−8)/768 in the paper's accounting, where a pivot takes an INT8 slot.
  - Bit accounting per state value (768 heads × 128×128; FP16 scales counted as q_state stores them: R per key row, or per key row and 32-value group for INT2; c per value column):

| arm | payload bits | scale bits | total bits | trace NLL − uni4 (paired, 95%) |
|---|---|---|---|---|
| uni4 | 4.000 | 0.250 | 4.250 | 0 |
| gga4_eq (no pivots: the control) | 4.000 | 0.424 | 4.424 | −0.0120 [−0.0131, −0.0109] |
| gga4 (registered, nominal 4) | 4.333 | 0.414 | 4.748 | −0.0117 [−0.0128, −0.0105] |
| uni4p (uni4 + the same 32 pivots) | 4.500 | 0.240 | 4.740 | −0.0059 (uni4p − uni4 = −0.0117 − (−0.0058)) |
| uni6 / gga6_eq / gga6 / uni6p | 6.000 / 6.000 / 6.333 / 6.417 | 0.250 / 0.250 / 0.240 / 0.240 | 6.250 / 6.250 / 6.573 / 6.656 | gga6 − uni6 −0.0047; gga6_eq − uni6 −0.0046 |

  - Gain at the nominal budget, gga4 − uni4: −0.0117. gga4 has 0.333 more payload bits and 0.498 more total bits per value than uni4.
  - No-pivot control, gga4_eq − uni4: −0.0120 [−0.0131, −0.0109]. The payload bits are equal, but gga4_eq still carries 0.174 more scale bits per value, because its 357 INT2 heads use per-group scales. Exactly equal total bytes were not run.
  - Same-pivot control, gga4 − uni4p: −0.0058 [−0.0066, −0.0049]. uni4p has 0.167 more payload bits than gga4, and nearly equal total bits (4.740 vs 4.748).
  - At 6 bits, gga6_eq has exactly equal payload AND scale bits to uni6: −0.0046 [−0.0049, −0.0043].
- (b) Endpoint scope. The registered effect is a teacher-forced trace NLL gain, and it is late in the trace:
  - [0,256): +0.0037 (GGA worse; gga4 better on only 58/200 items)
  - [256,1024): −0.0045
  - [1024,): −0.0211
  - Generated-answer accuracy is a separate endpoint and not the registered one: gga4 − uni4 = +0.045 [−0.000, +0.090] at 4 bits, and −0.005 [−0.042, +0.032] at 6 bits.
  - Lookup accuracy is also separate: 1.00 vs 1.00 (ceiling). Only lookup NLL and margin differ.
  - The promote verdict supports only the trace-NLL statement.

## Milestones
- [x] fidelity audit of E-0047's GGA against arXiv:2610.39931 (below)
- [x] code written. All files are new, in experiments/E-0049/code/:
  - common49.py: STEP-style quantizer, batched writeback patch, data
  - calib.py: row impact, GGA cost Eq. 5-8, two-stage DP Eq. 10-11
  - run.py: trace / tf / gen / lookup phases
  - finalize.py, finalize.sh, launch.sh, gs15_inputs.txt
  - Reused read-only: search_tf5/model/hybrid/hybridq.py (decoder_layers, layer_kinds). No file outside the experiment was changed.
- [x] sanity tests (results/smoke/smoke.md; repeated in the full run's calibration):
  - Eq. 6 adjoint vs autograd: rel err 3.5e-8 in the smoke, 4.1e-8 in the full run
  - readout vs model core_attn_out: 2.2e-3 (bf16)
  - fp arm vs stock forward: KL 2.6e-4, top-1 agreement 1.0
  - S_0 relative error: naive INT4 0.24 > STEP INT4 0.09 > STEP INT6 0.02
- [x] smoke through the production scorer (E-0049-smoke2):
  - score.py: problems [], lock_ok, both rows show a value
  - 146 per_unit rows
  - smoke code hash 0201531fe38bf804…; current hash 38ffc05d036037bd… (only finalize.sh was added; it is not run by any job)
- [x] full run launched (jobs.jsonl: E-0049-full-s0..s5)
- [x] done: finalize.sh (results/per_unit.jsonl, 178 rows; outputs.jsonl, 7.1 MB), score.py → verdict.json (promote), report helper code/examples.py → results/examples.md. Final code hash f8ae7da6e8612440… (finalize.sh and examples.py added after the smoke; no job ran them)
- [x] exec_3 fix round: v2 per-item scoring contract. The smoke was re-scored (smoke.md v2, known-answer contrast passes), then the full run was re-finalized: per_unit.jsonl has 2768 rows and verdict.json is promote, n 200, problems []. Code hash 93bb884c42b53988c53d1bfab4a5720b17ae068854b20029a17592679f6f9a8b

## Calibration result of the full run (facts; results/calib/alloc.json, pulled; per-head GGA cost and bits in `gga_cost` / `alloc`)
- 32 × 2048 WikiText-2 train segments (seed 0), 64 snapshots sampled from 8192 stride-8 positions
- Row-impact factor w is in [0.43, 4.06]
- Head histograms, INT2/4/6/8/FP16 (Qwen3.5-4B):
| plan | this run | paper Table 2 (4B) |
|---|---|---|
| GGA@4 (32 pivots, B_int 2816) | 358 / 156 / 150 / 72 / 32 | 369 / 139 / 151 / 77 / 32 |
| GGA@4 Eq. 10 only (no pivots, sum 3072) | 357 / 155 / 155 / 101 / 0 | — |
| GGA@6 (menu {4,6,8}, 32 pivots, B_int 4352) | 0 / 283 / 202 / 251 / 32 | 0 / 293 / 182 / 261 / 32 |
| GGA@6 Eq. 10 only | 0 / 283 / 202 / 283 / 0 | — |
- Pivot layers @4: 0, 1, 2, 4, 5, 6, 8, 10, 12, 13, 14, 16, 18, 20, 24, 28. Pivot layers @6: 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16.
- For comparison, E-0047's replica (RTN quantizer, no pivots) chose 303 / 230 / 167 / 68 heads at @4.

## Arms (every arm is one batch row of the same input; same STEP-style quantizer except naive4)
- fp: FP32 state.
- naive4: the paper's naive INT4 (symmetric, per key row, group 128 along the value axis).
- uni4 / uni6: every head at 4 / 6 bits.
- uni4p / uni6p: uniform plus the same 32 FP16 pivots that GGA chose.
- gga4_eq / gga6_eq: the Eq. 10 allocation (exactly equal code bytes to uni).
- gga4 / gga6: the paper's full plan (pivots + Eq. 11).
- Registered row: gga4 − uni4, teacher-forced per-token NLL on the 200 MATH-500 thinking traces. lower95 = mean − 1.96·SE, paired by item.

## Fidelity audit: E-0047's GGA (experiments/E-0047/code/c0146.py) vs the paper
Sources read in this call (HTML full text, fetched 2026-12-08):
- GGA paper: arXiv:2610.39931, "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows".
- Its quantizer reference, STEPQuant: arXiv:2609.38169 (the GGA paper's ref. [6]). GGA §4.2.1 says "The candidate quantizers, bit-width menu, and nominal budget follow STEPQuant."

| # | Item | Paper (passage) | E-0047 | Verdict |
|---|---|---|---|---|
| 1 | Loss | Eq. 5: sum of next-token CE over the segment; B.3: "the sum of the 2047 next-token cross-entropies" | sum CE | same |
| 2 | Gradient | §4.2.1: g_{u,t} = ∂L/∂o_{u,t}, "the raw head readout"; B.3: "Gradients are taken from the original GDN head readouts" | grad at the input of `linear_attn.norm` (= core_attn_out, before the gated norm) | same |
| 3 | Adjoint | Eq. 6: J_t = q_t g_tᵀ + G^wb_t ; G^wb_{t-1} = A_tᵀ J_t, A_t = γ_t(I − β_t k_t k_tᵀ); G^wb_T = 0 | same recurrence (A symmetric), boundary 0 | same |
| 4 | Activations | B.3: "reference activations that have been normalized, scaled, and mapped to the state heads" | l2-normalized q,k, q·dk^-1/2, repeat_interleave to 32 heads | same |
| 5 | Snapshot vs trajectory | Eq. 7-8: residual of the FP snapshot S^FP_{u,t} of the reference trajectory, paired with G^wb_t at the same position | FP reference trajectory snapshots | same |
| 6 | Cost | Eq. 8: (1/2N_u) Σ_t ‖G^wb ⊙ ΔS^(b)‖_F² per HEAD (no lifetime factor, no per-layer normalisation) | same, per head | same |
| 7 | Snapshot sampling | B.3: "Updated states are collected every 8 tokens, giving 8192 candidate positions per layer, from which reservoir sampling with seed 0 retains 64 snapshots" | every 16 tokens, all 1024 used | **deviation (minor)** |
| 8 | Calibration size | §5.1, B.3: 32 WikiText-2 train segments × 2048 tokens, sampling seed 0 | 8 × 2048 (contiguous from 1/3 of the text) | **deviation** |
| 9 | Quantizer | §5.1: "STEP and GGA use the same candidate quantizers, with a value group size of 32"; C.1: "frozen candidate quantizer with dual-axis fitting, row-impact, INT2 group32, and FP16 scales"; STEPQuant §4.3: symmetric X̂_ij = r_i c_j z_ij, r_i = m_i^{1/2} w_i^{-1/2}, w from the row impact ω_i = E[(A_tᵀq_t)_i²] (γ = 0.25, geometric-mean normalised), c_j fitted by w²-weighted least squares (STEPQuant App. C.1/C.3; INT2 "shares row factors within value groups", "signed magnitude levels") | asymmetric min-max RTN, one (min, max) per value column over all 128 key rows, no row factors | **major deviation**: different candidate residuals ΔS, so different costs and different deployed errors |
| 10 | Pivots | §4.2.3 Eq. 10-11 + B.1: preliminary DP over all heads (budget b̄·768), 32 FP16 pivots = largest residual risk r_u, then DP over 736 heads with B_int = 2816 (@4) / 4352 (@6) | no pivots (Eq. 10 only) | **deviation** |
| 11 | Menu | §5.1: {2,4,6,8} at @4, **{4,6,8} at @6** | {2,4,6,8} at both | **deviation at 6 bits** (2-bit heads allowed at @6) |
| 12 | Allocator | B.2: exact multiple-choice DP, backtracking | exact DP | same |
| 13 | Deployment regime | Eq. 3-4: S_0 = end of prefill; o_t read from S^cand, then Ŝ_t = Q(S^cand) after every decode step | FP prefill, Q at end of context, writeback after every question/answer token | same |
| 14 | Endpoint | §5.1: 7 long-reasoning tasks (AIME, HMMT, GPQA-D, HumanEval+, MATH500, IFBench, LCB v6), thinking on, sampling T=1, up to 100K tokens; gain is GGA vs **STEPQuant allocation** with the same quantizer | 64 synthetic lookups, ≤ 46 decode steps, GGA vs uniform | **deviation** (endpoint and comparator) |

No bug was found in the GGA math itself (rows 1-6 and 12-13 match). The deviations are in rows 7-11 and 14. Row 9 matters most: under
per-column min-max RTN the 2-bit candidate destroys a head (E-0047: dir4 malformed on all prompts), and GGA@4 put 303 heads at 2 bits.
Because the error is a different function of the state, the paper's cost ranking cannot be expected to carry over.
The paper's own GGA@4 histogram (Qwen3.5-4B, Table 2) is INT2/4/6/8/FP16 = 369/139/151/77/32. This run compares its histogram against that table as a fidelity check.

### What this run changes (fixes rows 7-11; row 14 substituted)
- Calibration: 32 × 2048 WikiText-2 train segments, start offsets drawn with seed 0. Snapshots every 8 tokens (8192 positions). 64 of them are sampled with seed 0 (a uniform sample, which is what reservoir sampling yields). The row impact ω is computed on all calibration tokens.
- Quantizer: a STEP-style dual-axis symmetric quantizer, reimplemented from the STEPQuant text. The paper's kernels are not public in this session. Fill-ins where the text is silent:
  - initial column scale: c_j = max_i |X_ij / r_i| / qmax
  - 2 weighted least-squares refinements of c
  - INT2: row factors per value group of 32; levels z ∈ {±1, ±3}
  - r and c rounded to FP16
  - The same quantizer serves every allocation arm, so the allocation comparison stays clean.
- Pivots and menu: the paper's two-stage DP. @4 uses {2,4,6,8} with 32 pivots and B_int 2816. @6 uses {4,6,8} with 32 pivots and B_int 4352.
- Endpoint (row 14 substitute): the paper's evaluation (7 tasks × 2-5 samples × up to 100K tokens, SGLang kernels) does not fit 12 GPU-h on the torch reference GDN path. The substitutes, all on Qwen3.5-4B (the paper's model; 9B is skipped for budget):
  - (a) Teacher-forced: the FP model's own thinking-mode greedy trace on 200 MATH-500 problems (≤ 2048 new tokens). Each arm runs it under writeback from the end of the prompt. Metric: per-token NLL of the trace, and KL to FP.
  - (b) Free-running: greedy, thinking off, ≤ 1536 tokens, on the same 200 problems. Graded with math_verify 0.9.0, the paper's MATH500 grader version.
  - (c) 200 synthetic lookups (fresh seed 490491, 4K/8K/16K).
- Comparator: the prereg compares against uniform at equal nominal budget, the paper's accounting. In that accounting, pivots replace INT8 heads, so B_int = 4·768 − 8·32.
  - Registered pair: faithful gga4 vs uni4. Both use the same quantizer, and uni4 has no pivots.
  - Bracketing pairs:
    - gga4_eq: the Eq. 10 preliminary allocation without pivots. It has exactly equal code bytes.
    - uni4p: uniform 4-bit plus the same 32 FP16 pivots. It has slightly MORE bytes than gga4.
  - STEPQuant's own allocation (the paper's comparator) is not run, because its lifetime weight L_u needs another calibration. Uniform is the prereg's comparator.

## Calls
- 2026-12-08 exec_1:
  - Read the GGA paper (arXiv:2610.39931 §2.2, §4.2, §5.1, App. B.1-B.3, C.1) and STEPQuant (arXiv:2609.38169 §4.1-4.3, App. C.1-C.3, D).
  - Wrote the fidelity audit and the code. Ran 2 smokes (v1, then v2 with an added parity check), then launched 6 full shards on gs15.
  - Files changed: experiments/E-0049/{report.md, jobs.jsonl, code/*, results/data/math500_test.jsonl (HuggingFaceH4/MATH-500 test, 500 rows), results/smoke/*, results/logs/*}. Nothing outside the experiment.
- 2026-12-09 exec_2 (finalize):
  - Pulled gs15 results and ran code/finalize.sh, then score.py → verdict.json (promote).
  - Wrote code/examples.py (stdlib report helper) → results/examples.md, and filled in Breakdown.
  - Cleaned gs15 (clean.sh E-0049). No GPU job.
  - Files changed: experiments/E-0049/{report.md, verdict.json, code/examples.py, results/{calib,trace,tf,gen,lookup,logs/E-0049-full-s*.log} (pulled), results/{per_unit.jsonl, outputs.jsonl, metrics.json, summary.md, examples.md, finalize.log, finalize.done}}. Nothing outside the experiment.

- 2026-12-09 exec_3 (fix round after audit_1, no GPU):
  - code/finalize.py: the registered rows are now per item, plus trace_nll_4bit / trace_nll_6bit rows and the bit-accounting table.
  - code/finalize.sh: added NO_PULL=1 (the gs15 copy was already cleaned).
  - Kept the v1 per_unit and verdict files. Re-ran finalize (NO_PULL=1) and score.py: promote, n 200.
  - Re-smoked the new finalize on the smoke rows (smoke.md v2 section, known-answer contrast). Code hash 93bb884c42b53988….
  - Files changed: experiments/E-0049/{code/finalize.py, code/finalize.sh, report.md, verdict.json, results/{per_unit.jsonl, per_unit.v1.jsonl (new), verdict.v1.json (new), metrics.json, summary.md, outputs.jsonl (rewritten, same rows), finalize.log, finalize.done}, results/smoke/{per_unit.jsonl, per_unit.v1.jsonl (new), score.json, score.v1.json (new), metrics.json, summary.md, outputs.jsonl, smoke.md}}. Nothing outside the experiment.

- 2026-12-08 exec_5 (fix round after audit_2; exec_4 had been killed by the container recreation before it ran anything):
  - Byte-accounted allocator: code/bytealloc.py → results/calib/alloc_bytes.json, plus bytealloc.log.
  - Regenerated the lost results/calib/w.pt with code/rowimpact.py. Its segment starts equal alloc.json's.
  - Wrote code/run_bm.py for the teacher-forced byte-matched arms on the saved traces, and code/job.sh as the local launcher (rules 4-6).
  - Extended code/finalize.py: the registered rows now read gga4_bm − uni4, the nominal rows are labelled `_nominal`, and there are new bit-accounting, tf_bm and reproduction tables.
  - Rewrote code/finalize.sh for local SSD paths and tf_bm checks. Added code/launch_bm.sh.
  - common49.py: replaced the stale /NAS paths with /SSD/actquant_rloop/work/… (EXP, search_tf5).
  - Smokes: E-0049-bm-smoke and bm-smoke2 (GPU 6, EXIT 0), then score.py on smoke (problems []).
  - Launched E-0049-bm-s0..s5 on GPUs 6 and 7. Status: running.
  - Files changed: experiments/E-0049/{report.md, jobs.jsonl, code/{bytealloc.py, rowimpact.py, run_bm.py, job.sh, launch_bm.sh (new), finalize.py, finalize.sh, common49.py}, results/calib/{alloc_bytes.json, bytealloc.log, w.pt} (new), results/logs/E-0049-bm-*.log (new), results/tf_bm/ (written by running jobs), results/smoke/{tf_bm/shard0.jsonl, finalize_bm.log, per_unit.v2.jsonl, score.v2.json (new), per_unit.jsonl, score.json, metrics.json, summary.md, outputs.jsonl, smoke.md}}. Nothing outside the experiment.

## Breakdown and outputs
All arms are on Qwen3.5-4B, so the model factor has one level. Every arm of an item runs in the same batch and job.
Paired intervals: mean ± 1.96·SE, paired by item. NLL is per token, in nats; negative = the first arm is better.

### Summary by bits, endpoint and context window (facts)
| pair | trace NLL (all) [95% CI] | trace NLL [0,256) | trace NLL [1024,) | MATH-500 greedy acc diff [95% CI], wins/losses | lookup NLL diff [95% CI] | lookup acc |
|---|---|---|---|---|---|---|
| gga4 − uni4 (registered) | −0.0117 [−0.0128, −0.0105], 190/200 | **+0.0037** [+0.0026, +0.0047] | −0.0211 [−0.0230, −0.0191] | +0.045 [−0.000, +0.090], 15/6 | −0.0043 [−0.0067, −0.0019] | 1.00 vs 1.00 |
| gga4_eq − uni4 (equal bytes) | −0.0120 [−0.0131, −0.0109] | **+0.0036** [+0.0026, +0.0047] | −0.0215 | +0.025 [−0.024, +0.074], 15/10 | −0.0033 [−0.0053, −0.0013] | 1.00 vs 1.00 |
| gga4 − uni4p (same pivots) | −0.0058 [−0.0066, −0.0049] | **+0.0048** [+0.0037, +0.0058] | −0.0122 | +0.040 [−0.007, +0.087], 16/8 | −0.0063 [−0.0110, −0.0016] | 1.00 vs 1.00 |
| gga6 − uni6 | −0.0047 [−0.0050, −0.0044], 197/200 | −0.0001 [−0.0004, +0.0001] | −0.0071 [−0.0077, −0.0066] | **−0.005** [−0.042, +0.032], 7/8 | −0.0003 [−0.0015, +0.0009] | 1.00 vs 1.00 |
| gga6_eq − uni6 | −0.0046 [−0.0049, −0.0043] | −0.0001 | −0.0069 | −0.010 [−0.047, +0.027], 6/8 | −0.0007 [−0.0017, +0.0003] | 1.00 vs 1.00 |
| gga6 − uni6p | −0.0038 [−0.0041, −0.0035] | +0.0000 | −0.0058 | +0.035 [−0.006, +0.076], 12/5 | −0.0004 | 1.00 vs 1.00 |

Where the claim fails or is not supported (facts):
- The first 256 decode steps of the trace: at 4 bits, GGA is WORSE than uniform. This holds for gga4, gga4_eq and against uni4p: NLL +0.0037 (gga4 better on only 58/200 items) and KL +0.0010. The gain comes from positions ≥ 256 and grows after 1024.
- The S0 relative error right after prefill is LARGER for GGA (0.118 vs 0.097 for uni4) even though its KL is half as large. At 6 bits it is also larger: 0.024 vs 0.022.
- Free-running accuracy at 6 bits: gga6 is not better than uni6 (−0.005, CI spans 0). At 4 bits the +0.045 has a lower bound of ≈ 0.000 (borderline).
  - By level @4: the gain is at L1, L3 and L5 (+0.06, +0.05, +0.07). Level 4 is +0.02.
  - By subject @4: gga4 is below uni4 on Algebra (0.88 vs 0.92) and equal on Number Theory and Geometry. The gain is in Intermediate Algebra (+0.11), Prealgebra and C&P.
- Lookups: every quantized arm except naive4 is at 100% at every length (ceiling), so only NLL and margin separate them.
  - @4: GGA has a lower answer NLL and a larger margin at 4K, 8K and 16K (gga4 margin 8.41 / 8.06 / 7.86 vs uni4 7.69 / 7.23 / 7.16).
  - @6: no difference (CI spans 0; +0.0011 at 16K).
  - uni4's lookup NLL (0.016) is LOWER than fp's (0.025). The quantized arms are more confident than FP here.
- Pivots alone help only at 4 bits: uni4p − uni4 trace NLL is about −0.006. At 6 bits, uni6p's free-running acc is 0.705 vs uni6's 0.745.
- naive4 (the paper's naive INT4): 7/200 trace items and 1/200 lookups have a target token with probability 0 (non-finite NLL), so its averaged NLL rows are NaN.
  - On the 193 finite items, uni4 − naive4 = −1.20 (SE 0.019).
  - Free-running: 0.005 acc; 73 repetition and 125 length_cap outputs. Lookups: 0.615 acc, 61 malformed.

### Failure types (free-running MATH-500, thinking off, ≤ 1536 tokens)
- Main failure of every non-naive arm: hitting the length cap. fp 45, uni4 62, uni4p 61, gga4_eq 54, gga4 51, uni6 47, uni6p 54, gga6_eq 49, gga6 50.
- wrong_answer: 2-5 per arm. no_answer: only gga4_eq (3) and gga4 (2).
- uni4 → gga4 transitions: 13 length_cap→correct and 2 wrong→correct, against 3 correct→length_cap, 2 correct→no_answer, 1 correct→wrong.
- uni6 → gga6 transitions: 6 length_cap→correct, 1 wrong→correct, against 8 correct→length_cap.
- Teacher-forced: 178/200 FP traces hit the 2048 cap. The gga4 − uni4 gain is similar on full-cap traces (−0.0119, 168/178) and shorter ones (−0.0104, 21/21).

### score.py per-level table (registered rows)
Both registered rows have exactly one level per factor:
- model Qwen3.5-4B
- state_bits 4
- task math500_trace
- context_length all

Values (v2, verdict.json):
| row | level | value | n | ci95 (bootstrap) |
|---|---|---|---|---|
| win | all / state_bits 4 / task math500_trace / model Qwen3.5-4B | −0.01166 | 200 | [−0.01280, −0.01057] |
| win | context_length trace_2048cap | −0.01187 | 178 | [−0.01306, −0.01062] |
| win | context_length trace_lt2048 | −0.01001 | 22 | [−0.01239, −0.00775] |
| kill (lower95) | all | −0.01279 | 200 | — |
| kill (lower95) | trace_2048cap / trace_lt2048 | −0.01300 / −0.01114 | 178 / 22 | (global SE shift; see contract) |

Breakdown labels:
- trace_2048cap: FP traces that hit the 2048-token cap.
- trace_lt2048: shorter traces.

The model factor has one level. Other breakdowns are in the tables below.

### Teacher-forced MATH-500 thinking traces (200 items)

| arm | nll/tok | nll [0,256) | nll [256,1024) | nll [1024,) | KL to fp | top1 = fp | S0 relerr |
|---|---|---|---|---|---|---|---|
| fp | 0.1267 | 0.1189 | 0.1082 | 0.1421 | 0.0000 | 1.0000 | 0.0000 |
| naive4 | nan | nan | nan | nan | nan | 0.6582 | 0.2366 |
| uni4 | 0.1614 | 0.1287 | 0.1356 | 0.1886 | 0.0384 | 0.9553 | 0.0966 |
| uni4p | 0.1555 | 0.1276 | 0.1319 | 0.1797 | 0.0316 | 0.9590 | 0.0898 |
| gga4_eq | 0.1494 | 0.1324 | 0.1307 | 0.1671 | 0.0192 | 0.9674 | 0.1187 |
| gga4 | 0.1497 | 0.1324 | 0.1310 | 0.1676 | 0.0192 | 0.9675 | 0.1178 |
| uni6 | 0.1332 | 0.1201 | 0.1129 | 0.1514 | 0.0061 | 0.9815 | 0.0221 |
| uni6p | 0.1323 | 0.1199 | 0.1124 | 0.1500 | 0.0050 | 0.9831 | 0.0206 |
| gga6_eq | 0.1287 | 0.1199 | 0.1099 | 0.1445 | 0.0015 | 0.9903 | 0.0237 |
| gga6 | 0.1285 | 0.1199 | 0.1098 | 0.1443 | 0.0014 | 0.9909 | 0.0236 |

Paired differences (mean, SE, lower95, n; negative = first arm better):

| pair | metric | window | mean | SE | lower95 | upper95 | n | first better on |
|---|---|---|---|---|---|---|---|---|
| gga4-uni4 | nll | all | -0.01166 | 0.00058 | -0.01279 | -0.01054 | 200 | 190/200 |
| gga4-uni4 | nll | [0,256) | +0.00365 | 0.00054 | +0.00259 | +0.00472 | 200 | 58/200 |
| gga4-uni4 | nll | [256,1024) | -0.00452 | 0.00058 | -0.00567 | -0.00337 | 200 | 146/200 |
| gga4-uni4 | nll | [1024,) | -0.02105 | 0.00098 | -0.02297 | -0.01912 | 199 | 191/199 |
| gga4-uni4 | kl | all | -0.01920 | 0.00066 | -0.02049 | -0.01790 | 200 | 200/200 |
| gga4-uni4 | kl | [0,256) | +0.00100 | 0.00027 | +0.00048 | +0.00152 | 200 | 66/200 |
| gga4-uni4 | kl | [256,1024) | -0.01042 | 0.00054 | -0.01148 | -0.00937 | 200 | 188/200 |
| gga4-uni4 | kl | [1024,) | -0.03097 | 0.00115 | -0.03322 | -0.02873 | 199 | 199/199 |
| gga4_eq-uni4 | nll | all | -0.01201 | 0.00055 | -0.01310 | -0.01093 | 200 | 193/200 |
| gga4_eq-uni4 | nll | [0,256) | +0.00364 | 0.00054 | +0.00258 | +0.00470 | 200 | 56/200 |
| gga4_eq-uni4 | nll | [256,1024) | -0.00482 | 0.00058 | -0.00597 | -0.00368 | 200 | 144/200 |
| gga4_eq-uni4 | nll | [1024,) | -0.02150 | 0.00095 | -0.02336 | -0.01963 | 199 | 194/199 |
| gga4_eq-uni4 | kl | all | -0.01926 | 0.00066 | -0.02055 | -0.01798 | 200 | 200/200 |
| gga4_eq-uni4 | kl | [0,256) | +0.00096 | 0.00028 | +0.00041 | +0.00151 | 200 | 75/200 |
| gga4_eq-uni4 | kl | [256,1024) | -0.01050 | 0.00055 | -0.01158 | -0.00943 | 200 | 188/200 |
| gga4_eq-uni4 | kl | [1024,) | -0.03103 | 0.00114 | -0.03327 | -0.02880 | 199 | 198/199 |
| gga4-uni4p | nll | all | -0.00576 | 0.00043 | -0.00660 | -0.00491 | 200 | 167/200 |
| gga4-uni4p | nll | [0,256) | +0.00476 | 0.00052 | +0.00374 | +0.00577 | 200 | 47/200 |
| gga4-uni4p | nll | [256,1024) | -0.00090 | 0.00050 | -0.00188 | +0.00007 | 200 | 116/200 |
| gga4-uni4p | nll | [1024,) | -0.01217 | 0.00071 | -0.01356 | -0.01078 | 199 | 181/199 |
| gga4-uni4p | kl | all | -0.01237 | 0.00048 | -0.01332 | -0.01143 | 200 | 198/200 |
| gga4-uni4p | kl | [0,256) | +0.00211 | 0.00025 | +0.00162 | +0.00259 | 200 | 41/200 |
| gga4-uni4p | kl | [256,1024) | -0.00633 | 0.00045 | -0.00722 | -0.00544 | 200 | 176/200 |
| gga4-uni4p | kl | [1024,) | -0.02059 | 0.00081 | -0.02218 | -0.01901 | 199 | 197/199 |
| uni4-naive4 | nll | all | +nan | nan | +nan | +nan | 200 | 193/200 |
| uni4-naive4 | nll | [0,256) | +nan | nan | +nan | +nan | 200 | 198/200 |
| uni4-naive4 | nll | [256,1024) | +nan | nan | +nan | +nan | 200 | 196/200 |
| uni4-naive4 | nll | [1024,) | +nan | nan | +nan | +nan | 199 | 192/199 |
| uni4-naive4 | kl | all | +nan | nan | +nan | +nan | 200 | 193/200 |
| uni4-naive4 | kl | [0,256) | +nan | nan | +nan | +nan | 200 | 198/200 |
| uni4-naive4 | kl | [256,1024) | +nan | nan | +nan | +nan | 200 | 196/200 |
| uni4-naive4 | kl | [1024,) | +nan | nan | +nan | +nan | 199 | 192/199 |
| gga6-uni6 | nll | all | -0.00472 | 0.00016 | -0.00504 | -0.00440 | 200 | 197/200 |
| gga6-uni6 | nll | [0,256) | -0.00014 | 0.00014 | -0.00042 | +0.00014 | 200 | 115/200 |
| gga6-uni6 | nll | [256,1024) | -0.00306 | 0.00016 | -0.00339 | -0.00274 | 200 | 186/200 |
| gga6-uni6 | nll | [1024,) | -0.00714 | 0.00027 | -0.00767 | -0.00660 | 199 | 197/199 |
| gga6-uni6 | kl | all | -0.00470 | 0.00012 | -0.00493 | -0.00447 | 200 | 200/200 |
| gga6-uni6 | kl | [0,256) | -0.00061 | 0.00003 | -0.00066 | -0.00056 | 200 | 194/200 |
| gga6-uni6 | kl | [256,1024) | -0.00305 | 0.00009 | -0.00322 | -0.00288 | 200 | 200/200 |
| gga6-uni6 | kl | [1024,) | -0.00700 | 0.00020 | -0.00738 | -0.00661 | 199 | 199/199 |
| gga6_eq-uni6 | nll | all | -0.00457 | 0.00016 | -0.00489 | -0.00426 | 200 | 197/200 |
| gga6_eq-uni6 | nll | [0,256) | -0.00014 | 0.00014 | -0.00040 | +0.00013 | 200 | 111/200 |
| gga6_eq-uni6 | nll | [256,1024) | -0.00296 | 0.00016 | -0.00328 | -0.00265 | 200 | 181/200 |
| gga6_eq-uni6 | nll | [1024,) | -0.00692 | 0.00027 | -0.00745 | -0.00639 | 199 | 197/199 |
| gga6_eq-uni6 | kl | all | -0.00456 | 0.00012 | -0.00479 | -0.00434 | 200 | 200/200 |
| gga6_eq-uni6 | kl | [0,256) | -0.00061 | 0.00003 | -0.00066 | -0.00055 | 200 | 192/200 |
| gga6_eq-uni6 | kl | [256,1024) | -0.00298 | 0.00009 | -0.00315 | -0.00282 | 200 | 200/200 |
| gga6_eq-uni6 | kl | [1024,) | -0.00678 | 0.00019 | -0.00715 | -0.00640 | 199 | 199/199 |
| gga6-uni6p | nll | all | -0.00383 | 0.00015 | -0.00413 | -0.00353 | 200 | 193/200 |
| gga6-uni6p | nll | [0,256) | +0.00003 | 0.00013 | -0.00023 | +0.00028 | 200 | 98/200 |
| gga6-uni6p | nll | [256,1024) | -0.00257 | 0.00015 | -0.00287 | -0.00227 | 200 | 186/200 |
| gga6-uni6p | nll | [1024,) | -0.00575 | 0.00025 | -0.00625 | -0.00526 | 199 | 194/199 |
| gga6-uni6p | kl | all | -0.00360 | 0.00009 | -0.00377 | -0.00342 | 200 | 200/200 |
| gga6-uni6p | kl | [0,256) | -0.00044 | 0.00002 | -0.00049 | -0.00040 | 200 | 190/200 |
| gga6-uni6p | kl | [256,1024) | -0.00241 | 0.00007 | -0.00255 | -0.00227 | 200 | 200/200 |
| gga6-uni6p | kl | [1024,) | -0.00531 | 0.00015 | -0.00560 | -0.00502 | 199 | 199/199 |

### Free-running MATH-500 (thinking off, greedy; 200 items)

| arm | acc | mean len | finished | repetition | length_cap | no_answer | wrong_answer |
|---|---|---|---|---|---|---|---|
| fp | 0.760 | 899 | 0.775 | 0 | 45 | 0 | 3 |
| naive4 | 0.005 | 1536 | 0.005 | 73 | 125 | 0 | 1 |
| uni4 | 0.675 | 1011 | 0.690 | 0 | 62 | 0 | 3 |
| uni4p | 0.680 | 994 | 0.695 | 0 | 61 | 0 | 3 |
| gga4_eq | 0.700 | 954 | 0.730 | 0 | 54 | 3 | 3 |
| gga4 | 0.720 | 952 | 0.745 | 0 | 51 | 2 | 3 |
| uni6 | 0.745 | 930 | 0.765 | 0 | 47 | 0 | 4 |
| uni6p | 0.705 | 934 | 0.730 | 0 | 54 | 0 | 5 |
| gga6_eq | 0.735 | 907 | 0.755 | 0 | 49 | 0 | 4 |
| gga6 | 0.740 | 924 | 0.750 | 0 | 50 | 0 | 2 |

| pair | acc diff | SE | n | len diff | wins/losses (correct) |
|---|---|---|---|---|---|
| gga4-uni4 | +0.045 | 0.023 | 200 | -58.8 | 15/6 |
| gga4_eq-uni4 | +0.025 | 0.025 | 200 | -57.4 | 15/10 |
| gga4-uni4p | +0.040 | 0.024 | 200 | -41.6 | 16/8 |
| uni4-naive4 | +0.670 | 0.033 | 200 | -524.9 | 134/0 |
| gga6-uni6 | -0.005 | 0.019 | 200 | -5.8 | 7/8 |
| gga6_eq-uni6 | -0.010 | 0.019 | 200 | -22.2 | 6/8 |
| gga6-uni6p | +0.035 | 0.021 | 200 | -10.2 | 12/5 |

### Synthetic lookups (200 prompts; lengths [4096, 8192, 16384])

| arm | acc all | acc 4096 | acc 8192 | acc 16384 | wrong_rec | malformed | splice | answer NLL | margin |
|---|---|---|---|---|---|---|---|---|---|
| fp | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.025 | 7.01 |
| naive4 | 0.615 | 0.672 | 0.657 | 0.515 | 13 | 61 | 3 | nan | nan |
| uni4 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.016 | 7.36 |
| uni4p | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.018 | 7.42 |
| gga4_eq | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.013 | 8.08 |
| gga4 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.012 | 8.11 |
| uni6 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.023 | 7.05 |
| uni6p | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.023 | 7.05 |
| gga6_eq | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.022 | 7.14 |
| gga6 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0.023 | 7.10 |

| pair | NLL diff | SE | n | acc diff | NLL diff 4096 | NLL diff 8192 | NLL diff 16384 |
|---|---|---|---|---|---|---|---|
| gga4-uni4 | -0.0043 | 0.0012 | 200 | +0.000 | -0.0039 | -0.0043 | -0.0048 |
| gga4_eq-uni4 | -0.0033 | 0.0010 | 200 | +0.000 | -0.0029 | -0.0030 | -0.0040 |
| gga4-uni4p | -0.0063 | 0.0024 | 200 | +0.000 | -0.0035 | -0.0042 | -0.0111 |
| uni4-naive4 | +nan | nan | 200 | +0.385 | -1.7447 | +nan | -2.5788 |
| gga6-uni6 | -0.0003 | 0.0006 | 200 | +0.000 | -0.0010 | -0.0010 | +0.0011 |
| gga6_eq-uni6 | -0.0007 | 0.0005 | 200 | +0.000 | -0.0012 | -0.0015 | +0.0006 |
| gga6-uni6p | -0.0004 | 0.0005 | 200 | +0.000 | -0.0005 | -0.0013 | +0.0006 |

### Extra breakdowns and quoted examples (results/examples.md, from code/examples.py)
- naive4 tf: 7/200 non-finite nll (a target token with prob 0); finite mean 1.3635 over 193
- naive4 lookup: 1/200 non-finite nll (a target token with prob 0); finite mean 2.0515 over 199
- uni4 - naive4 tf NLL over finite items: -1.2028 (SE 0.0186, n 193)

### Free-running accuracy by level

| level | n | fp | uni4 | uni4p | gga4_eq | gga4 | uni6 | uni6p | gga6_eq | gga6 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 17 | 0.88 | 0.88 | 0.88 | 0.88 | 0.94 | 0.88 | 0.88 | 0.88 | 0.88 |
| 2 | 31 | 0.97 | 0.94 | 0.94 | 0.97 | 0.97 | 0.97 | 0.97 | 0.94 | 0.97 |
| 3 | 41 | 0.88 | 0.85 | 0.80 | 0.85 | 0.90 | 0.85 | 0.85 | 0.88 | 0.90 |
| 4 | 55 | 0.76 | 0.62 | 0.67 | 0.67 | 0.64 | 0.76 | 0.71 | 0.73 | 0.76 |
| 5 | 56 | 0.52 | 0.39 | 0.39 | 0.41 | 0.46 | 0.48 | 0.39 | 0.48 | 0.43 |

### Free-running accuracy by subject

| subject | n | fp | uni4 | uni4p | gga4_eq | gga4 | uni6 | uni6p | gga6_eq | gga6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Algebra | 49 | 0.98 | 0.92 | 0.92 | 0.90 | 0.88 | 0.98 | 0.92 | 0.98 | 0.96 |
| Counting & Probability | 19 | 0.74 | 0.58 | 0.63 | 0.58 | 0.68 | 0.68 | 0.63 | 0.68 | 0.63 |
| Geometry | 15 | 0.53 | 0.47 | 0.53 | 0.53 | 0.47 | 0.47 | 0.53 | 0.53 | 0.53 |
| Intermediate Algebra | 35 | 0.51 | 0.37 | 0.34 | 0.40 | 0.49 | 0.49 | 0.43 | 0.46 | 0.54 |
| Number Theory | 24 | 0.96 | 0.88 | 0.92 | 0.83 | 0.88 | 0.92 | 0.88 | 0.83 | 0.92 |
| Prealgebra | 34 | 0.82 | 0.76 | 0.76 | 0.88 | 0.85 | 0.82 | 0.82 | 0.82 | 0.82 |
| Precalculus | 24 | 0.54 | 0.50 | 0.46 | 0.54 | 0.58 | 0.58 | 0.50 | 0.58 | 0.50 |

### Teacher-forced gga4-uni4 NLL by trace length (n_tok)

| n_tok bin | n | mean diff | gga4 better |
|---|---|---|---|
| [0,1024) | 1 | -0.0024 | 1/1 |
| [1024,2048) | 21 | -0.0104 | 21/21 |
| [2048,1000000000) | 178 | -0.0119 | 168/178 |

### Free-running gga4 vs uni4: transitions and examples

- (uni4 ftype -> gga4 ftype) counts where they differ: correct->length_cap: 3, correct->no_answer: 2, correct->wrong_answer: 1, length_cap->correct: 13, length_cap->wrong_answer: 1, wrong_answer->correct: 2
- **win** idx 17 (Precalculus, L4), gold `\pi`:
  - gga4: pred `\pi`, correct, 855 tok, tf NLL 0.2515, KL 0.0287: "The smallest positive value in this sequence is when $k=0$.  Thus, the smallest possible positive value for $c$ is $\pi$.  ### Conclusion  The function is $y = 2\sin(3x + c) + 1$. From the graph/code, the phase shift corresponds to an argument of $3x + \pi$. The general solution for the phase constant is $c = \pi + 2k\pi$. The smallest positive value occurs at $k=0$, giving $c = \pi$.  \boxed{\pi}"
  - uni4: pred `None`, length_cap, 1536 tok, tf NLL 0.2601, KL 0.0423: " $x=0$, $y' = 6 \cos(c)$. From the graph, at $x=0$, the function is at the midline ($y=1$). Is it increasing or decreasing? Looking at the code's function $f(x) = 2\sin(3x + \pi) + 1$: $f(0) = 1$. $f'(0) = 6\cos(\pi) = -6$. So the function is decreasing at $x=0$. In the provided graph, at $x=0$, the curve is at $y=1$. Since the sine wave goes from a minimum at $x=-\frac{\pi}{2}$ (where $3(-\frac{\"
- **win** idx 378 (Prealgebra, L3), gold `3`:
  - gga4: pred `3`, correct, 876 tok, tf NLL 0.0887, KL 0.0112: "4$ (i.e., 2, 3, 5, 7).       - Not divisible by 2 (odd).       - Sum of digits $7+1=8$, not divisible by 3.       - Doesn't end in 0 or 5, not divisible by 5.       - $71 = 7 \times 10 + 1$, not divisible by 7.       - **71 is prime**.     - **80**: Even number. Not prime.  4.  **Count the primes found**:     The prime numbers identified are 17, 53, and 71.     There are 3 such numbers.  \boxed{3}"
  - uni4: pred `2`, wrong_answer, 1005 tok, tf NLL 0.0991, KL 0.0291: " Not divisible by 2 (odd).       - Sum of digits $7+1=8$, not divisible by 3.       - Doesn't end in 0 or 5, so not divisible by 5.       - $71 \div 7 \approx 10.14$, not an integer.       - Therefore, 71 is a prime number.     - **80**: Divisible by 2 and 5. Not prime.  5.  **Count the primes found**:     The prime numbers identified are 17 and 71.     There are exactly 2 such numbers.  \boxed{2}"
- **loss** idx 242 (Algebra, L5), gold `\$32,\!348`:
  - gga4: pred `32277`, wrong_answer, 532 tok, tf NLL 0.1772, KL 0.0230: "= 24000 \times (1.01)^{30} $$  **Step 4: Calculate the value.** First, calculate $(1.01)^{30}$: $$ (1.01)^{30} \approx 1.34488901 $$  Now, multiply by the principal: $$ A \approx 24000 \times 1.34488901 $$ $$ A \approx 32277.33624 $$  **Step 5: Round to the nearest whole number.** The calculated value is approximately $32,277.34$. Rounding to the nearest whole number gives $32,277$.  \boxed{32277}"
  - uni4: pred `32348`, correct, 531 tok, tf NLL 0.1965, KL 0.0491: "1)^{30} \approx 1.3478489$$  Now, multiply by the principal: $$A = 24000 \times 1.3478489$$ $$A \approx 32348.3744$$  **Step 5: Round to the nearest whole number.** The calculated value is approximately $32,348.37$. Rounding to the nearest whole number gives $32,348$.  **Conclusion:** The total number of dollars in the investment at the end of five years is approximately $\$32,348$.  \boxed{32348}"

### Free-running gga6 vs uni6: transitions and examples

- (uni6 ftype -> gga6 ftype) counts where they differ: correct->length_cap: 8, length_cap->correct: 6, wrong_answer->correct: 1, wrong_answer->length_cap: 1
- **win** idx 108 (Intermediate Algebra, L3), gold `2`:
  - gga6: pred `2`, correct, 1296 tok, tf NLL 0.1357, KL 0.0017: "is are at $(\pm 1/\sqrt{2}, 0)$. The circle centered at origin with radius $R = 1/\sqrt{2}$ passes through the foci and the vertices on the x-axis. The tangent to the ellipse at $(\pm 1/\sqrt{2}, 0)$ is vertical ($x = \pm 1/\sqrt{2}$). The tangent to the circle at $(\pm 1/\sqrt{2}, 0)$ is also vertical. Thus, the circle is tangent to the ellipse at these two points. The condition holds.  \boxed{2}"
  - uni6: pred `None`, length_cap, 1536 tok, tf NLL 0.1460, KL 0.0073: "e must ensure that the circle is indeed *tangent* to the ellipse at these points, not just intersecting. With $k=2$, the ellipse is $\frac{x^2}{1/2} + y^2 = 1$, or $2x^2 + y^2 = 1$. The foci are at $c = \sqrt{1 - 1/2} = \frac{1}{\sqrt{2}}$. So $F_1(0, \frac{1}{\sqrt{2}})$ and $F_2(0, -\frac{1}{\sqrt{2}})$. The circle passes through the foci and has center $(0,0)$. Its radius is $R = c = \frac{1}{\"
- **win** idx 89 (Number Theory, L4), gold `21`:
  - gga6: pred `21`, correct, 1327 tok, tf NLL 0.1013, KL 0.0010: " 50 = 1050$, $21 \times 9 = 189$; $2100+1050+189 = 3339$) - $2961 \div 21$: $2961 = 21 \times 141$. (Correct, $21 \times 140 = 2940$, $2961-2940=21$) - $1491 \div 21$: $1491 = 21 \times 71$. (Correct, $21 \times 70 = 1470$, $1491-1470=21$)  Since the GCD of the first two is $63$, and the GCD of $63$ and the third number is $21$, the greatest common divisor of all three numbers is $21$.  \boxed{21}"
  - uni6: pred `None`, length_cap, 1536 tok, tf NLL 0.1035, KL 0.0042: "ctorize 2961**:     Sum of digits: $2+9+6+1 = 18$. Divisible by $9$.     $2961 \div 9 = 329$.     $329 \div 7 = 47$.     So, $2961 = 9 \times 7 \times 47 = 3^2 \times 7 \times 47$.  3.  **Factorize 1491**:     Sum of digits: $1+4+9+1 = 15$. Divisible by $3$.     $1491 \div 3 = 497$.     $497 \div 7 = 71$.     So, $1491 = 3 \times 7 \times 71$.  **Find the common factors:** -   $3339 = 3^2 \times 7"
- **loss** idx 26 (Counting & Probability, L5), gold `144`:
  - gga6: pred `None`, length_cap, 1536 tok, tf NLL 0.1699, KL 0.0019: "ndition "R and T sit next to each other" means they are adjacent.     If we have the block $R-P-T$, R and T are at the ends of the block. They are not adjacent unless the block wraps around or there are only 3 people. With 7 people, R and T are separated by P. Thus, it is impossible for all three pairs to be adjacent simultaneously in a linear arrangement of a block.     So $|S_1 \cap S_2 \cap S_3"
  - uni6: pred `144`, correct, 1032 tok, tf NLL 0.1744, KL 0.0089: "tes 4 slots. We need to place 3 restricted people such that no two are adjacent. Since the slots are separated by the non-restricted people, placing one person in each slot ensures no adjacency. 3. We need to choose 3 slots out of 4: $\binom{4}{3} = 4$ ways. 4. Arrange the 3 restricted people in the chosen slots: $3! = 6$ ways. 5. Total = $6 \times 4 \times 6 = 144$.  The logic holds.  \boxed{144}"

### Lookups: margin and p(gold first token), by length

| arm | margin 4096 | p_gold 4096 | margin 8192 | p_gold 8192 | margin 16384 | p_gold 16384 | min margin |
|---|---|---|---|---|---|---|---|
| fp | 7.44 | 0.9809 | 6.88 | 0.9785 | 6.70 | 0.9705 | 0.62 |
| uni4 | 7.69 | 0.9856 | 7.23 | 0.9848 | 7.16 | 0.9834 | 1.75 |
| uni4p | 7.76 | 0.9860 | 7.31 | 0.9848 | 7.20 | 0.9783 | 0.88 |
| gga4_eq | 8.46 | 0.9884 | 8.00 | 0.9877 | 7.77 | 0.9873 | 2.25 |
| gga4 | 8.41 | 0.9892 | 8.06 | 0.9889 | 7.86 | 0.9880 | 3.12 |
| uni6 | 7.44 | 0.9822 | 6.92 | 0.9789 | 6.77 | 0.9729 | 1.00 |
| uni6p | 7.47 | 0.9827 | 6.89 | 0.9786 | 6.78 | 0.9725 | 0.88 |
| gga6_eq | 7.56 | 0.9833 | 6.98 | 0.9803 | 6.88 | 0.9726 | 0.88 |
| gga6 | 7.53 | 0.9832 | 6.95 | 0.9799 | 6.81 | 0.9722 | 0.75 |
| naive4 | 2.48 | 0.5178 | nan | nan | 1.46 | 0.4244 | -8.75 |
- **gga4 best vs uni4** s490491-9 L4096, gold `gray crab`: gga4 " gray crab." nll 0.0396 margin 3.38; uni4 " gray crab." nll 0.1841 margin 1.75; naive4 " gray crab." (correct)
- **gga4 worst vs uni4** s490491-185 L16384, gold `frozen horse`: gga4 " frozen horse." nll 0.0424 margin 3.38; uni4 " frozen horse." nll 0.0108 margin 5.12; naive4 " frozened horse." (malformed)
- naive4 malformed s490491-12 L4096, gold `sharp bee`: " not mentioned in the text provided" margin 0.1875
- naive4 malformed s490491-18 L4096, gold `young horse`: " not present in the text." margin 0.8125
- naive4 gen repetition idx 17: "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"

## Deviations from the prereg
1. Endpoint: the prereg allows "the closest we can run". The paper's endpoint (7 tasks, sampling, ≤ 100K tokens, SGLang) became three substitutes:
   - teacher-forced FP thinking traces ≤ 2048 tokens: most traces hit the 2048 cap, so this covers the first 2K decode steps of long reasoning
   - free greedy generation, thinking off, ≤ 1536 tokens
   - synthetic lookups
   The win / kill rows compare gga4 and uni4 on the traces, as the prereg names them (NLL, 4 bits).
2. Model: Qwen3.5-4B only. The paper also runs 9B, which the budget does not cover. The "model" breakdown factor therefore has one level.
3. Quantizer: STEP-style, reimplemented from the paper text, with these fill-ins: c init, 2 refinements, INT2 levels {±1, ±3}. The paper's kernels are not available. The same quantizer is used for every allocation arm.
4. "Uniform at equal state bytes": the registered pair is gga4 vs uni4 at equal NOMINAL budget, the paper's accounting (pivots replace INT8 heads). gga4 stores 32 FP16 heads, so it has about 8% more code bits than uni4. Two arms bracket this:
   - gga4_eq: exactly equal code bytes
   - uni4p: uniform with gga4's 32 pivots, slightly more bytes than gga4
5. Attention: sdpa on RTXPro6000 (no FA2 in the tf5 image). GDN and conv run on the torch reference paths. Every arm is in the same job and batch, so the backend is identical across arms.
6. STEPQuant's own allocation (the paper's allocation-only comparator) is not run. The prereg's comparator is uniform.

## Problems / what a fix round needs
- exec_3: none. The audit_1 blocking finding (n = 1 in the decision rows) is fixed by the v2 per-item contract above.
- Earlier (exec_2): none. Every shard ended EXIT 0, finalize passed (200 items per phase), and score.py reported no problems.

## Cleanup
- exec_5: created no temporary files. Nothing on /SSD/actquant_rloop/E-0049 (not recreated), Slurm or /home1.
  - Left on purpose: results/calib/w.pt (393 KB), which the running jobs and any rerun need.
  - Also left: results/smoke/tf_bm, finalize_bm.log and the v2 copies, which smoke.md cites. The six running jobs write to results/tf_bm and results/logs.
  - The old code/launch.sh (gs15 tools path, exec_1) is kept as the record of the original full run.
- exec_3: created only the temporary log results/tmp_smoke_fin.log (< 10 KB) and deleted it. Nothing on gs15, Slurm or under /login2-data/leesangjun. The v1 files are kept on purpose, because the audit cites the v1 contract.
- exec_2 (2026-12-09) deleted:
  - with tools/gs15/clean.sh E-0049: gs15 /SSD/actquant_rloop/E-0049 (509 MB, which included HOME/.local with math_verify) and the containers aqrl_E-0049_E-0049-full-s0..s5
- exec_2 created no temporary files; nothing on the Slurm side or in /login2-data/leesangjun.
- exec_1 had already deleted:
  - results/tmp
  - results/smoke_v1
  - the gs15 smoke containers and the gs15 copy of the smoke results
- Left on purpose:
  - gs15 /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B (shared model copy): the win action (C-0146 decisive prereg on this model) and E-0047's note need it. Delete it when no open experiment uses Qwen3.5-4B.
  - results/: calib (alloc.json, which has per-head cost and bits, and w.pt), trace/tf/gen/lookup shard rows, per_unit.jsonl, outputs.jsonl, metrics.json, summary.md, examples.md, finalize.log, finalize.done, logs, smoke, data. The report and the audit cite all of them.

## Byte-matched rescore (12-09, PI; figures from verdict.json and audit_3.md)
- Registered rows now read gga4_bm - uni4 at 4.2500 bits/value incl. scales and FP16 pivots: trace NLL +0.006959,
  95% [+0.005817, +0.008101] (analytic, audit), n 200 -> KILL; audit_3 pass, verdict kill.
- Breakdown (audit_3): both trace-length groups cross the kill threshold; the loss sits in the first 1,024 tokens; from
  token 1024 on the difference is -0.00012 [-0.00188, +0.00165].
- No-pivot GGA at the same byte cap beats uniform: -0.00862 [-0.00965, -0.00759] and beats pivoted GGA on 200/200 items
  (not registered): the paper's 32 FP16 pivots, charged at their stored width, cost more than the allocation gains.
- Not measured for the byte-matched arms: free-generation accuracy and lookups (answer-quality effects undetermined).
