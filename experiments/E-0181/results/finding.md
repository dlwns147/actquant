# E-0181 finding: cheap quad dither state kernel (Qwen3.5-4B GatedDeltaNet, 2-bit state heads), gs15 GPU 1

## Answer
1. **Bit-identity with the psi table was NOT reached and was not reached by any variant I built; the cause is found as the most consistent explanation (probe kernels and a torch model reproduce the fusion pattern, but I did not prove that no build could match).** It is not psi, not the hash, not the table load. Any change to the integer side of the kernel moves the compiler's decisions on how the fp32 multiply-add pairs of the reductions are evaluated (a `t = sum_k(k*x)` column sum in the table build equals `fma(k0, x0, RN(k1*x1))` in 100 % of 77,824 columns, while in the baseline build it is fused in columns 0-16 of every 32-column block and plain in columns 17-31), so a different build gives a different 1-ulp pattern in O' (about 2-8 % of elements, up to a few ulp). Layout of the reduction operand was a second, separate cause for the first table build (spt[1,4] vs spt[1,1] order [0,1]); a transposed table plus a runtime stride (`PS`, `do_not_specialize`) made all 21 `tt.reduce` operand layouts identical to the baseline and the sums still differ.
2. **A non-identical candidate (R2H) meets the kernel target.** psi replaced by an additive lattice (per-row term + per-column term, one add per element), d from mantissa bits (no int-to-float convert), y = x/(rr c) by two reciprocal products, level index computed directly. State kernels (24 layers, 256 rows, GPU 1): rtn 17.02 ms, quad 27.74 ms, **R2H 18.60 ms = +9.3 % over rtn** (3 of 4 passes; the 4th pass 18.01, +5.9 %), quad +63 %.
3. **Engine, warm: R2H first-30-s rate 6,258 tok/s = 97.3 % of rtn (6,432) and above the 6,000 bar; 300 s window 4,390 vs rtn 4,675 and quad 3,788.** The sustained 300 s window stays below 6,000 for every codec including rtn (fixed mix, live rows fall 256 -> ~190).
4. **Accuracy: frozen rule on the 200-item PoC says REJECT (R2H 77.5 % vs quad 80.5 %, -3.0 pp [-8.0, +2.0]); the controls show the PoC difference is within the sensitivity of the measurement (equal-length generations were jointly capped, so the controls do not prove it is pure noise), and an extended disjoint set shows no loss (+2.9 pp [-0.1, +5.9] on 730 MATH).** Details in items 5-6. Per your rule I report the frozen outcome as reject; I do not claim "quality-preserving" from the frozen set.

## 1. Cause of the table 1-ulp discrepancy (A)
| step | evidence |
|---|---|
| E-0171 table build H differs from final in O' | reproduced: 3.4-6.4 M of ~79.7 M active O' elements (earlier text said ~46 M; the denominator was wrong) differ at step 0 on layers 0/5 (class 2, DM 1), maxabs 4.8e-7 |
| decoded x is identical | probe kernels (CHK 2 stores x), layer 5, 33.5 M elements: 0 differ; k, and k*x products also 0 differ |
| the column sum t differs | probe CHK 3 stores t: 39,437 of 155,648 columns differ (25 %), every k of such a column differs |
| reduction operand layouts | `redlayout.py` on the ttgir: table build H has spt[1,4]/order[1,0] for two of 21 `tt.reduce` (the 128x32 ones), baseline spt[1,1]/order[0,1]; the transposed table H2 (+ runtime stride) makes all 21 equal. t still differs. |
| model of the sum | with products from the probe (exact in f64), the plain tree "r0 + r1 per lane, butterfly 16,8,4,2,1, warps" matches neither build fully (plain: 28 % of baseline columns mismatch), whereas `RN(k0*x0 + RN(k1*x1))` (fused) matches the table build in 100 % (0 of 77,824 columns differ) and the baseline in a column-pattern: fused in columns j mod 32 in 0..16, plain in 17..31 (per-column match rates 1.0 / 0.4-0.5 flip at column 17, 49, 81, 113) |
| PTX / flags | PTX arithmetic is all `.rn`; explicit `fma` only at the Markstein line; `--fmad=false` is passed; cubin FFMA counts differ by 159 (more FMUL+FADD pairs fused in the table build: FMUL -159, FADD -159, FFMA +159); cuobjdump SASS has no FFMA2/FMUL2. So the contraction happens below the PTX arithmetic (ptxas / packed f32x2 lowering) and its pattern depends on the surrounding code. |
| other builds | engine digests: baseline c088907d... (reproduced), E-0171 table 66ebd23c..., my transposed table d20e0a8c..., R2H 799947bb...: every integer-side change gives a different digest |
E-0171's earlier test "mul+add with enable_fp_fusion=False gives 0 differences" used a trivial kernel; it does not transfer to the packed f32x2 path of this kernel. **Per-row phase hoisting** was kept per row in R2H (t = TT[r] per program).
Bit-identity result: none of the table builds (E-0171 H, my H2) equals c088907d...; mixed-counter kernel comparisons are therefore moot for them; for R2H see item 3.

## 2. Speed (C). GPU 1 alone (other executor used GPU 0 at 97 % and someone GPU 2 at 79 %; same node)
Kernel, ms per decode step, 24 layers x 256 rows, median of 20, passes in `results/out/kb*.json`:
| build | ms | vs rtn | added bytes | added ops/element (static PTX count, class-2 kernel / 64) | spills |
|---|---|---|---|---|---|
| rtn (E-0171 final) | 17.02 | 0 | 0 | 0 | 68 |
| quad (E-0171 final) | 27.74 | +63 % | 0 (+96 B/row TT counters as E-0170) | 60.2 | 152 |
| quad + psi table, transposed H2 (same codec) | 23.97 | +41 % | 100.7 MB global constant | n/a | 80 |
| one-round hash (H1) | 25.45 | +50 % | 0 | n/a | |
| psi = key*golden (L1) | 22.8 | +34 % | 0 | n/a | |
| R2 lattice psi only | 21.06 | +24 % | 0 | n/a | |
| + reciprocal-product y (R2D) | 19.3 / 18.7 | +13.4 % | 0 | n/a | |
| + bit-trick d (E), direct level (F) | 19.03 | +11.8 % | 0 | | |
| G (half-scaled exact algebra) | 18.73 | +10.1 % | 0 | | |
| **R2H** (G + zero factors folded into reciprocals) | **18.60** (18.01 in pass 4) | **+9.3 %** | **0** | **8.4** | 70 |
Engine (`tp_mix512`, seed 169000, 256 items, graph on, chunk path, warm; a/b = two passes; 300 s window and first 30 s after warm-up):
| | window tok/s a / b | first interval tok/s a / b | decode step ms |
|---|---|---|---|
| rtn | 4,667 / 4,675 | 6,427 / 6,432 | 39.8 |
| quad | 3,794 / 3,788 | 5,164 / 5,172 | 49.5 |
| R2H | 3,513 (cold compile in window) / 4,390 | 6,195 / 6,258 | 41.3 / 40.9 |
Targets reported separately: **kernel target (state kernel <= +10 % over rtn): met by R2H (+9.3 %), not by any bit-identical build (best +41 %)**. **6,000 tok/s deployment gate: met in the first full-batch interval (R2H 6,258, rtn 6,432, quad 5,172), not met by the 300 s sustained window for any codec (rtn 4,675).** The kernel floor with psi = key (no hash, old chain) was 20.9-21.6 ms: the hash is only part of quad's cost; the per-element IEEE division of the dither level, the int-to-float converts and the clamp chain are the rest.

## 3. Correctness of R2H and codec checks
- Codec: psi(layer, head, i, j) = (layer*64+head)*0x9E3779B9 + i*0xC13FA9A9 + j*0x91E10DA5 mod 2^32 (R2 lattice constants 1/rho^2, 1/rho for the plastic number), P_t = t^2 phi + t psi, d = (P >> 9) 2^-23 - 1/2 (23 bits), y = (x (rr^-1)) (c^-1) instead of x/(rr c) (0 where rr or c is 0).
- Kernel semantic check against the torch formulas with MIXED per-row encode counters (0, 1, 2, 3, 127, 128, 1000, 65535, 65536, 2^20+3, 2^31-1, 2^31+5, 2^32-2, 2^32-1 and others), layers 5 and 17, 64 rows: decode bitwise unequal 0 of 19.9 M / 31.5 M values; encode code mismatches 0 of 19.9 M / 31.5 M (`chk181.py`).
- Engine 8-item digest (256 steps, chunk path): R2H 799947bb... (differs as designed); baseline reproduced c088907d... in the E-0181 tree.
- Forced replay (E-0170 `dith170.py` extended, T=512, 24 layers, 491 width-2 heads), reduction of relative squared state error vs rtn at t = 255 / 511:
| | Zebra (cap_a) | DeepScaleR (cap_c24) |
|---|---|---|
| quad (hash) | 23.8 / 29.2 % | 21.6 / 30.1 % |
| R2H codec (arm r2e) | 24.3 / 28.8 % (0.3920 / 0.4044) | 21.9 / 30.2 % (0.4022 / 0.4303) |
| R2 only, one-round hash, L1 | 24.3/29.0, 23.0/28.3, 24.5/29.1 | 22.1/30.2, 20.5/29.1, 21.8/29.9 |
Bar (>= 20 % below rtn at 255 and 511, both captures): R2H passes, margin as quad. At t = 63 R2H is -4.8 % worse than rtn on DeepScaleR (quad -5.1 %), same shape as E-0170.

## 4. PoC (200 MATH, E-0178 items, seed 162001, cap 16,384, HX1017 widths, K3, quad/PW, MF 512, GPU 1), paired by item, 95 % bootstrap (10k, seed 0)
Settings check: the quad rerun on the E-0181 tree (Markstein kernel, `eng`) reproduces E-0178's HX1017 row **exactly** (80.5 %, 0 of 200 item scores differ, same mean generation length 6,932.6), so the E-0178 quad rows are the valid paired baseline.
| arm | acc | cap | vs quad (E-0178 HX1017) | discordant (arm only / quad only) | items with identical length |
|---|---|---|---|---|---|
| quad | 80.5 | 15.5 | | | |
| quad rerun (E-0181 engine) | 80.5 | 15.5 | +0.0 [0, 0] | 0 / 0 | 200 |
| **R2H** | 77.5 | 17.5 | **-3.0 [-8.0, +2.0]** | 10 / 16 | 24 |
| R2G (same codec as R2H, other build) | 77.5 | 17.5 | -3.0 [-8.0, +2.0] | 10 / 16 | 24 (identical to R2H on all 200) |
| **control: quad + psi table (identical codec, fp rounding differs)** | 78.0 | 15.5 | **-2.5 [-8.0, +3.0]** | 12 / 17 | 22 |
**Frozen rule (reject if point < -2 pp or lower bound < -2.5 pp): R2H -> REJECT.** The same rule applied to the identical-codec table control also gives reject (-2.5), and in both only 22-24 of 200 generations keep their length: any fp perturbation makes the trajectories diverge, so the 200-item paired design cannot tell a codec change from a rounding change (CI half-width about 5 pp). R2H vs the table control: -0.5 pp [-6.5, +5.5] (19 / 20 discordant).

## 5. Extended set (NOT part of the frozen rule; disjoint items; same thresholds applied post hoc)
R2H on the 730 MATH items of E-0178's confirmation (seed 162001), paired with its hx_math_s1 rows: R2H 80.4 % vs quad 77.5 % (**+2.9 pp [-0.1, +5.9]**, 73 vs 52 discordant, cap 14.5 vs 16.4 %). Pooled 930 items: **+1.6 pp [-1.0, +4.2]**. With the frozen thresholds this would read quality-preserving (point >= -2, lower bound >= -2.5), but it was run after seeing the PoC and is labelled exploratory. MATH only, one seed; no ZebraLogic or RULER was run.

## Limits / what I did not do
- No bit-identical fast quad exists in this study; the table builds are exact-codec but not bit-equal and cost +41 % in the kernel.
- R2H changes the codec (psi lattice, 23-bit d, reciprocal-product y); the replay checks state error only; accuracy evidence is MATH only, one seed, with the frozen-rule outcome REJECT.
- Timing: GPU 1 alone but the node had other jobs on GPUs 0 and 2; kernel passes drift by up to 3 % between passes (pass 4 of several builds is lower); medians per pass are in `results/out/kb*.json`.
- ZebraLogic / RULER not rerun (the format-retention failure seen for B2 in E-0178 would show there).

## Files
`code/kernel/gdn126s_final.py` (baseline), `code/var/V_R2H.py` (candidate; also V_R2, V_R2D, V_R2E, V_R2F, V_R2G, V_H1, V_L1, V_K, H2, probes P*.py), `code/{redlayout,diag181,diag2_181,chk181,kbench181,dith181,ptxcount181,cmp181,cmp730_181}.py`, `code/stages/*181.sh`, `code/chain181{,b,c}.sh`, `results/out/` (kb*, ref181*, chk181*, hash, windows, gather181.json), `results/poc/` (scored rows without text, cmp181.json), `results/poc730/`.


## F5 follow-up (research review 1221-0345 F5): prefill codec fix and frozen non-inferiority run

**Prefill bug (independent check c1).** The torch-side prefill encode (piece ends, prompt end, `fit_dither`) used the old hash psi and 24-bit d while the kernel decoded with R2H, on 11/200 PoC and 32/730 extended prompts (those longer than 128 tokens). Fix: `dithlib170.py` and `d170.py` now apply R2H (psi lattice, 23-bit d, reciprocal-product y) on every encode path when `E181_CODEC=r2h`. The earlier PoC/extended R2H numbers (items 4-6) therefore partly used the old prefill and are superseded by the F5 run below. The seed label 172001 is score177's `172000+s` naming for launch seed 162001.
Verification (stage/join check, 8 Zebra items with prompts 854-1025 tokens = 7-9 pieces, 192 layer checks): join_values 64,356,352, join_differ 0; decode differ 0; step_big 0; enc_stage_differ 3 of 210.5 M (boundary roundings). `results/f5/join_check.txt`.

**Frozen rule** `results/frozen_rule_f5.md` (sha256 c78505d4fc1e54d17a5e85bfdbcd3f33696d1d6c1d799a138c72d4ba07b8f2fd, written before generation). Margin = 2 x paired SE of the 930-item MATH data = 2 x 1.321 = 2.64 pp. 8 runs (R2H/quad x 730 MATH / 546 Zebra x seeds 162001, 162002), same engine/MF 512/plan HX1017/cap 16,384, GPUs 3/4/5. Quad rerun is text-identical to E-0178's HX1017 rows in all 2,552 (item, seed) generations, so the quad arm is also E-0178's.

| task | outcome | R2H | quad | diff pp [95 % CI, item-paired, 10k] |
|---|---|---|---|---|
| MATH 730 | accuracy | 79.18 | 78.29 | +0.89 [-1.23, +3.01] |
| MATH | cap share | 15.48 | 15.68 | -0.21 [-1.92, +1.51] |
| MATH | finished accuracy | 93.68 | 92.85 | +0.83 [-0.71, +2.32] |
| Zebra 546 | accuracy | 85.44 | 85.90 | -0.46 [-2.29, +1.37] |
| Zebra | cap share | 12.00 | 12.27 | -0.27 [-1.65, +1.10] |
| Zebra | finished accuracy | 97.09 | 97.91 | -0.83 [-2.26, +0.62] |
| Zebra | solution retention (finished) | 97.29 | 98.02 | -0.72 [-2.09, +0.64] |

Verdict by the frozen rule: NON-INFERIOR on both tasks (all lower bounds > -2.64 pp, cap-share upper bounds < +2.64 pp). Caveat: the margin is wide relative to the 1-2 pp effects the project cares about; Zebra accuracy lower bound -2.29 is close to it. Files: `results/f5/{an.log,f5res.json,f5.log}`. R2H costs +9 % kernel time vs rtn (quad +63 %).
