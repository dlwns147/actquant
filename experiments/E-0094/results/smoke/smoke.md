# E-0094 smoke (exec_1, 2026-12-10)

## 0. CPU unit test of the scorer's position logic (done; `code/cputest94.py`, log `results/smoke/cputest94.log`)
Tiny random Qwen3 (3 layers, head_dim 128, fp32, CPU). Parallel sim94 compared with a token-by-token decode that applies the
engine85 cache rule step by step: prefill raw, prefill-region quantization, a K group after the step that completes it, and
V position p - R after step p. Unrotated fake_quant on both sides.
- Cases: prompts n = 300 / 100 / 129 (masks only when n > 128) x 6 components (K b2 g32 p32, K b3 g128 p0 (sink fk = 128),
  K b2 g64, V b2 g64 p48, V b4 g128, V b2 g32 p16), 260-420 generated tokens.
- Expected: per-token |log p_parallel - log p_stepwise| at fp32 noise. Tolerance 1e-4.
  Actual: max 9.5e-7 in 17 cases and 7.2e-5 in one (V b4 L2, n 300); |dNLL difference| <= 5e-8.
  The quantization effect being matched is 0.006-0.26 nats max per token. **PASS** (18 / 18).
- What it does not test: the production KIVI fake prefill, the Hadamard rotation and the triton decode kernels. The GPU
  check (1) covers them.

## 1. Registered scorer exactness check (GPU; pending, lane E-0094-s12main → `results/smoke/check/check.json`)
4 traces (the calibration traces with the longest prompts, all n > 128), first 400 generated tokens. 6 components:
W L9 down w2, W L30 q w3, K L4 b2 g32 p32, K L22 b3 g128 p0, V L13 b2 g64 p48, V L33 b4 g128 p16.
Pass if |dNLL_parallel - dNLL_decode| <= 0.001 nats/token for every (trace, component), and the fp16 sim path gives exactly 0.
Decode reference: engine93x fp (fp16 / W components), or engine93x fake restricted to the one (layer, part) (see check94.py doc).
Expected / actual / tolerance: filled in after the lane runs.

## 2. Calibration smoke (pending): 2 items, cap 256, B = 2 → `results/smoke/calib/`
## 3. Scorer smoke (pending): 2 traces, layer 35, every option → `results/smoke/score/L35.jsonl`

## Known-answer contrast
Not yet. It belongs to the MATH-500 production scorer (per_unit.jsonl / score.py), which is written in a later call after the
picks.

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0094):
d904629a68a9f1a1a63a90171d3415b0bc75f60279ec5496c3b637152cb6565e

## exec_2 (2026-12-10 16:35-17:10 UTC): exactness check on the engine93sp3 fake rule (sim94b vs fake93k3) — registered criterion FAILED; cause located
Code hash (code/, no __pycache__): 0641bda6cfd8ef89f0bcf8764f391caaf3d6824ecb20cf144697d74ed5e9f2e2 (lane runs used 4faaedfad71ec01e…; only diag94b.py added since).
- Smoke (M = 300, `check_b_smoke/check.json`): runs end to end; 16 / 24 pass; fp16 sim vs itself exactly 0; deferred masks taken on the two short-prompt rows.
- Registered check (M = 4096, 4 traces: n = 340, 277 (> 128) and 48, 125 (< 128, masks deferred), 6 components, `check_b/check.json`,
  per-token arrays `check_b/check_tokens.npz`):
  | check | expected | actual | tol | ok |
  |---|---|---|---|---|
  | fp16 sim vs itself | 0 exactly | 0 exactly, bitwise (4 / 4) | 0 | yes |
  | decode fp: fake93k3 (nothing selected) vs engine93x fp | (same) | max abs 0.0 | 0 | yes |
  | calib lp vs engine93x fp decode | (same) | max abs 0.0 | 0 | yes |
  | abs(dNLL_parallel - dNLL_decode), all 24 | <= 0.001 | 13 / 24 pass, max 0.00202 | 0.001 | **no** |
  | same at m = 400 / 1024 / 2048 (prefixes) | <= 0.001 | 4 / 11 / 9 pass, max 0.00503 / 0.00314 / 0.00291 | 0.001 | no |
- Diagnosis (`code/diag94b.py` -> `check_b/diag.{md,json}`): gap = (lp_fp_sim - lp_fp_dec) - (lp_q_sim - lp_q_dec).
  The fp16 term (sim fp vs decode fp) is -0.00027 / -0.00085 / -0.00135 / -0.00148 nats/token on the 4 traces; the quantized term
  |mean(lp_q_sim - lp_q_dec)| is <= 0.00097 in 24 / 24 rows (W rows included). The registered gap per row equals the trace's fp16
  term within the quantized term; it is negative in 23 / 24 rows, for W components (no cache rule) as for K / V.
- Known-answer contrast (identity check of the decomposition): trace 38, K L22 b3 g128 p16: fp term -0.00148, quantized term
  +0.00034 -> predicted registered gap -0.00182; measured -0.00181 (rounding).

## exec_3 (2026-12-10): Q-034 option-A check + j94 path check
Code hash 46a95cdcda2b3cb3bc531551d3536d36db4919b72ee45324e1434d45927ad76d.
- **Q-034 check** (`check_c/check.json`, `check_c/table.md`):
  - Expected: |mean_t(lp_q_sim − lp_q_dec)| <= 0.001 nats/token at m 4,096 for all 48 rows (8 traces × 6 components); fp16 sim vs
    itself 0 bitwise.
  - Actual: 47 / 48; max 0.00101 (trace 44, V L33 b4 g128 p16); fp16 self 0 bitwise on 8 / 8 traces.
  - Tolerance 0.001 → **FAIL**.
  - Per-token sd of the offset is 0.028-0.030, so the SE of the 4,096-token mean is ≈ 0.00045. The check smoke (M 300, 4 new traces,
    rc check only) ran: `check_c_smoke/`.
- **j94 path check** (`j_check/check.json`, 2 gov docs, layer 30):
  - Expected: ref through the full path from x_l == ref pass (exact). Actual: 0.0 / 0.0. PASS.
  - Decode-row path vs full path, per-doc marginal |diff|: 7.8e-5 / 5.1e-5 / 3.4e-5 (K2 g32 p32, V2 g64 p48, K3 g128 p0). The
    marginals themselves are 5e-5-1.8e-4.
  - No tolerance was registered: this is a fact for the PI (report exec_3 §3).
- **Known-answer contrast**: not applicable. No arm values exist; the scorer did not run.
- **score.py**: not run. There are no per_unit rows this call.

## exec_4 (2026-12-10): Q-035 ranking guard (no GPU; code/guard94.py → results/smoke/guard/)
- Expected: for every within-trace pair of components with |decode dNLL diff| > 0.002, the scorer's sign equals decode's (tolerance:
  exact sign agreement).
- Actual: 4 pairs qualify, all on trace 23 (n 48); 4 / 4 agree. **PASS.** The other 7 traces have no qualifying pair (max decode
  pair gap 0.00285).
- Check error vs signal: median |q_offset| 0.00029 (max 0.00101); median |dNLL| scorer 0.00029, decode 0.00113. All-pair sign
  agreement 91 / 120; identical full rankings in 0 / 8 traces.
- Code hash 18bb9f103ed0aaa84a318c018067c896e70b951d2f4084ba8a99049f6fd5cb89. score.py / known-answer contrast: not run (no per_unit
  rows yet; the scorer is running).

## exec_6: run94.py smoke (code hash f44fa0ad2fc05ca43b051f35df131476941c351ed35dc7de48aa3fa3936511b0, `find code -type f | sort | xargs sha256sum | sha256sum`)
- Job E-0094-x6smoke (GPU 1, rc 0, `code/smoke94.sh`): T24a_knap_long (pruned K/V mixes, W2/3/4), 4 MATH-500 items (idx 0-3), cap 1200, engine93sw, sampler seed 89000.
- **B 1 vs B 8 (logical B 4 rows used; B1 = 1 row): gen_ids identical for 4 / 4 items** (1200 tokens each; expected: identical, tolerance 0). Files `results/smoke/run94/T24a_knap_long_{B1,B8}.jsonl`, `arms.jsonl`.
- Smoke speed: 53 tok/s at B 1; per-arm record: peak_gib_measured 9.98 (Tmax 1334), kvlayout 31,092 B/token, formula_gib 18.622 (written from the pick file).
- Scorer (E-0074 `mathscore.score_ids`, EOT -> IM_END as finalize85), known-answer on synthetic ids with gold "7": `\boxed{7}` after `</think>` -> correct; `\boxed{8}` -> wrong_answer; no `</think>`, capped -> cap_open_think; `</think>` then no stop, capped -> cap_after_think. All four as expected.
  The smoke items all hit the 1200 cap with an open think (cap_open_think x4): the scorer on real outputs is only exercised on that type; the other types were checked on the synthetic ids.
- fp16 arm (engine93x mode 'fp', B 16): 2 items cap 150 ran (149 steps, rc 0) before launch; no identity test for fp16.
- Not a registered-prereg smoke (score.py on per_unit.jsonl is the next call's job: run94 writes `results/math/<arm>.jsonl`, not per_unit.jsonl).

## exec_7 (arm 6, engine93pg via code/run94pg.py)
- Smoke: 4 items (math500|0-3), thinking on, cap 600, switch s = 300 (so the KV4 -> KV2 switch happens inside the run), pick T24a_prog (W4 uniform, KV4 g128). B 1 vs B 8: gen_ids identical 4 / 4 (600 tokens each), margin medians equal. Expected identical, observed identical, tolerance 0. Logs results/logs/E-0094-x7smoke1.log, x7smoke8.log; rows results/smoke/prog/.
- Memory probe (B 24, one process per s): results/probes/prog_s.json. s = 11,776 fits (18.612 GiB <= cap 18.640), s = 11,904 does not (18.729).
- Not a known-answer contrast: the E-0094 comparison (arm 6 vs arms 1-5) is made in the final scoring, not here.
