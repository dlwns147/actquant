status: done        # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0048

Done (exec_2, 2026-12-08 22:45). Full run finalized: 3 models x 16 configurations x 32 prompts x 64 steps, arms new
(E-0048 packed path), fake32 (control: fake path with fp32 decode attention), old (pre-E-0048 packed path, 4 configs),
all against fake; 0 errors, 0 non-finite steps in 3,456 arm runs. L40S items measured on gs14 (D-033) instead of the drained
Slurm partition: sm_89 unit tests 140 / 140 pass; decode benchmark at 16K. The exec_8 (E-0045) prefill finding is located in
the OLD packed cache (km centring), not in the E-0048 path (proof below).

Headline facts (each broken down below):
- Prereg acceptance thresholds as written (>= 99.5% top-1, <= 0.01 mean |Δlog p|, >= 95% identical 64): 0 / 48 model x
  config cells pass for new -- and 0 / 48 for the control fake32 (fp32 attention on the identical fake cache). Fake32 vs fake
  (the noise floor): top-1 0.9824-0.9956, |Δlog p| 0.0089-0.0218, identical 0.25-0.81 per cell.
- Packed (new) vs the floor, paired over the 32 prompts per cell (results/floor.md): the 95% bootstrap CI of new - fake32
  contains or favours 0 on top-1 agreement in 48 / 48 cells; on mean |Δlog p| it is above 0 in 2 / 48 (llama b2_g128_s0_t1
  +0.0010 [+0.0002, +0.0018]; qwen3 b2_g128_s0_t0 +0.0014 [+0.0002, +0.0029]) and below 0 in 3 / 48 (qwen25 b4_g32_s0_t0,
  qwen3 b4_g32_s0_t0, qwen3 b4_g32_s8_t0). "Within floor" (agree CI upper >= 0 and |Δlog p| CI lower <= 0): Llama 15 / 16,
  Qwen2.5 16 / 16, Qwen3 15 / 16.
- old (the pre-E-0048 packed path) is outside the floor everywhere it ran: top-1 0.877-0.987, |Δlog p| 0.015-0.310,
  identical 0.03-0.47; 235 of its mismatch steps are at fake margins > 0.5 (new: 10, fake32: 9).
- Step 0 (prefill logits): new and fake32 are bitwise equal to fake on 1,536 / 1,536 units each; old differs on 384 / 384.
- Efficiency, L40S 16K, Llama-3.1-8B (run E-0048-bench-L40S-gs14-r3): decode step median new 30.4-30.5 ms vs old
  36.8-37.1 ms vs fake 62.0 ms; tokens/s new 14.9 / 16.7 (b2) and 16.6 / 16.2 (b4) vs old 12.0 / 15.5 and 15.6 / 15.5
  (two repeats each; new >= old in 4 / 4 pairs). gs15 (sm_120) 16K-128K: new 26.2-26.4 ms per step flat, memory after
  prefill +18.0 KiB per token, linear (fake +128 KiB per token).

## Milestones
- [x] code written (kernels JIT-built for sm_120 on gs15 and sm_89 on gs14)
- [x] sanity test: GPU unit tests 140 / 140 pass on sm_120 (results/smoke/unit_gs15) and 140 / 140 on sm_89 L40S
      (results/smoke/unit_L40S, exec_2)
- [x] smoke through the production scorer (results/smoke/smoke.md; score.py verdict `none`: the prereg has no win / kill rows)
- [x] full run (6 gs15 jobs *-r2, EXIT 0) -> code/finalize.sh -> results/per_unit.jsonl, metrics.json, outputs.jsonl,
      aggregate.txt, finalize.done; verdict.json (score.py: `none`, same reason)
- [x] L40S unit test + decode benchmark (gs14 GPU 4 / 5); Slurm jobs 1750702 / 1750717 scancelled while pending
- [x] prefill check (E-0045 exec_8 side fact) on gs15 GPU 1
- [x] done
Code hash end of exec_2 (inside experiments/E-0048: find code -type f | sort | xargs sha256sum | sha256sum):
bcc7bb39ba587b845d19acf30e7b8bf97ce1d9875e22c34283d1bee3f3157b0c (full run: code_rev 99c5016f9d1954e9; exec_2 only added
gs14.sh, prefill_check.py, breakdown.py, floor.py). score.py on the full run: `"verdict": "none"`, problem "no ```predictions
block with rows in prereg.md", lock_ok true (verdict.json).

## Diagnosis (prereg "Diagnosis first"): where packed and fake decode diverged

Code reading (search_tf5, unchanged shared files) found five differences between the packed path
(KIVIDynamicCache + kivi_utils.forward_for_kivi_gemv + kivi_gemv) and the fake path (KIVIFakeCache + SDPA):

| # | difference | kind | effect measured |
|---|---|---|---|
| 1 | the GEMV returned the UNSCALED q.K in the activation dtype (bf16: 8 mantissa bits; fp16: overflow > 65504); the residual / sink logits were bf16 matmuls; probabilities rounded to bf16 before the V product | numerics | table below |
| 2 | packed cache subtracts the per-layer key mean `km` (the "sageattention" centring = the user's remembered mean-subtraction fix); fake does not | numerics + ThinK semantics | softmax-invariant in exact arithmetic, but `k - km` is rounded in bf16 and ThinK's channel score mean(k^2) changes with it |
| 3 | sink: packed kept round_up(S, residual_length = 128) tokens FP for K and V; fake keeps round_up(S, k_group) K tokens and exactly S V tokens | semantics | sink 8: packed 128 / 128 FP tokens vs fake 32-or-128 / 8 |
| 4 | ThinK: packed computed the keep mask inside the cache on centred keys of the quant region; fake computes it in the attention forward on uncentred keys of the first T-R tokens and also zeroes the pruned channels of sink tokens | semantics | different kept channels |
| 5 | old packer divides by `scale` (fake: `scale + 1e-7`): a constant group gives NaN codes | edge case | no effect measured: a constant channel dequantises to `mn` either way (unit test INFO lines, max err 0) |

Per layer / head on identical inputs (results/diag/diag_<model>.jsonl, code/diag.py: the q and packed cache of a real
decode step at 16K, decode steps 0 / 1 / 8, 2 prompts x 2 configs; every variant vs an fp32 attention on the same
quantised values; Qwen3 / Llama rows were measured with the first kernel version (fp32 dequant), Qwen2.5 with the
final one (fake_quant's bf16 dequant arithmetic, so its `new` column carries the same bf16 rounding as `fake`)):

| model | max raw \|q.k\| uncentred | centred (km) | max \|Δlogit\| old | new | fake (bf16 SDPA) | mean TV old | new | fake |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 73,479 - 156,342 | 2,153 - 2,649 | 0.81 - 1.14 | 0.29 - 0.55 | 3.1 - 19.8 | 7.9e-3 - 9.0e-3 | 2.6e-3 - 3.1e-3 | 3.4e-3 - 4.5e-3 |
| Qwen3-8B | 514 - 546 | 319 - 390 | 0.14 - 0.15 | 1.4e-5 - 2.2e-5 | 0.14 - 0.17 | 9.5e-3 - 9.9e-3 | 2.8e-7 - 3.8e-7 | 3.1e-3 - 3.5e-3 |
| Llama-3.1-8B-Instruct | 571 - 696 | 325 - 400 | 0.10 - 0.18 | 1.3e-5 - 2.4e-5 | 0.08 - 0.12 | 5.7e-3 - 7.0e-3 | 1.7e-7 - 2.8e-7 | 1.4e-3 - 2.2e-3 |

Facts: (a) Qwen2.5's raw logits exceed the fp16 range by up to 2.4x (156,342 > 65,504) and, in bf16, sit where the
spacing is 512-1024 (= 45-90 logits after the 1/sqrt(128) scale): storing unscaled q.K in 16 bits is unstable on Qwen2.5;
the km centring shrinks it 30-60x (to ~2.6K, bf16 spacing 16 = 1.4 logits) -- that is why the earlier mean subtraction
"helped", and it is exact for softmax but leaves the bf16 store. (b) With fp32 logits and the scale inside the kernel the
error vs fp32 is 1e-5 (Qwen3 / Llama), i.e. the kernel is exact up to fp32 summation order. (c) The fake path itself
differs from fp32 attention by 0.1-20 logits (bf16 K values and bf16 probabilities in SDPA): fake quant is not an exact
reference either. 11-27's 'CUDA error: unrecognized error code' died in SDPA (PROJECT.md 11-27 00:59), not in kivi_gemv.

## Fix (search_tf5; no shared file edited; listed under Calls)

- `quant/kivi_utils/csrc/packed_attn.cu` (new) + `quant/kivi_utils/packed_attn.py` (new, JIT build per arch):
  `qk_packed` writes fp32 logits with the softmax scale applied in the kernel; `pv_packed` takes fp32 probabilities,
  split-K over tokens with a fixed-order fp32 reduction (deterministic); both read the cache in its native layout (the old
  wrapper copied + transposed the whole packed cache and its scales at every step and layer) and read one kv head once
  for all GQA query heads; dequantisation reproduces fake_quant's arithmetic bit for bit (bf16(bf16(code*scale)+mn)).
  Softmax is torch's max-subtracted fp32 softmax over [sink | quant | residual] (fp32 logits from fp32 matmuls).
- `model/tf5/kivi_packed.py` (new): `PackedKIVICache` (TF5KIVIDynamicCache subclass: no km centring, fake-cache sink
  lengths, fake-path ThinK masks, fake_quant's division) and `packed_decode_forward`; `install()` rebinds
  `model.kivi_utils.forward_for_kivi_gemv` and `model.tf5.convert.make_kivi_cache` (no edit of attention.py, which
  E-0045 owns). ThinK V-channel pruning is not supported in the packed path (raises).
- Not changed: gemv_cuda.cu / gemv.py / matmul.py / new_pack.py / KIVICache.py / kivi_utils.py (E-0045 jobs pending on
  Slurm use them); the old path stays callable (arm `old`).

Unit tests (code/test_kernels.py, results/smoke/unit_gs15/unit_tests.json, RTX PRO 6000 sm_120): 140 / 140 pass --
96 kernel cases (bf16 / fp16, 2 / 4 / 8 bit, group 32 / 128, GQA ratio 1 / 4 / 7, D 128 / 96, T up to 16,512) within
1e-5 x max|logit| of the fp32 reference on fake arithmetic; packer == fake_quant exactly (8 cases incl. constant
groups); PackedKIVICache contents == KIVIFakeCache contents EXACTLY (max abs diff 0.0) over prefill + 200 decode steps
across lazy_update boundaries in all 16 configurations (2 / 4 bit x g32 / g128 x sink 0 / 8 x ThinK off / on); decode
vs fp32 attention on the same cache: relative output error <= 0.39% (the bf16 rounding of the attention output).

## Smoke (2 prompts x 2 configs per model, gs15; results/smoke/)

Teacher-forced on fake's greedy tokens. `fake32` is a control arm added by this call: the fake path with its decode
attention computed in fp32 on the same cached values (the fake path's own numerical noise). Kernel v2 smoke
(results/smoke/r4_scored/aggregate.txt):

| model, config, arm | top-1 agree vs fake | mean \|Δlog p\| | identical | max \|Δlogit\| | mismatches by fake top1-top2 margin |
|---|---|---|---|---|---|
| llama b2_g32_s0_t0 fake32 (control) | 0.992 | 0.0125 | 1/2 | 0.38 | 1 at <=0.125 |
| llama b2_g32_s0_t0 new | 0.992 | 0.0118 | 1/2 | 0.38 | 1 at <=0.125 |
| llama b2_g32_s0_t0 old | 0.961 | 0.0405 | 0/2 | 3.39 | 3 at <=0.125, 2 at <=0.5 |
| qwen25 b2_g32_s0_t0 fake32 (control) | 0.984 | 0.0118 | 0/2 | 0.81 | 2 at <=0.125 |
| qwen25 b2_g32_s0_t0 new | 0.969 | 0.0123 | 0/2 | 1.11 | 4 at <=0.125 |
| qwen25 b2_g32_s0_t0 old | 0.969 | 0.0394 | 0/2 | 8.53 | 4 at <=0.125 |

Fact for the PI: the control `fake32` (exact attention on the fake cache) already misses the prereg's acceptance
(>= 99.5% agreement, <= 0.01 mean |Δlog p|) against fake in the smoke; mismatches of every arm sit at fake top1-top2
margins of 0.0-0.125, i.e. exact or one-step ties of the bf16 lm_head logits (spacing 0.125 at |logit| 16-32).

## Prefill check: packed prefill vs fp at step 0 (brief item; E-0045 exec_8 side fact)

Cause: the OLD packed cache (`model/KIVICache.py::KIVIDynamicCache.update`, used through TF5KIVIDynamicCache, which E-0045
exec_8 ran) does `km = key_states.mean(dim=2).unsqueeze(2); key_states -= km` at prefill and RETURNS the centred keys, so the
prefill SDPA attends with bf16(k - km) instead of k. Softmax-invariant in exact arithmetic; in bf16 the rounding of k - km
moves the logits. E-0048's PackedKIVICache.update stores raw keys and returns the inputs unchanged, so the E-0048 packed path
is NOT affected; no code change was needed (the shared KIVICache.py is not edited; the old path keeps the behaviour).

Direct test (code/prefill_check.py, run E-0048-prefill-gs15-r2, gs15 GPU 1, sdpa, results/prefill_check/prefill_check.jsonl):
step-0 logits of each arm vs the converted model without cache (fp), config b2_g128_s0_t0, json_kv seed 0; arm `centred` =
the FAKE cache with old's exact centring statement added at prefill:

| model | L | max \|Δlogit\| vs fp: fake / new / old / centred | old == centred bitwise | new == fp bitwise | fp margin |
|---|---|---|---|---|---|
| Llama-3.1-8B | 2,048 | 0 / 0 / 0.234 / 0.234 | yes | yes | 6.25 |
| Llama-3.1-8B | 16,384 | 0 / 0 / 0.375 / 0.375 | yes | yes | 6.50 |
| Qwen3-8B | 2,048 | 0 / 0 / 0.137 / 0.137 | yes | yes | 6.00 |
| Qwen3-8B | 16,384 | 0 / 0 / 0.188 / 0.188 | yes | yes | 5.13 |
| Qwen2.5-7B | 2,048 | 0 / 0 / 0.375 / 0.375 | yes | yes | 17.75 |
| Qwen2.5-7B | 16,384 | 0 / 0 / 0.500 / 0.500 | yes | yes | 15.75 |

Identical with residual 128 and with residual 2^20 (nothing quantized) in every row (3 models x 2 lengths x 2 residuals = 12 cells x 4 arms; top-1 = fp in all).
The centring alone reproduces old's step-0 logits bit for bit, i.e. the whole old-vs-fp prefill gap is the km centring.
Same in the full run: step-0 max |Δlogit| vs fake is 0 for new on 1,536 / 1,536 units, and 0.19-1.06 (median 0.19-0.38)
for old on 128 / 128 units per model. A fix for the old path (if it is kept) would be to return the uncentred keys to the
prefill / stride attention (KIVICache.py is a shared file: not done here).

## Efficiency

L40S (sm_89), gs14 GPU 5, Llama-3.1-8B-Instruct, venv torch 2.11.0+cu126 / transformers 5.26.0, sdpa, batch 1, prefill
16,320 + 64 greedy steps (results/bench_L40S/bench.jsonl, run E-0048-bench-L40S-gs14-r3, the GPU's only job of ours):

| config | arm | tokens/s (repeat 1 / 2) | step median ms (1 / 2) | prefill s | memory after prefill GiB | decode peak GiB | 64-token text |
|---|---|---|---|---|---|---|---|
| b2_g128 | fake | 12.37 | 61.97 | 2.98 | 16.97 | 17.29 | `baff7164-ae0c-a981-793f-21d32d8c0a7c"` |
| b2_g128 | old | 11.98 / 15.48 | 37.14 / 36.96 | 3.28 / 2.83 | 15.26 | 15.27 | `baff6d0a-ae0c-a582-ae05-ebabf9b7a0c0"` |
| b2_g128 | new | 14.91 / 16.65 | 30.38 / 30.54 | 2.80 / 2.81 | 15.26 | 15.27 | = fake |
| b4_g128 | fake | 12.18 | 61.97 | 2.51 | 16.97 | 17.29 | `baff7164-ae0c-a981-793a-a33ace9550c0"` (exact) |
| b4_g128 | old | 15.55 / 15.51 | 36.81 / 37.12 | 2.73 / 2.85 | 15.51 | 15.52 | = fake (exact) |
| b4_g128 | new | 16.58 / 16.20 | 30.48 / 30.37 | 2.57 / 2.65 | 15.51 | 15.53 | = fake (exact) |

tokens/s = 63 / total decode time; it includes the first steps (mean step ~60 ms vs median ~30 ms: the first steps after
prefill are slow in every arm), so the step median is the steadier number. Per-layer decode attention (micro, synthetic cache,
median of 30): b2 16K old 0.267 / new 0.190 ms (1.40x), 32K 0.654 / 0.406 (1.61x); b4 16K 0.657 / 0.602 (1.09x), 32K 0.728 /
0.596 (1.22x); transient memory new 8-13 MiB vs old 11-22 MiB. These micro times are noisy on the shared host (old b2 16K
0.267 vs b4 16K 0.657). A first run (E-0048-bench-L40S-gs14-r2, kept as results/bench_L40S/bench_r2_concurrent.jsonl) ran
while the unit test JIT-compiled on the same host: its micro had new SLOWER in 3 / 4 cells (new flat 0.59 ms: CPU-bound
launches), its e2e had the same step medians (new 29.8-30.2, old 36.0-36.2 ms) and tokens/s new >= old in 2 of 4 pairs.

gs15 (RTX PRO 6000, sm_120; run E-0048-full-llama-b4-r2's bench step, results/bench_gs15/bench.jsonl), b2_g128, Llama:

| L | fake step ms / after-prefill GiB | old step ms / GiB | new step ms / GiB | text new = fake | prefill peak (packed) GiB |
|---|---|---|---|---|---|
| 16,384 | 33.5 / 16.97 | 30.7 / 15.26 | 26.3 / 15.26 | yes (old no) | 17.07 |
| 32,768 | 51.6 / 18.97 | 30.7 / 15.54 | 26.4 / 15.54 | yes (old no) | 19.17 |
| 65,536 | 86.5 / 22.97 | 34.9 / 16.10 | 26.4 / 16.10 | yes (old no) | 23.38 |
| 131,072 | 156.2 / 30.97 | 52.3 / 17.23 | 26.2 / 17.23 | yes (old no) | 31.79 |

New runs at 16K-128K on sm_120 with no error; its step time is flat (26.2-26.4 ms), old grows 1.7x, fake 4.7x; KV memory grows
18,437 bytes per token for new (linear over the 4 lengths) vs 131,104 for fake. 2-bit outputs are wrong UUIDs at every
length in all arms (exact = False); new's 64-token text equals fake's at all four lengths, old's differs at all four.
Earlier per-layer micro numbers on gs15 (exec_1): new 1.17-4.05x faster than old at 16K-128K.

## Breakdown and outputs

Per model x configuration (all 48 cells, results/aggregate.txt; paired floor comparison results/floor.md; per factor
results/breakdown.md from code/breakdown.py). Range per model over its 16 cells:

| model | arm | top-1 vs fake | mean \|Δlog p\| | identical 64 | NaN / inf | errors | peak GiB (arm / fake) |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | new | 0.9888-0.9951 | 0.0088-0.0138 | 0.56-0.72 | 0 | 0 | 17.54 / 18.89 |
| Llama-3.1-8B | fake32 | 0.9878-0.9951 | 0.0089-0.0131 | 0.53-0.72 | 0 | 0 | |
| Llama-3.1-8B | old (4) | 0.9419-0.9868 | 0.0169-0.0987 | 0.06-0.41 | 0 | 0 | |
| Qwen2.5-7B | new | 0.9810-0.9946 | 0.0106-0.0226 | 0.38-0.72 | 0 | 0 | 16.80 / 17.37 |
| Qwen2.5-7B | fake32 | 0.9824-0.9951 | 0.0105-0.0218 | 0.25-0.81 | 0 | 0 | |
| Qwen2.5-7B | old (4) | 0.8774-0.9868 | 0.0217-0.3100 | 0.06-0.47 | 0 | 0 | |
| Qwen3-8B | new | 0.9805-0.9951 | 0.0092-0.0163 | 0.34-0.75 | 0 | 0 | 17.76 / 19.27 |
| Qwen3-8B | fake32 | 0.9834-0.9956 | 0.0092-0.0155 | 0.47-0.75 | 0 | 0 | |
| Qwen3-8B | old (4) | 0.9258-0.9858 | 0.0154-0.1382 | 0.03-0.44 | 0 | 0 | |

By task x length (vs fake; new / fake32 / old):

| model | task | L | top-1 | mean \|Δlog p\| | identical 64 |
|---|---|---|---|---|---|
| Llama | json_kv | 2K | 0.9966 / 0.9960 / 0.9771 | 0.0050 / 0.0054 / 0.0277 | 0.81 / 0.79 / 0.38 |
| Llama | json_kv | 16K | 0.9941 / 0.9935 / 0.9668 | 0.0073 / 0.0072 / 0.0657 | 0.73 / 0.75 / 0.41 |
| Llama | wikitext2 | 2K | 0.9886 / 0.9891 / 0.9712 | 0.0138 / 0.0134 / 0.0345 | 0.49 / 0.48 / 0.16 |
| Llama | wikitext2 | 16K | 0.9886 / 0.9895 / 0.9668 | 0.0150 / 0.0146 / 0.0411 | 0.48 / 0.49 / 0.13 |
| Qwen2.5 | json_kv | 2K | 0.9918 / 0.9924 / 0.9424 | 0.0118 / 0.0116 / 0.1607 | 0.63 / 0.64 / 0.28 |
| Qwen2.5 | json_kv | 16K | 0.9932 / 0.9938 / 0.9292 | 0.0107 / 0.0104 / 0.1896 | 0.74 / 0.75 / 0.41 |
| Qwen2.5 | wikitext2 | 2K | 0.9857 / 0.9871 / 0.9600 | 0.0165 / 0.0164 / 0.0441 | 0.38 / 0.38 / 0.09 |
| Qwen2.5 | wikitext2 | 16K | 0.9867 / 0.9860 / 0.9692 | 0.0176 / 0.0174 / 0.0424 | 0.50 / 0.41 / 0.25 |
| Qwen3 | json_kv | 2K | 0.9940 / 0.9939 / 0.9722 | 0.0060 / 0.0059 / 0.0266 | 0.68 / 0.69 / 0.25 |
| Qwen3 | json_kv | 16K | 0.9926 / 0.9911 / 0.9546 | 0.0076 / 0.0083 / 0.1029 | 0.70 / 0.64 / 0.44 |
| Qwen3 | wikitext2 | 2K | 0.9875 / 0.9877 / 0.9653 | 0.0159 / 0.0160 / 0.0404 | 0.48 / 0.45 / 0.19 |
| Qwen3 | wikitext2 | 16K | 0.9886 / 0.9885 / 0.9668 | 0.0166 / 0.0161 / 0.0412 | 0.48 / 0.48 / 0.13 |

By factor (results/breakdown.md): bits, group, sink and ThinK change new and fake32 together (e.g. Qwen2.5 b2: new 0.9871 /
fake32 0.9879, b4: 0.9916 / 0.9917; Qwen3 ThinK off: 0.9897 / 0.9889, on: 0.9917 / 0.9917); old degrades most at 2-bit
(Qwen2.5 b2 0.9143, b4 0.9861) and on json_kv at 16K. wikitext2 has about twice the |Δlog p| of json_kv for new AND fake32
(flatter next-token distributions); json_kv is where old is worst.

Failure types (results/outputs.jsonl; mismatch steps by fake's top1-top2 margin, all models):
- new: 916 mismatch steps in 628 / 1,536 prompts; 852 at margin <= 0.125 (one bf16 lm_head spacing at |logit| 16-32: ties or
  one-step ties), 54 at <= 0.5, 10 at > 0.5.
- fake32: 913 steps in 646 / 1,536 prompts; 851 / 53 / 9.
- old: 939 steps in 285 / 384 prompts; 473 / 231 / 235.
- The > 0.5 mismatches: all at 2-bit; new 10 (Llama 1, Qwen2.5 5, Qwen3 4; all json_kv, 6 inside the UUID), fake32 9
  (Qwen2.5 4, Qwen3 5; 8 json_kv, 1 wikitext2); fake's answer was already wrong on 7 / 10 and 7 / 9 of those prompts; two
  are the same step and token swap in new and fake32 (qwen25 b2_g128_s8_t0 json_kv_L16384_3 step 3; qwen3 json_kv_L2048_1 step 16).
- Answers (fake greedy, json_kv): exact in 92% (2K) / 85% (16K) Llama, 73% / 55% Qwen2.5, 93% / 77% Qwen3 of the rows
  (pooled over the arm rows of each prompt).

Examples (teacher-forced on fake's tokens; arm text = the arm's top-1 at each step):
- new, win: qwen25 b2_g32_s0_t0 json_kv_L16384_4: 64 / 64 steps agree, fake exact (`bdb98e28-95a3-3fe3-d8a7-55a3fd043b41"`),
  mean |Δlog p| 0.0018, max |Δlogit| 1.92, max attention logit over layers 8,218 (Qwen2.5 sink heads, fp32 in new).
- new, loss: qwen3 b2_g128_s0_t0 json_kv_L16384_1 step 11: fake `…-2296-…` vs new `…-2256-…` (token 24 vs 20), fake margin
  2.75, log p(fake token) fake -0.062 / new -1.137, max |Δlogit| 1.75; the answer is `c6301a55-2296-0c5e-0562-…`, fake also
  wrong later (`…-6622-…`). Second: qwen3 b2_g128_s0_t1 json_kv_L16384_0 step 11 (`4159` vs `4199`), margin 1.5, -0.204 / -1.145.
- fake32 (control), loss of the same kind: qwen3 b2_g128_s8_t1 json_kv_L16384_7 step 8: fake `…-6055-…` vs fake32 `…-6095-…`
  (the answer has `6095`), margin 2.5, log p -0.079 / -1.910.
- old, loss: qwen3 b2_g128_s0_t0 json_kv_L16384_5 step 5: fake margin 15.25, log p fake -0.000 / old -2.825, max |Δlogit|
  13.25, 12 mismatches (`74b2de1f-f266-…` vs `74b2de0f-556-…`); qwen3 json_kv_L16384_6 step 9: margin 14.0, -0.000 / -2.812,
  old breaks an exact answer (`…-cec8-…` vs `…-ce88-…`).

## Deviations from the prereg
- Qwen2.5-7B-Instruct runs on the tf5 path through a harness-side conversion (code/common.py::convert: the 4.x
  replace_kv_cache body with the llama-style attention forward of model/tf5/attention.py; E-0045 has not ported Qwen2).
- ThinK = K-channel pruning of 32 of 128 dims per kv head (k_pruning_dim 32, v_pruning_dim 0): the prereg names ThinK
  without a ratio; V pruning cannot run packed at V group 128.
- Added arm `fake32` (control) and arm `old` (the pre-E-0048 packed path, on the 4 configurations without sink / ThinK).
- `use_kernels=False` at load: the tf5-gs15 image's transformers tries to fetch hub kernels (offline -> error).
- Parity was measured on gs15 (RTX PRO 6000) only; L40S has the unit tests (140 / 140) and the efficiency benchmark.
- L40S runs on gs14 (D-033) instead of Slurm L40S (drained): venv torch 2.11.0+cu126 (gs14 driver is CUDA 12.6) +
  transformers 5.26.0 on image pytorch/all_set:2.6.0-cuda12.6-cudnn9-devel; gs15 uses torch 2.11.0+cu128. Old vs new is
  compared only inside one GPU / one job.
- Acceptance: the PI's brief overrides the prereg's 99.5% / 0.01 / 95% at close with "packed within the fake-vs-fake32
  floor"; both readings are reported above (prereg thresholds: 0 / 48 cells for new and for fake32; floor: 46 / 48).

## Problems / what a fix round needs
- prereg has no ```predictions block: score.py returns verdict `none` (verdict.json); acceptance is in metrics.json
  (prereg thresholds, `accept` = false in all cells) and results/floor.md (floor reading).
- Two cells have new's |Δlog p| significantly above fake32's (llama b2_g128_s0_t1, qwen3 b2_g128_s0_t0; +0.0010 / +0.0014);
  three are significantly below; with 48 cells x 2 metrics at 95%, ~5 such cells are expected by chance (not tested further).
- The old packed path keeps the km-centring prefill offset (and its decode numerics); anything still using
  TF5KIVIDynamicCache / forward_for_kivi_gemv without `model.tf5.kivi_packed.install()` gets it. Making packed decode the
  default needs one call to `install()` in E-0045's attention / generation path (E-0045 owns it; not done).

## Calls
- 2026-12-08 exec_1: diagnosis, kernels, cache, unit tests, smoke, full-run launch. Files changed outside
  experiments/E-0048: NEW search_tf5/quant/kivi_utils/csrc/packed_attn.cu, NEW search_tf5/quant/kivi_utils/packed_attn.py,
  NEW search_tf5/model/tf5/kivi_packed.py (no existing file edited). gs15: /SSD/actquant_rloop/models/Qwen/Qwen2.5-7B-Instruct (15 GB copy).
- 2026-12-08 exec_2: pulled gs15, ran code/finalize.sh (per_unit / metrics / outputs / aggregate / finalize.done /
  verdict.json); gs14 L40S env + unit test (140 / 140) + bench (r2 concurrent, r3 alone); prefill check on gs15 (cause =
  old cache's km centring; E-0048 path unaffected, no fix needed); breakdown + floor tables; scancelled Slurm 1750702 /
  1750717 (pending). Files changed: only inside experiments/E-0048 (NEW code/gs14.sh, code/prefill_check.py,
  code/breakdown.py, code/floor.py; results/*, jobs.jsonl, report.md, results/smoke/smoke.md). Nothing outside.

## Cleanup
- deleted (exec_2): gs14 /SSD/actquant_rloop/E-0048 (7.4 GB: venv torch 2.11 cu126 + kivi_gemv sm_89, code mirror, kernel
  build) and our 6 exited gs14 containers (aqrl_E-0048_*); gs15 /SSD/actquant_rloop/E-0048 (593 MB, after pull) and 7 exited
  containers (6 full runs + prefill check) via tools/gs15/clean.sh; empty results/tmp; code/__pycache__; temporary report
  pieces under results/. Earlier (exec_1): results/tmp/agg_smoke, rsync log, smoke parity_kernel_v1 / v2, stray rloop/code.
- left on purpose: gs15 /SSD/actquant_rloop/models/Qwen/Qwen2.5-7B-Instruct (15 GB; delete when the PI closes E-0048 unless
  another experiment needs Qwen2.5); results/full (44 MB raw steps, the source of per_unit.jsonl); results/bench_L40S/
  bench_r2_concurrent.jsonl (cited above); code/slurm_E-0048-*.sh (the cancelled jobs' scripts, for the audit);
  gs14 /SSD/actquant_rloop (empty folder, created by E-0045).
