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
