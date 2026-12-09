# E-0074 dev tables (MATH TRAIN dev, Qwen3.5-4B thinking, cap 8192)


## greedy (n = 100)

| arm | bytes b/v | acc | cap rate | cap_open_think | mean tokens | median margin | failure types | wall s |
|---|---|---|---|---|---|---|---|---|
| bf16 | 16.000 | 0.41 | 0.59 | 0.57 | 6488 | 9.42 | cap_open_think 57, correct 41, cap_after_think 2 | 824 |
| U | 5.777 | 0.27 | 0.73 | 0.72 | 6927 | 8.39 | cap_open_think 72, correct 27, cap_after_think 1 | 2373 |
| F | 5.776 | 0.14 | 0.86 | 0.85 | 7493 | 7.92 | cap_open_think 85, correct 14, cap_after_think 1 | 2372 |
| S | 5.776 | 0.30 | 0.70 | 0.69 | 6860 | 8.97 | cap_open_think 69, correct 30, cap_after_think 1 | 2372 |
| gpw | 5.778 | 0.53 | 0.47 | 0.46 | 5734 | 8.73 | correct 53, cap_open_think 46, cap_after_think 1 | 5628 |

| pair | metric | diff | only hi / only lo | SE(n) | 95% half-width at 300 |
|---|---|---|---|---|---|
| F - gpw | acc | -0.39 | 0 / 39 | 0.049 | 0.055 |
| F - gpw | cap_open_think | +0.39 | 39 / 0 | 0.049 | 0.055 |
| F - S | acc | -0.16 | 4 / 20 | 0.047 | 0.053 |
| F - S | cap_open_think | +0.16 | 20 / 4 | 0.047 | 0.053 |
| F - U | acc | -0.13 | 1 / 14 | 0.037 | 0.041 |
| F - U | cap_open_think | +0.13 | 15 / 2 | 0.039 | 0.045 |
| S - U | acc | +0.03 | 13 / 10 | 0.048 | 0.054 |
| S - U | cap_open_think | -0.03 | 10 / 13 | 0.048 | 0.054 |
| gpw - U | acc | +0.26 | 26 / 0 | 0.044 | 0.050 |
| gpw - U | cap_open_think | -0.26 | 0 / 26 | 0.044 | 0.050 |
| bf16 - U | acc | +0.14 | 21 / 7 | 0.051 | 0.058 |
| bf16 - U | cap_open_think | -0.15 | 7 / 22 | 0.052 | 0.059 |
| bf16 - F | acc | +0.27 | 30 / 3 | 0.051 | 0.058 |
| bf16 - F | cap_open_think | -0.28 | 3 / 31 | 0.051 | 0.058 |
| bf16 - gpw | acc | -0.12 | 4 / 16 | 0.043 | 0.049 |
| bf16 - gpw | cap_open_think | +0.11 | 17 / 6 | 0.047 | 0.053 |

| subject | n | bf16 acc / cot | U acc / cot | F acc / cot | S acc / cot | gpw acc / cot |
|---|---|---|---|---|---|---|
| algebra | 17 | 0.76 / 0.24 | 0.53 / 0.47 | 0.35 / 0.65 | 0.65 / 0.35 | 0.82 / 0.18 |
| counting_and_probability | 7 | 0.57 / 0.43 | 0.14 / 0.71 | 0.00 / 1.00 | 0.43 / 0.57 | 0.57 / 0.43 |
| geometry | 13 | 0.15 / 0.77 | 0.08 / 0.92 | 0.00 / 1.00 | 0.23 / 0.77 | 0.23 / 0.77 |
| intermediate_algebra | 21 | 0.24 / 0.71 | 0.10 / 0.90 | 0.05 / 0.90 | 0.10 / 0.90 | 0.24 / 0.71 |
| number_theory | 15 | 0.47 / 0.53 | 0.20 / 0.80 | 0.00 / 1.00 | 0.13 / 0.87 | 0.60 / 0.40 |
| prealgebra | 19 | 0.53 / 0.47 | 0.47 / 0.53 | 0.37 / 0.63 | 0.47 / 0.47 | 0.84 / 0.16 |
| precalculus | 8 | 0.00 / 1.00 | 0.25 / 0.75 | 0.00 / 1.00 | 0.00 / 1.00 | 0.25 / 0.75 |

| level | n | bf16 acc / cot | U acc / cot | F acc / cot | S acc / cot | gpw acc / cot |
|---|---|---|---|---|---|---|
| Level 1 | 3 | 1.00 / 0.00 | 0.67 / 0.33 | 0.33 / 0.67 | 1.00 / 0.00 | 1.00 / 0.00 |
| Level 2 | 21 | 0.57 / 0.43 | 0.57 / 0.43 | 0.38 / 0.62 | 0.43 / 0.57 | 0.86 / 0.10 |
| Level 3 | 20 | 0.55 / 0.45 | 0.35 / 0.60 | 0.15 / 0.80 | 0.35 / 0.65 | 0.70 / 0.30 |
| Level 4 | 25 | 0.32 / 0.64 | 0.16 / 0.84 | 0.00 / 1.00 | 0.24 / 0.72 | 0.44 / 0.56 |
| Level 5 | 31 | 0.23 / 0.74 | 0.06 / 0.94 | 0.06 / 0.94 | 0.16 / 0.84 | 0.23 / 0.77 |

## sample (n = 100)

| arm | bytes b/v | acc | cap rate | cap_open_think | mean tokens | median margin | failure types | wall s |
|---|---|---|---|---|---|---|---|---|
| F | 5.776 | 0.26 | 0.73 | 0.73 | 7218 | 6.60 | cap_open_think 73, correct 26, wrong_answer 1 | 2435 |
| S | 5.776 | 0.33 | 0.67 | 0.64 | 6710 | 6.96 | cap_open_think 64, correct 33, cap_after_think 3 | 2436 |
| gpw | 5.778 | 0.47 | 0.51 | 0.48 | 6268 | 7.19 | cap_open_think 48, correct 47, cap_after_think 3, wrong_answer 2 | 5629 |

| pair | metric | diff | only hi / only lo | SE(n) | 95% half-width at 300 |
|---|---|---|---|---|---|
| F - gpw | acc | -0.21 | 0 / 21 | 0.041 | 0.046 |
| F - gpw | cap_open_think | +0.25 | 25 / 0 | 0.044 | 0.049 |
| F - S | acc | -0.07 | 4 / 11 | 0.038 | 0.043 |
| F - S | cap_open_think | +0.09 | 14 / 5 | 0.043 | 0.049 |

| subject | n | F acc / cot | S acc / cot | gpw acc / cot |
|---|---|---|---|---|
| algebra | 17 | 0.65 / 0.35 | 0.65 / 0.29 | 0.82 / 0.12 |
| counting_and_probability | 7 | 0.14 / 0.86 | 0.14 / 0.71 | 0.57 / 0.43 |
| geometry | 13 | 0.08 / 0.92 | 0.15 / 0.85 | 0.08 / 0.85 |
| intermediate_algebra | 21 | 0.05 / 0.90 | 0.10 / 0.90 | 0.24 / 0.62 |
| number_theory | 15 | 0.07 / 0.93 | 0.33 / 0.60 | 0.47 / 0.53 |
| prealgebra | 19 | 0.53 / 0.47 | 0.53 / 0.47 | 0.74 / 0.26 |
| precalculus | 8 | 0.12 / 0.88 | 0.25 / 0.75 | 0.25 / 0.75 |

| level | n | F acc / cot | S acc / cot | gpw acc / cot |
|---|---|---|---|---|
| Level 1 | 3 | 1.00 / 0.00 | 0.67 / 0.33 | 1.00 / 0.00 |
| Level 2 | 21 | 0.52 / 0.48 | 0.57 / 0.43 | 0.76 / 0.19 |
| Level 3 | 20 | 0.30 / 0.65 | 0.45 / 0.45 | 0.70 / 0.25 |
| Level 4 | 25 | 0.08 / 0.92 | 0.24 / 0.76 | 0.32 / 0.60 |
| Level 5 | 31 | 0.13 / 0.87 | 0.13 / 0.84 | 0.19 / 0.77 |

## Cost (per arm, lockstep bs 100, one RTX PRO 6000)

| arm | mode | wall s | s/step | GPU-h 300 @8K | GPU-h 300 @16K (x2, lower bound) |
|---|---|---|---|---|---|
| bf16 | greedy | 824 | 0.101 | 0.69 | 1.37 |
| U | greedy | 2373 | 0.290 | 1.98 | 3.95 |
| F | greedy | 2372 | 0.290 | 1.98 | 3.95 |
| F | sample | 2435 | 0.297 | 2.03 | 4.06 |
| S | greedy | 2372 | 0.290 | 1.98 | 3.95 |
| S | sample | 2436 | 0.297 | 2.03 | 4.06 |
| gpw | greedy | 5628 | 0.687 | 4.69 | 9.38 |
| gpw | sample | 5629 | 0.687 | 4.69 | 9.38 |

Total 300 x 5 arms: {"greedy": {"8K": 11.30746208190918, "16K_lb": 22.61492416381836}, "sample": {"8K": 8.750046396255492, "16K_lb": 17.500092792510983}}

## Decision conditions

```
{
 "greedy": {
  "a": {
   "hw_F_gpw": 0.055472158819000396,
   "hw_F_S": 0.05266113767167796,
   "met": false
  },
  "b": {
   "F_S_acc": -0.16,
   "F_S_cap_open_think": 0.16,
   "met": true
  },
  "c": {
   "gpu_h_8K": 11.30746208190918,
   "gpu_h_16K_lb": 22.61492416381836,
   "met_8K": true,
   "met_16K_lb": true
  },
  "all_8K": false
 },
 "sample": {
  "a": {
   "hw_F_gpw": 0.04632346526700516,
   "hw_F_S": 0.04332230473488324,
   "met": false
  },
  "b": {
   "F_S_acc": -0.07,
   "F_S_cap_open_think": 0.09,
   "met": true
  },
  "c": {
   "gpu_h_8K": 8.750046396255492,
   "gpu_h_16K_lb": 17.500092792510983,
   "met_8K": true,
   "met_16K_lb": true
  },
  "all_8K": false
 }
}
```
