# E-0074 dev tables (MATH TRAIN dev, Qwen3.5-4B thinking, cap 8192)


## greedy (n = 100)

| arm | bytes b/v | acc | cap rate | cap_open_think | mean tokens | median margin | failure types | wall s |
|---|---|---|---|---|---|---|---|---|
| bf16 | 16.000 | 0.70 | 0.30 | 0.30 | 1024 | 9.25 | correct 70, cap_open_think 30 | 34 |
| U | 5.777 | 0.30 | 0.70 | 0.70 | 1024 | 9.00 | cap_open_think 70, correct 30 | 50 |
| F | 5.776 | 0.50 | 0.50 | 0.50 | 1024 | 9.75 | correct 50, cap_open_think 50 | 50 |
| S | 5.776 | 0.40 | 0.60 | 0.60 | 1024 | 9.62 | cap_open_think 60, correct 40 | 50 |
| gpw | 5.778 | 0.45 | 0.55 | 0.55 | 1024 | 10.88 | cap_open_think 55, correct 45 | 129 |

| pair | metric | diff | only hi / only lo | SE(n) | 95% half-width at 300 |
|---|---|---|---|---|---|
| F - gpw | acc | +0.05 | 5 / 0 | 0.022 | 0.025 |
| F - gpw | cap_open_think | -0.05 | 0 / 5 | 0.022 | 0.025 |
| F - S | acc | +0.10 | 10 / 0 | 0.030 | 0.034 |
| F - S | cap_open_think | -0.10 | 0 / 10 | 0.030 | 0.034 |
| F - U | acc | +0.20 | 20 / 0 | 0.040 | 0.045 |
| F - U | cap_open_think | -0.20 | 0 / 20 | 0.040 | 0.045 |
| S - U | acc | +0.10 | 10 / 0 | 0.030 | 0.034 |
| S - U | cap_open_think | -0.10 | 0 / 10 | 0.030 | 0.034 |
| gpw - U | acc | +0.15 | 20 / 5 | 0.048 | 0.054 |
| gpw - U | cap_open_think | -0.15 | 5 / 20 | 0.048 | 0.054 |
| bf16 - U | acc | +0.40 | 40 / 0 | 0.049 | 0.056 |
| bf16 - U | cap_open_think | -0.40 | 0 / 40 | 0.049 | 0.056 |
| bf16 - F | acc | +0.20 | 20 / 0 | 0.040 | 0.045 |
| bf16 - F | cap_open_think | -0.20 | 0 / 20 | 0.040 | 0.045 |
| bf16 - gpw | acc | +0.25 | 25 / 0 | 0.044 | 0.049 |
| bf16 - gpw | cap_open_think | -0.25 | 0 / 25 | 0.044 | 0.049 |

| subject | n | bf16 acc / cot | U acc / cot | F acc / cot | S acc / cot | gpw acc / cot |
|---|---|---|---|---|---|---|
| algebra | 100 | 0.70 / 0.30 | 0.30 / 0.70 | 0.50 / 0.50 | 0.40 / 0.60 | 0.45 / 0.55 |

| level | n | bf16 acc / cot | U acc / cot | F acc / cot | S acc / cot | gpw acc / cot |
|---|---|---|---|---|---|---|
| Level 2 | 100 | 0.70 / 0.30 | 0.30 / 0.70 | 0.50 / 0.50 | 0.40 / 0.60 | 0.45 / 0.55 |

## Cost (per arm, lockstep bs 100, one RTX PRO 6000)

| arm | mode | wall s | s/step | GPU-h 300 @8K | GPU-h 300 @16K (x2, lower bound) |
|---|---|---|---|---|---|
| bf16 | greedy | 34 | 0.033 | 11.25 | 22.50 |
| U | greedy | 50 | 0.048 | 16.55 | 33.10 |
| F | greedy | 50 | 0.049 | 16.59 | 33.18 |
| S | greedy | 50 | 0.048 | 16.54 | 33.08 |
| gpw | greedy | 129 | 0.126 | 43.11 | 86.22 |

Total 300 x 5 arms: {"greedy": {"8K": 104.03695480028787, "16K_lb": 208.07390960057575}}

## Decision conditions

```
{
 "greedy": {
  "a": {
   "hw_F_gpw": 0.024787039080884712,
   "hw_F_S": 0.03411922056731677,
   "met": true
  },
  "b": {
   "F_S_acc": 0.1,
   "F_S_cap_open_think": -0.1,
   "met": true
  },
  "c": {
   "gpu_h_8K": 104.03695480028787,
   "gpu_h_16K_lb": 208.07390960057575,
   "met_8K": false,
   "met_16K_lb": false
  },
  "all_8K": false
 }
}
```
