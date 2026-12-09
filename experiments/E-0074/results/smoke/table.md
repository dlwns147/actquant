# E-0074 dev tables (MATH TRAIN dev, Qwen3.5-4B thinking, cap 8192)


## greedy (n = 2)

| arm | bytes b/v | acc | cap rate | cap_open_think | mean tokens | median margin | failure types | wall s |
|---|---|---|---|---|---|---|---|---|
| bf16 | 16.000 | 0.00 | 1.00 | 1.00 | 1024 | 8.00 | cap_open_think 2 | 34 |
| U | 5.777 | 0.00 | 1.00 | 1.00 | 1024 | 7.88 | cap_open_think 2 | 50 |
| F | 5.776 | 0.00 | 1.00 | 1.00 | 1024 | 7.56 | cap_open_think 2 | 50 |
| S | 5.776 | 0.00 | 1.00 | 1.00 | 1024 | 7.62 | cap_open_think 2 | 50 |
| gpw | 5.778 | 0.00 | 1.00 | 1.00 | 1024 | 8.44 | cap_open_think 2 | 129 |

| pair | metric | diff | only hi / only lo | SE(n) | 95% half-width at 300 |
|---|---|---|---|---|---|
| F - gpw | acc | +0.00 | 0 / 0 | 0.000 | 0.000 |
| F - gpw | cap_open_think | +0.00 | 0 / 0 | 0.000 | 0.000 |
| F - S | acc | +0.00 | 0 / 0 | 0.000 | 0.000 |
| F - S | cap_open_think | +0.00 | 0 / 0 | 0.000 | 0.000 |
| F - U | acc | +0.00 | 0 / 0 | 0.000 | 0.000 |
| F - U | cap_open_think | +0.00 | 0 / 0 | 0.000 | 0.000 |
| S - U | acc | +0.00 | 0 / 0 | 0.000 | 0.000 |
| S - U | cap_open_think | +0.00 | 0 / 0 | 0.000 | 0.000 |
| gpw - U | acc | +0.00 | 0 / 0 | 0.000 | 0.000 |
| gpw - U | cap_open_think | +0.00 | 0 / 0 | 0.000 | 0.000 |
| bf16 - U | acc | +0.00 | 0 / 0 | 0.000 | 0.000 |
| bf16 - U | cap_open_think | +0.00 | 0 / 0 | 0.000 | 0.000 |
| bf16 - F | acc | +0.00 | 0 / 0 | 0.000 | 0.000 |
| bf16 - F | cap_open_think | +0.00 | 0 / 0 | 0.000 | 0.000 |
| bf16 - gpw | acc | +0.00 | 0 / 0 | 0.000 | 0.000 |
| bf16 - gpw | cap_open_think | +0.00 | 0 / 0 | 0.000 | 0.000 |

| subject | n | bf16 acc / cot | U acc / cot | F acc / cot | S acc / cot | gpw acc / cot |
|---|---|---|---|---|---|---|
| algebra | 1 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| intermediate_algebra | 1 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |

| level | n | bf16 acc / cot | U acc / cot | F acc / cot | S acc / cot | gpw acc / cot |
|---|---|---|---|---|---|---|
| Level 2 | 1 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| Level 5 | 1 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |

## sample (n = 2)

| arm | bytes b/v | acc | cap rate | cap_open_think | mean tokens | median margin | failure types | wall s |
|---|---|---|---|---|---|---|---|---|
| F | 5.776 | 0.00 | 1.00 | 1.00 | 1024 | 6.12 | cap_open_think 2 | 52 |

| pair | metric | diff | only hi / only lo | SE(n) | 95% half-width at 300 |
|---|---|---|---|---|---|

| subject | n | F acc / cot |
|---|---|---|
| algebra | 1 | 0.00 / 1.00 |
| intermediate_algebra | 1 | 0.00 / 1.00 |

| level | n | F acc / cot |
|---|---|---|
| Level 2 | 1 | 0.00 / 1.00 |
| Level 5 | 1 | 0.00 / 1.00 |

## Cost (per arm, lockstep bs 100, one RTX PRO 6000)

| arm | mode | wall s | s/step | GPU-h 300 @8K | GPU-h 300 @16K (x2, lower bound) |
|---|---|---|---|---|---|
| bf16 | greedy | 34 | 0.033 | 11.25 | 22.50 |
| U | greedy | 50 | 0.048 | 16.55 | 33.10 |
| F | greedy | 50 | 0.049 | 16.59 | 33.18 |
| F | sample | 52 | 0.050 | 17.23 | 34.47 |
| S | greedy | 50 | 0.048 | 16.54 | 33.08 |
| gpw | greedy | 129 | 0.126 | 43.11 | 86.22 |

Total 300 x 5 arms: {"greedy": {"8K": 104.03695480028787, "16K_lb": 208.07390960057575}, "sample": {"8K": 17.232553561528523, "16K_lb": 34.465107123057045}}

## Decision conditions

```
{
 "greedy": {
  "a": {
   "hw_F_gpw": 0.0,
   "hw_F_S": 0.0,
   "met": true
  },
  "b": {
   "F_S_acc": 0.0,
   "F_S_cap_open_think": 0.0,
   "met": false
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
