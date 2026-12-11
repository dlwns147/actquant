# E-0099 throughput probe (B 16; lengths from 2-6 items per cell; thinking outputs censored at 10,240)

## Blocks
| model | arm | block | B | n | sec | tokens | peak GiB | s/step (full batch) | GPU |
|---|---|---|---|---|---|---|---|---|---|
| dense | kv3 | li | 2 | 2 | 106 | 2823 | 53.4 | 0.0592 | NVIDIA A100-SXM4-80GB |
| dense | kv3 | lo_think | 1 | 1 | 16 | 256 | 8.9 | 0.0609 | NVIDIA A100-SXM4-80GB |
| hybrid | kv3 | li | 2 | 2 | 338 | 3875 | 23.1 | 0.1103 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv3 | lo_think | 1 | 1 | 10 | 256 | 7.2 | 0.0363 | NVIDIA RTX PRO 6000 Blackwell Server Edition |

## Cells (score = official per-item score; descriptive only at this n)
| model | task | arm | n | score | capped | loop | n_tokens mean (min-max) | margin med | entropy mean | GPU-s/item | GPU-s/item if capped run to 32768 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | html_2k | kv3 | 1 | 0.0 | 0 | 0 | 1799 (1799-1799) | 23.75 | 0.000 | 14.2 | 14.2 |
| dense | lbv2 | kv3 | 1 | 1.0 | 1 | 0 | 1024 (1024-1024) | 9.88 | 0.441 | 8.9 | 8.9 |
| dense | math | kv3 | 1 | 0.0 | 1 | 0 | 256 (256-256) | 12.38 | 0.133 | 1.1 | 124.7 |
| hybrid | html_2k | kv3 | 1 | 0.02 | 1 | 0 | 3072 (3072-3072) | 12.50 | 0.022 | 24.5 | 24.5 |
| hybrid | lbv2 | kv3 | 1 | 0.0 | 0 | 0 | 803 (803-803) | 5.25 | 0.442 | 9.3 | 9.3 |
| hybrid | math | kv3 | 1 | 0.0 | 1 | 0 | 256 (256-256) | 8.75 | 0.189 | 0.6 | 74.3 |

## Projection (4 arms; cells without all 4 arms are marked incomplete)
- all briefed tasks; probe lengths: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = 200 (0.0 GPU-h); n=50: 0.0; n=100: 0.0; full screen pools: 0.0 GPU-h; incomplete: ['dense|html_2k', 'dense|lbv2', 'dense|math', 'hybrid|html_2k', 'hybrid|lbv2', 'hybrid|math']
- all briefed tasks; capped thinking run to 32768: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = 200 (0.0 GPU-h); n=50: 0.0; n=100: 0.0; full screen pools: 0.0 GPU-h; incomplete: ['dense|html_2k', 'dense|lbv2', 'dense|math', 'hybrid|html_2k', 'hybrid|lbv2', 'hybrid|math']
- without html_2k (D-068); probe lengths: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = 200 (0.0 GPU-h); n=50: 0.0; n=100: 0.0; full screen pools: 0.0 GPU-h; incomplete: ['dense|lbv2', 'dense|math', 'hybrid|lbv2', 'hybrid|math']
- without html_2k (D-068); capped thinking run to 32768: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = 200 (0.0 GPU-h); n=50: 0.0; n=100: 0.0; full screen pools: 0.0 GPU-h; incomplete: ['dense|lbv2', 'dense|math', 'hybrid|lbv2', 'hybrid|math']

| cell | GPU-s per item, 4 arms | screen pool | GPU-h at n=100 or pool |
|---|---|---|---|

## Examples (per arm: one correct, one not)
- dense kv3 lbv2|66ebd92d5a08c7b9b35e0bf0 score 1.0 cap n=1024 margin_med 9.88 ent 0.441: `"The correct answer is (B) She is trying to rationalize the reality that she cannot accept."`
- dense kv3 html_2k|W133_2k_1_filtered score 0.0 finished_wrong n=1799 margin_med 23.75 ent 0.000: `"eville Blvd, Beverly Hills, CA 90212\t$3,995 - $4,195\t2 Beds\t(424) 842-1129\n8960 Cynthia St\t8960 Cynthia St, West Hollywood, CA 90069\t$3,750\t1 Bed\t(424) 424-5727"`
- hybrid kv3 lbv2|66ec0d51821e116aacb19b0f score 0.0 finished_wrong n=803 margin_med 5.25 ent 0.442: `"The correct answer is (A)"`
