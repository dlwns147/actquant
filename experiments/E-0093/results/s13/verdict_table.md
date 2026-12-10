### kv4  (peak 47.3 GiB, state: fp32, nan_steps 0)
- pass flags: {'wcheck': True, 'storage': True, 'bitwise': True, 'graph': True, 'step0_gap_zero': True}; wcheck {'n': 200, 'linears_differ': 0, 'values_differ': 0}; storage_check {"3": {"n": 8032, "k_differ": 0, "v_differ": 0, "words_per_32": 4}, "7": {"n": 8032, "k_differ": 0, "v_differ": 0, "words_per_32": 4}}
- bitwise B8/24/50: True / True / True; graph B50/B1: True / True; graph info {"50": {"captured": 2, "failed": null, "replays": 2275}, "1": {"captured": 1, "failed": null, "replays": 8183}}

| prompt | len | first div | max gap before div | mean gap | argmax agree | ref/pk margin at div | gap step1..3 |
|---|---|---|---|---|---|---|---|
| 0 | 36 | 356 | 15.6016 | 0.2852 | 0.4346 | 1.5 / 2.375 | [0.2969, 0.2656, 0.3125] |
| 1 | 65 | 134 | 0.7031 | 0.1923 | 0.2949 | 0.0 / 0.125 | [0.2969, 0.2812, 0.2812] |
| 2 | 89 | 147 | 29.3281 | 0.4256 | 0.1523 | 1.0 / 6.375 | [0.2344, 0.375, 0.3062] |
| 3 | 1414 | 79 | 0.2812 | 0.1389 | 0.1738 | 0.0 / 0.125 | [0.2344, 0.1562, 0.25] |
| 4 | 2333 | 36 | 16.25 | 0.6338 | 0.0762 | 0.875 / 2.625 | [0.2969, 0.3906, 0.3115] |
| 5 | 3657 | 147 | 0.75 | 0.1939 | 0.2217 | 0.0 / 0.125 | [0.25, 0.3008, 0.2188] |
| 6 | 5010 | 570 | 27.8203 | 0.3193 | 0.5635 | 2.5 / 8.375 | [0.25, 0.2734, 0.25] |
| 7 | 8033 | 69 | 18.1875 | 0.5313 | 0.1074 | 1.125 / 2.25 | [0.3516, 0.2812, 0.2617] |

step-1 gap: median 0.273, min 0.234, max 0.352; step-0 gaps {0.0}

### kv3  (peak 42.8 GiB, state: fp32, nan_steps 0)
- pass flags: {'wcheck': True, 'storage': True, 'bitwise': True, 'graph': True, 'step0_gap_zero': True}; wcheck {'n': 200, 'linears_differ': 0, 'values_differ': 0}; storage_check {"3": {"n": 8032, "k_differ": 0, "v_differ": 0, "words_per_32": 3}, "7": {"n": 8032, "k_differ": 0, "v_differ": 0, "words_per_32": 3}}
- bitwise B8/24/50: True / True / True; graph B50/B1: True / True; graph info {"50": {"captured": 2, "failed": null, "replays": 2275}, "1": {"captured": 1, "failed": null, "replays": 8183}}

| prompt | len | first div | max gap before div | mean gap | argmax agree | ref/pk margin at div | gap step1..3 |
|---|---|---|---|---|---|---|---|
| 0 | 36 | 55 | 0.4375 | 0.1884 | 0.3721 | 0.0 / 0.125 | [0.2969, 0.2656, 0.3125] |
| 1 | 65 | 161 | 1.4297 | 0.2726 | 0.1758 | 0.125 / 0.125 | [0.25, 0.3281, 0.3125] |
| 2 | 89 | 188 | 25.4336 | 0.4612 | 0.2021 | 4.5 / 0.0 | [0.2578, 0.3203, 0.25] |
| 3 | 1414 | 82 | 12.3906 | 0.4977 | 0.1006 | 1.125 / 1.875 | [0.2188, 0.1875, 0.1562] |
| 4 | 2333 | 26 | 0.375 | 0.2109 | 0.8857 | 0.0 / 0.125 | [0.375, 0.3438, 0.293] |
| 5 | 3657 | 128 | 1.125 | 0.2051 | 0.208 | 0.0 / 0.125 | [0.3125, 0.3438, 0.1914] |
| 6 | 5010 | 396 | 24.5469 | 0.3666 | 0.4023 | 11.625 / 6.0 | [0.3125, 0.3125, 0.2109] |
| 7 | 8033 | 69 | 18.0312 | 0.5356 | 0.0967 | 1.125 / 2.375 | [0.5, 0.3594, 0.2188] |

step-1 gap: median 0.305, min 0.219, max 0.500; step-0 gaps {0.0}

### kv2p  (peak 37.3 GiB, state: fp32 + PACE48 codec applied as fake (not packed), nan_steps 0)
- pass flags: {'wcheck': True, 'storage': True, 'bitwise': True, 'graph': True, 'step0_gap_zero': True}; wcheck {'n': 200, 'linears_differ': 0, 'values_differ': 0}; storage_check {"3": {"n": 8032, "k_differ": 0, "v_differ": 0, "words_per_32": 2}, "7": {"n": 8032, "k_differ": 0, "v_differ": 0, "words_per_32": 2}}
- bitwise B8/24/50: True / True / True; graph B50/B1: True / True; graph info {"50": {"captured": 2, "failed": null, "replays": 2275}, "1": {"captured": 1, "failed": null, "replays": 8183}}

| prompt | len | first div | max gap before div | mean gap | argmax agree | ref/pk margin at div | gap step1..3 |
|---|---|---|---|---|---|---|---|
| 0 | 36 | 2 | 0.543 | 0.3092 | 0.1973 | 0.25 / 0.0 | [0.3848, 0.543] |
| 1 | 65 | 100 | 17.3438 | 0.8272 | 0.125 | 2.75 / 2.25 | [0.3438, 0.5859, 0.5371] |
| 2 | 89 | 94 | 2.7109 | 0.5547 | 0.1094 | 0.125 / 0.125 | [0.4375, 0.7773, 0.6445] |
| 3 | 1414 | 60 | 2.7578 | 0.5383 | 0.0869 | 0.125 / 0.125 | [0.3281, 0.375, 0.3242] |
| 4 | 2333 | 20 | 22.8125 | 1.6472 | 0.0352 | 13.375 / 10.875 | [0.3984, 0.75, 0.6094] |
| 5 | 3657 | 20 | 0.5625 | 0.3651 | 0.1562 | 0.0 / 0.125 | [0.424, 0.5625, 0.4062] |
| 6 | 5010 | 22 | 0.5469 | 0.3526 | 0.082 | 0.125 / 0.125 | [0.5469, 0.3828, 0.3984] |
| 7 | 8033 | 30 | 0.625 | 0.378 | 0.082 | 0.0 / 0.125 | [0.375, 0.4375, 0.5625] |

step-1 gap: median 0.392, min 0.328, max 0.547; step-0 gaps {0.0}

### bench B 50, 32K cap, n 1024

| run | tok/s | peak GiB | layout GiB | peak-layout GiB | graph |
|---|---|---|---|---|---|
| engine93hq kv4 eager | 432.3 | 27.09 | 26.83 | 0.26 | 0 cap / 0 replays |
| engine93hq kv4 graph | 476.0 | 27.27 | 26.83 | 0.44 | 2 cap / 2044 replays |
| engine93hq kv3 eager | 250.6 | 22.96 | 22.70 | 0.26 | 0 cap / 0 replays |
| engine93hq kv3 graph | 264.7 | 23.14 | 22.70 | 0.44 | 2 cap / 2044 replays |
| engine93hq kv2p eager | 236.9 | 19.02 | 18.58 | 0.44 | 0 cap / 0 replays |
| engine93hq kv2p graph | 251.2 | 19.21 | 18.58 | 0.63 | 2 cap / 2044 replays |
| engine93hp kv2p eager | 126.2 | 19.02 | | | |
| hybrid90 HF path (kv2 + PACE48, fake) | 306.4 | 12.79 | | | |
| hyb93b engine (kv2 + PACE48) | 230.2 | 76.37 | | | |
