| cell | n | correct | wrong_record | malformed (splice) | stops cap/eos/nl | mean n_gen | mean margin | mean gold first lp | wrong by position f/m/l | wrong rank dist | mean key err q (att layers) | mean stored-K err | mean state err q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp@8k | 200 | 200 | 0 | 0 (0) | 0/200/0 | 4.0 | 8.85 | -0.01 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |
| b0@8k | 200 | 193 | 5 | 2 (1) | 0/200/0 | 4.0 | 5.20 | -0.23 | 2/0/3 | {'-1': 1, '+2-3': 2, '+>10': 1, '+1': 1} | 0.3060 | 0.3912 | 0.2630 |
| prodW@8k | 200 | 192 | 8 | 0 (0) | 0/200/0 | 4.0 | 5.05 | -0.24 | 2/1/5 | {'-4-10': 2, '-1': 4, '+2-3': 1, '+1': 1} | 0.3033 | 0.3876 | 0.2498 |
| attnQK@8k | 200 | 190 | 9 | 1 (1) | 0/200/0 | 4.0 | 5.00 | -0.30 | 3/2/4 | {'-2-3': 1, '-1': 4, '->10': 1, '+2-3': 1, '+1': 1, '+>10': 1} | 0.2860 | 0.3757 | 0.2586 |
| k8@8k | 200 | 194 | 6 | 0 (0) | 0/200/0 | 4.0 | 5.81 | -0.17 | 3/1/2 | {'-2-3': 1, '-1': 3, '+1': 1, '+4-10': 1} | 0.2936 | 0.2784 | 0.2596 |
| prodW_aff@8k | 200 | 189 | 9 | 2 (0) | 0/200/0 | 4.0 | 5.30 | -0.22 | 3/2/4 | {'-4-10': 2, '-2-3': 1, '-1': 2, '+2-3': 1, '+1': 2, '+>10': 1} | 0.3058 | 0.3904 | 0.2607 |
| fp@32k | 200 | 197 | 3 | 0 (0) | 0/200/0 | 4.0 | 8.06 | -0.03 | 1/1/1 | {'+4-10': 1, '+1': 1, '-1': 1} | 0.0000 | 0.0000 | 0.0000 |
| b0@32k | 200 | 181 | 19 | 0 (0) | 0/200/0 | 4.0 | 4.29 | -0.43 | 5/8/6 | {'->10': 2, '-1': 5, '+>10': 4, '+1': 5, '-2-3': 2, '-4-10': 1} | 0.3141 | 0.3953 | 0.2767 |
| prodW@32k | 200 | 183 | 15 | 2 (1) | 0/200/0 | 4.0 | 4.22 | -0.45 | 5/6/4 | {'+>10': 4, '-1': 4, '+4-10': 2, '-2-3': 2, '-4-10': 1, '->10': 1, '+1': 1} | 0.3126 | 0.3939 | 0.2659 |
| attnQK@32k | 200 | 188 | 12 | 0 (0) | 0/200/0 | 4.0 | 4.45 | -0.32 | 2/4/6 | {'-1': 5, '+2-3': 1, '-2-3': 2, '+>10': 2, '+1': 1, '-4-10': 1} | 0.2925 | 0.3789 | 0.2709 |
| k8@32k | 200 | 195 | 5 | 0 (0) | 0/200/0 | 4.0 | 5.10 | -0.19 | 0/2/3 | {'-1': 3, '+>10': 1, '-2-3': 1} | 0.3016 | 0.2907 | 0.2712 |
| prodW_aff@32k | 200 | 183 | 15 | 2 (1) | 0/200/0 | 4.0 | 4.22 | -0.45 | 5/6/4 | {'+>10': 4, '-1': 4, '+4-10': 2, '-2-3': 2, '-4-10': 1, '->10': 1, '+1': 1} | 0.3126 | 0.3939 | 0.2659 |

| length | n | net b0-fp | [250th, 9750th] | AVAIL | rescues aff/k8/prodW/attnQK | DISC (aff-only, k8-only) | testable | decision |
|---|---|---|---|---|---|---|---|---|
| 8k | 200 | 5 | [1, 10] | False | 2/3/3/2 | 1 (0, 1) | True | closes |
| 32k | 200 | 16 | [8, 25] | False | 11/15/11/12 | 4 (0, 4) | False | saturated (equal-spend contrast infeasible: neither qualifies nor closes) |

Verdict: KILL; parked for lack of events: False

New errors (b0 correct -> arm wrong / malformed):
- 8k: {"prodW_aff": {"newly_wrong": 6, "newly_malformed": 1, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "k8": {"newly_wrong": 3, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 1}, "prodW": {"newly_wrong": 6, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "attnQK": {"newly_wrong": 6, "newly_malformed": 1, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}}
- 32k: {"prodW_aff": {"newly_wrong": 7, "newly_malformed": 2, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 2}, "k8": {"newly_wrong": 1, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "prodW": {"newly_wrong": 7, "newly_malformed": 2, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 2}, "attnQK": {"newly_wrong": 5, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 3}}
