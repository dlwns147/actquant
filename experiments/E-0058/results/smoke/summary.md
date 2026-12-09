| cell | n | correct | wrong_record | malformed (splice) | stops cap/eos/nl | mean n_gen | mean margin | mean gold first lp | wrong by position f/m/l | wrong rank dist | mean key err q (att layers) | mean stored-K err | mean state err q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 8.00 | -0.00 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |
| b0@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 5.50 | -0.02 | 0/0/0 | {} | 0.2890 | 0.3999 | 0.2627 |
| prodW@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 4.12 | -0.08 | 0/0/0 | {} | 0.2997 | 0.3968 | 0.2516 |
| attnQK@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 6.88 | -0.01 | 0/0/0 | {} | 0.2727 | 0.3856 | 0.2553 |
| k8@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 6.19 | -0.01 | 0/0/0 | {} | 0.2758 | 0.2888 | 0.2590 |
| prodW_aff@8k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 5.06 | -0.03 | 0/0/0 | {} | 0.2989 | 0.3988 | 0.2614 |
| fp@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 7.94 | -0.00 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |
| b0@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 3.12 | -0.14 | 0/0/0 | {} | 0.3012 | 0.4107 | 0.2723 |
| prodW@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 1.50 | -0.79 | 0/0/0 | {} | 0.3151 | 0.4092 | 0.2644 |
| attnQK@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 1.62 | -0.88 | 0/0/0 | {} | 0.3046 | 0.3924 | 0.2688 |
| k8@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 3.62 | -0.16 | 0/0/0 | {} | 0.2991 | 0.3113 | 0.2682 |
| prodW_aff@32k | 1 | 1 | 0 | 0 (0) | 0/1/0 | 4.0 | 1.50 | -0.79 | 0/0/0 | {} | 0.3151 | 0.4092 | 0.2644 |

| length | n | net b0-fp | [250th, 9750th] | AVAIL | rescues aff/k8/prodW/attnQK | DISC (aff-only, k8-only) | testable | decision |
|---|---|---|---|---|---|---|---|---|
| 8k | 1 | 0 | [0, 0] | False | 0/0/0/0 | 0 (0, 0) | True | closes |
| 32k | 1 | 0 | [0, 0] | False | 0/0/0/0 | 0 (0, 0) | False | saturated (equal-spend contrast infeasible: neither qualifies nor closes) |

Verdict: KILL; parked for lack of events: True

New errors (b0 correct -> arm wrong / malformed):
- 8k: {"prodW_aff": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "k8": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "prodW": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "attnQK": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}}
- 32k: {"prodW_aff": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "k8": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "prodW": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "attnQK": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}}
