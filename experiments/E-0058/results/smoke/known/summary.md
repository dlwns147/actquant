| cell | n | correct | wrong_record | malformed (splice) | stops cap/eos/nl | mean n_gen | mean margin | mean gold first lp | wrong by position f/m/l | wrong rank dist | mean key err q (att layers) | mean stored-K err | mean state err q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp@8k | 200 | 200 | 0 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |
| b0@8k | 200 | 170 | 30 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 11/11/8 | {'+1': 30} | 0.0000 | 0.0000 | 0.0000 |
| prodW@8k | 200 | 170 | 30 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 11/11/8 | {'+1': 30} | 0.0000 | 0.0000 | 0.0000 |
| attnQK@8k | 200 | 170 | 30 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 11/11/8 | {'+1': 30} | 0.0000 | 0.0000 | 0.0000 |
| k8@8k | 200 | 189 | 11 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 6/3/2 | {'+1': 11} | 0.0000 | 0.0000 | 0.0000 |
| prodW_aff@8k | 200 | 175 | 25 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 10/8/7 | {'+1': 25} | 0.0000 | 0.0000 | 0.0000 |
| fp@32k | 200 | 198 | 2 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 1/0/1 | {'+1': 2} | 0.0000 | 0.0000 | 0.0000 |
| b0@32k | 200 | 173 | 27 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 7/12/8 | {'+1': 27} | 0.0000 | 0.0000 | 0.0000 |
| prodW@32k | 200 | 200 | 0 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |
| attnQK@32k | 200 | 200 | 0 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |
| k8@32k | 200 | 200 | 0 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |
| prodW_aff@32k | 200 | 200 | 0 | 0 (0) | 0/200/0 | 4.0 | 0.00 | 0.00 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |

| length | n | net b0-fp | [250th, 9750th] | AVAIL | rescues aff/k8/prodW/attnQK | DISC (aff-only, k8-only) | testable | decision |
|---|---|---|---|---|---|---|---|---|
| 8k | 200 | 30 | [21, 40] | True | 5/20/0/0 | 19 (2, 17) | True | open |
| 32k | 200 | 25 | [16, 35] | True | 27/27/27/27 | 0 (0, 0) | False | saturated (equal-spend contrast infeasible: neither qualifies nor closes) |

Verdict: HOLD; parked for lack of events: False

New errors (b0 correct -> arm wrong / malformed):
- 8k: {"prodW_aff": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "k8": {"newly_wrong": 1, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "prodW": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "attnQK": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}}
- 32k: {"prodW_aff": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "k8": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "prodW": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "attnQK": {"newly_wrong": 0, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}}
