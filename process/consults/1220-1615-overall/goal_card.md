# Goal cards: a summary; CHARTER.md and process/goal_sources.md stay the source

## G-80 a state width cost model better than the best published state modelling (KV second)
- Deliverable: our own benchmark-free cost of bit widths for the recurrent state, then one for attention KV; a method of our own required: yes [G-80, G-81, G-90, G-94]. A hardware-friendly codec change at equal bits is allowed; computed-rounding ideas tried beside it [G-97, G-104].
- First (user G-107, G-108) [disputed: 12-20]: the width COST MODEL itself; HX1017 + quad (existing allocation + existing codec) is not progress on it; selectors, codec variants, infra are side work (PI reading, asked 12-20). Beside it (G-106) [disputed: 12-20]: establish causally whether state or KV error makes answers not end before non-termination is a score or price (E-0176).
- Final score: generated accuracy (MATH + ZebraLogic, 16,384 tokens, two seeds (PI reading, asked 12-20)) at equal bytes, long input (RULER-hard) deferred by the user [G-99]; accuracy is the verdict only and never defines, fits or calibrates the cost [G-89, D-151]. State error, KL and forecasts are diagnostics.
- Published rounding rivals: 2609.39185 Weyl dither, stochastic rounding (2611.01864) [G-105].
- Rivals: DP over GGA's 2K Eq. 8 ("DB7") 53.2 MATH / 66.8 Zebra at 6,998,368 B (fresh: 52.2 / 68.4); in hand, not ours yet: plan HX1017 66.2 / 78.2 [E-0169 p5], HX1017 + quad 77.8 / 85.9 [E-0173 p4] (strongest observed; the bar for our model (PI reading, asked 12-20)), DB7 + subtractive quad dither 68.4 / 70.7 [E-0170 fin]; GGA+PW rule 25.4 / 29.1 [E-0168 p4.md]; KV: uniform K3 (KIVI g128), PM-KVQ.
- Later: packed engine >= 6,000 tok/s per RTX PRO 6000 (PI reading of "vllm급 처리량", asked 12-20) [D-151]; joint KV x state split [G-80].
- Dropped: stride-1 [G-51], 2-bit-base costs [G-57], head groups [G-62], gradient as ours [DEC-1217-d], JSD required [G-87], K4, first-power, norm bound, rank-1, fixed dither, published Weyl/SR [E-0175].
