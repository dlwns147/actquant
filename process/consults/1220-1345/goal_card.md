# Goal cards: a summary; CHARTER.md and process/goal_sources.md stay the source

## G-80 a state width cost model better than the best published state modelling (KV second)
- Deliverable: our own benchmark-free cost of bit widths for the recurrent state, then one for attention KV; a method of our own required: yes [G-80, G-81, G-90, G-94]. A hardware-friendly change of the storage codec at equal bits is allowed, and computed-rounding codec ideas are to be tried through the process [G-97, G-104] beside it [G-97].
- First (user G-106): establish causally whether state or KV error makes answers not end before non-termination is used as a score or price (restore arms).
- Final score: generated accuracy (MATH + ZebraLogic, 16,384 tokens, two seeds) at equal bytes, long input (RULER-hard) deferred by the user [G-99]; accuracy is the verdict only and never defines, fits or calibrates the cost [G-89, D-151]. State error, KL and forecasts are diagnostics.
- Published rounding rivals: 2609.39185 Weyl dither, stochastic rounding (2611.01864) [G-105].
- Rivals: DP over GGA's 2K Eq. 8 ("DB7") 53.2 MATH / 66.8 Zebra at 6,998,368 B (fresh set: 52.2 / 68.4 [E-0169 p5]); in hand, not ours yet: plan HX1017 66.2 / 78.2 [E-0169 p5], DB7 + subtractive quad dither 68.4 / 70.7 [E-0170 fin]; GGA+PW rule 25.4 / 29.1 [E-0168 p4.md]; STEP+PW and PACE-4/8 7-20 points below the DP [E-0156]. KV: uniform K3 (KIVI g128); PM-KVQ: CHARTER.md.
- Later: packed engine at >= 6,000 tok/s per RTX PRO 6000 (now about 4,000; E-0171 optimizing, G-100) [D-151]; joint KV x state split [G-80].
- Dropped: stride-1 costs [G-51], costs from an all-2-bit base [G-57], head groups in state costs [G-62], gradient costs as our method [DEC-1217-d], JSD as the required score [G-87], K4 kept response and first-power width price [DEC-1219-ah, -ai], norm bound [E-0168], rank-1 residual carry [DEC-1220-a], golden-ratio and fixed subtractive dither [scouts/1220-0120-gemini/check/RESULT.md].
