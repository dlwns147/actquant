# Goal cards: a summary; CHARTER.md and process/goal_sources.md stay the source

## G-80 a state width cost model better than the best published state modelling (KV second)
- Deliverable: our own benchmark-free cost of bit widths for the recurrent state, then one for attention KV; a method of our own required: yes [G-80, G-81, G-90, G-94]. A hardware-friendly change of the storage codec at equal bits is allowed beside it [G-97].
- Final score: generated accuracy (MATH + ZebraLogic, 16,384 tokens, two seeds) at equal bytes, with no loss on long input (RULER-hard); accuracy is the verdict only and never defines, fits or calibrates the cost [G-89, D-151]. State error, KL and forecasts are diagnostics.
- Rivals: DP over GGA's 2K Eq. 8 ("DB7") 53.2 MATH / 66.8 Zebra at 6,998,368 B; GGA+PW rule 25.4 / 29.1 [E-0168 p4.md]; STEP+PW and PACE-4/8 7-20 points below the DP [E-0156]. KV: uniform K3 (KIVI g128); PM-KVQ: CHARTER.md.
- Later: packed engine at >= 6,000 tok/s per RTX PRO 6000 (now about 4,000) [D-151]; joint KV x state split [G-80].
- Dropped: stride-1 costs [G-51], costs from an all-2-bit base [G-57], head groups in state costs [G-62], gradient costs as our method [DEC-1217-d], JSD as the required score [G-87], K4 kept response and first-power width price [DEC-1219-ah, -ai], norm bound [E-0168], rank-1 residual carry [DEC-1220-a], golden-ratio and fixed subtractive dither [scouts/1220-0120-gemini/check/RESULT.md].
