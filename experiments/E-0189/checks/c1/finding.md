# E-0189 finding
On Qwen3.5-4B (AWQ W4, K3 KV), 634 items (88 MATH, 546 Zebra), cap 16,384, state <= 6,998,368 B, nearest rounding: GGA+PW's loss at 7 MB comes from its 32 forced FP16 heads, not from the missing 3-bit width.
Published 25.4 %; 3 bit added 18.1 % (-7.3 [-10.6, -4.1]); reserve removed with 3 bit 67.5 %. RESERVE +27.3 [18.2, 37.5] MATH, +47.3 [43.0, 51.5] Zebra; RESERVE - WIDTH > 0 on both tasks.
3 bit without the reserve: +3.0 [-0.3, 6.3], unresolved. With quad on both, HX1017 - G7M3 = +50.2 [45.9, 54.3] pooled, unresolved on MATH (+8.0 [-1.1, 17.1]); about 215 of G7M3 + quad's Zebra failures are missing or malformed grids,
and crediting all finished errors leaves it at 70.7 % against 85.9 %.
Limits: one model, one tight budget (a larger budget pays less for the reserve); one seed per item; no statement about which cost model is better.
