## B. on-policy teacher scoring (p26_math30 x seeds 0,1; rows with n_gen>=512; paired pairs 60)
DG82: mean per-token teacher NLL (all tokens) 0.3513, first 1K 0.2601, first 2K 0.3053, absent-from-top128 0.00 %, rows with drift onset 9/47 (n>=3000)
DW82: mean per-token teacher NLL (all tokens) 0.3719, first 1K 0.2599, first 2K 0.3079, absent-from-top128 0.00 %, rows with drift onset 13/54 (n>=3000)
- teacher NLL of student tokens, first 1K (before drift): n 60, DG82 − DW82 = +0.0002517 ± 0.00693 (z +0.0)
- teacher NLL of student tokens, first 2K (before drift): n 54, DG82 − DW82 = -0.0005583 ± 0.00855 (z -0.1)
- teacher NLL, whole generation: n 60, DG82 − DW82 = -0.02062 ± 0.0086 (z -2.4)
- teacher NLL, last 2K (n>=4000): n 39, DG82 − DW82 = -0.01392 ± 0.0143 (z -1.0)
- drift onset position (rows where both drift): n 5, DG82 − DW82 = -800 ± 663 (z -1.2)
- has drift onset (0/1), rows with n>=3000 both: n 46, DG82 − DW82 = -0.08696 ± 0.075 (z -1.2)
- teacher p(<|im_end|>) mean over positions, capped rows (both capped): n 8, DG82 − DW82 = +5.017e-10 ± 2.02e-09 (z +0.2)
- teacher p(<|im_end|>) max over positions, capped rows (both capped): n 8, DG82 − DW82 = -2.517e-06 ± 6.41e-06 (z -0.4)

### per-1K-block teacher NLL (paired over rows with both having that block)
| block (K tokens) | n | DG82 | DW82 | DG−DW ± SE |
|---|---|---|---|---|
| 0-1 | 60 | 0.2601 | 0.2599 | +0.0003 ± 0.0069 |
| 1-2 | 54 | 0.3499 | 0.3490 | +0.0009 ± 0.0140 |
| 2-3 | 46 | 0.4019 | 0.3900 | +0.0120 ± 0.0156 |
| 3-4 | 39 | 0.4255 | 0.4332 | -0.0077 ± 0.0149 |
| 4-5 | 33 | 0.4029 | 0.4406 | -0.0378 ± 0.0190 |
| 5-6 | 26 | 0.4236 | 0.4291 | -0.0054 ± 0.0198 |
| 6-7 | 24 | 0.4187 | 0.4275 | -0.0088 ± 0.0244 |
| 7-8 | 21 | 0.4036 | 0.4480 | -0.0445 ± 0.0237 |
| 8-9 | 19 | 0.4370 | 0.4123 | +0.0247 ± 0.0273 |
| 9-10 | 15 | 0.4206 | 0.4567 | -0.0362 ± 0.0210 |
| 10-11 | 14 | 0.4223 | 0.3694 | +0.0529 ± 0.0241 |
| 11-12 | 13 | 0.4258 | 0.4219 | +0.0039 ± 0.0316 |
| 12-13 | 12 | 0.4062 | 0.4626 | -0.0563 ± 0.0444 |
| 13-14 | 9 | 0.5176 | 0.4480 | +0.0696 ± 0.0297 |
| 14-15 | 8 | 0.4433 | 0.4649 | -0.0216 ± 0.0467 |
| 15-16 | 8 | 0.4662 | 0.4310 | +0.0351 ± 0.0398 |

### same-row split by who capped
- only DW82 capped: NLL first 2K: n 6, DG82 − DW82 = -0.04463 ± 0.0174 (z -2.6)
- only DW82 capped: NLL whole: n 6, DG82 − DW82 = -0.06522 ± 0.0212 (z -3.1)
- only DG82 capped: NLL first 2K: n 4, DG82 − DW82 = +0.09577 ± 0.0314 (z +3.0)
- only DG82 capped: NLL whole: n 4, DG82 − DW82 = +0.08157 ± 0.0152 (z +5.4)
- both capped: NLL first 2K: n 8, DG82 − DW82 = -0.01225 ± 0.0299 (z -0.4)
- both capped: NLL whole: n 8, DG82 − DW82 = +0.003952 ± 0.00815 (z +0.5)
- neither: NLL first 2K: n 36, DG82 − DW82 = -0.001317 ± 0.00836 (z -0.2)
- neither: NLL whole: n 42, DG82 − DW82 = -0.02866 ± 0.0102 (z -2.8)