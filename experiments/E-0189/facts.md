# E-0189 facts (2026-12-22)
- User: "GGAPW mixed precision 방법은 왜 3비트가 없지? 넣고 비교해야 할거 같은데" (why does GGA+PW have no 3-bit; add it and compare).
- The paper (arXiv 2610.39931) uses widths {2,4,6,8} "following STEPQuant" and keeps 32 heads FP16; no reason or width ablation found in the text we read.
- All plans at the 7 MB cap (6,998,368 B), costs = the same Eq. 8 table (calib152):
  | plan | 2 | 3 | 4 | 6 | 8 | 16 | bytes | Eq. 8 sum |
  | G7 (published rule) | 659 | - | 49 | 28 | 0 | 32 | 6,998,368 | 12.63 |
  | G7M3 (rule + 3 bit) | 638 | 37 | 32 | 29 | 0 | 32 | 6,996,576 | 11.63 |
  | DPM4 (no FP16 heads, no 3 bit) | 525 | - | 153 | 73 | 17 | 0 | 6,997,856 | 2.01 |
  | DB7 (no FP16 heads, 3 bit) | 491 | 69 | 113 | 76 | 19 | 0 | 6,998,368 | 1.87 |
- Scored before (E-0156, 120 items x 4 seeds, nearest): DPM4 - DB7 = MATH -4.2 [-7.7, -0.4] (simultaneous [-8.4, +0.1]), Zebra -2.5 [-7.5, +2.5].
- E-0156, larger budgets, GGA+PW - DP: 9.1 MB MATH -1.5 [-5.6, 2.7], Zebra -3.5 [-6.7, -0.6]; 10.1 MB MATH +2.1 [-1.0, 5.0], Zebra +2.9 [0.2, 5.8].
- E-0177, 7 MB: DB7 - G7 = MATH +22.7 [17.2, 28.1] (nearest), +39.0 with quad on DB7 only. This mixes menu, FP16 heads and (second number) quad.
