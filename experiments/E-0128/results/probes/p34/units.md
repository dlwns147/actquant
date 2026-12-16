n valid traces per length bin (0-2K,2-4K,4-8K,8-16K): old [120, 120, 90, 60] new [115, 97, 73, 26]
Spearman of 96 group costs, new (W16 traces) vs old (p24), per width and bin; and weighted-over-bins (p10 length weights)
| width | bin0 | bin1 | bin2 | bin3 | bin-weighted (clip>=0) |
|---|---|---|---|---|---|
| 16 | 0.99 | 0.30 | 0.14 | 0.27 | 0.86 |
| 8 | 0.99 | 0.44 | 0.34 | 0.37 | 0.86 |
| 6 | 0.99 | 0.80 | 0.78 | 0.66 | 0.94 |
| 4 | 0.99 | 0.96 | 0.94 | 0.89 | 0.99 |
| 2 | 1.00 | 1.00 | 0.99 | 0.98 | 1.00 |
old p24 bin 0: state median SE 2.61e-07, within 2 SE 0.00, negative 0.00
old p24 bin 1: state median SE 3.08e-07, within 2 SE 0.55, negative 0.20
old p24 bin 2: state median SE 2.83e-07, within 2 SE 0.59, negative 0.39
old p24 bin 3: state median SE 4.00e-07, within 2 SE 0.49, negative 0.06
new W16 traces bin 0: state median SE 2.85e-07, within 2 SE 0.00, negative 0.00
new W16 traces bin 1: state median SE 3.35e-07, within 2 SE 0.45, negative 0.01
new W16 traces bin 2: state median SE 3.69e-07, within 2 SE 0.63, negative 0.39
new W16 traces bin 3: state median SE 6.04e-07, within 2 SE 0.61, negative 0.20
weighted-cost total per width (sum over 96 groups, x1e-6): w16 old 124.8 new 131.3; w8 old 135.2 new 140.7; w6 old 233.1 new 230.8; w4 old 1063.5 new 995.7; w2 old 6897.0 new 6555.8;

DW16_82 plan: state bytes 9078880, mean peak 82.175 MB, state width hist {'2': 280, '4': 192, '6': 176, '8': 120, '16': 0, '32': 0}, predicted JSD sum 6.338e-04
heads whose width differs (of 768): DW16_82 vs DW82 0, DW16_82 vs DG82 192, DW82 vs DG82 192
groups (of 96) that differ: DW16_82 vs DW82 0, DW16_82 vs DG82 24, DW82 vs DG82 24; DW16_82 agrees with DG82 where DW82 differs from DG82: 0 of 24