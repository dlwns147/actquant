## Hybrid W4 arms (Qwen3.5-4B, packed W4 awqclipstd + packed KIVI/Hadamard KV, FP32 GDN state, greedy, non-thinking)

| arm | cell | n | score | FP score (same ids) | FP - arm (mean, SE) | arm worse / equal / better | capped | mean gen tok | max |
|---|---|---|---|---|---|---|---|---|---|
| kv2p | A | 20 | 0.244 | 0.418 | +0.174 ± 0.080 | 11 / 6 / 3 | 0.350 | 2387 | 3072 |
| kv2p | B | 80 | 0.188 | 0.525 | +0.338 ± 0.059 | 29 / 49 / 2 | 0.800 | 8363 | 9216 |
| kv3 | A | 20 | 0.379 | 0.418 | +0.040 ± 0.077 | 8 / 9 / 3 | 0.100 | 1768 | 3072 |
| kv3 | B | 80 | 0.263 | 0.525 | +0.263 ± 0.073 | 30 / 41 / 9 | 0.700 | 8157 | 9216 |
| kv4 | A | 20 | 0.384 | 0.418 | +0.034 ± 0.067 | 9 / 9 / 2 | 0.100 | 1786 | 3072 |
| kv4 | B | 80 | 0.237 | 0.525 | +0.287 ± 0.076 | 33 / 37 / 10 | 0.688 | 8130 | 9216 |

## Failure types per arm and cell

| arm | cell | type | n | mean score | mean gen tok |
|---|---|---|---|---|---|
| kv2p | A | capped | 3 | 0.303 | 3072 |
| kv2p | A | capped_loop | 4 | 0.174 | 3072 |
| kv2p | A | missing_rows | 1 | 0.985 | 2123 |
| kv2p | A | parse_fail | 1 | 0.000 | 1898 |
| kv2p | A | wrong_rows | 11 | 0.208 | 2020 |
| kv2p | B | capped | 30 | 0.000 | 9216 |
| kv2p | B | capped_loop | 30 | 0.000 | 9216 |
| kv2p | B | capped_loop_solved | 1 | 1.000 | 9216 |
| kv2p | B | capped_solved | 3 | 1.000 | 9216 |
| kv2p | B | correct_no_trace | 1 | 1.000 | 1907 |
| kv2p | B | correct_trace | 10 | 1.000 | 4836 |
| kv2p | B | unsafe_solution_text | 5 | 0.000 | 5785 |
| kv3 | A | capped | 1 | 0.000 | 3072 |
| kv3 | A | capped_loop | 1 | 0.367 | 3072 |
| kv3 | A | missing_rows | 2 | 0.988 | 1270 |
| kv3 | A | parse_fail | 1 | 0.000 | 1111 |
| kv3 | A | wrong_rows | 15 | 0.348 | 1704 |
| kv3 | B | capped | 31 | 0.000 | 9216 |
| kv3 | B | capped_loop | 25 | 0.000 | 9216 |
| kv3 | B | correct_trace | 21 | 1.000 | 5682 |
| kv3 | B | unsafe_solution_text | 3 | 0.000 | 5706 |
| kv4 | A | capped | 1 | 0.000 | 3072 |
| kv4 | A | capped_loop | 1 | 0.185 | 3072 |
| kv4 | A | missing_rows | 2 | 0.980 | 1280 |
| kv4 | A | wrong_rows | 16 | 0.346 | 1688 |
| kv4 | B | capped | 31 | 0.000 | 9216 |
| kv4 | B | capped_loop | 24 | 0.000 | 9216 |
| kv4 | B | correct_trace | 19 | 1.000 | 6265 |
| kv4 | B | unsafe_solution_text | 4 | 0.000 | 2935 |
| kv4 | B | wrong_trace | 2 | 0.000 | 6376 |

## Signals per arm and cell (mean over items of per-token mean margin / entropy; first-token margin)

| arm | cell | margin | entropy | first margin |
|---|---|---|---|---|
| kv2p | A | 10.80 | 0.025 | 1.46 |
| kv2p | B | 9.90 | 0.093 | 1.31 |
| kv3 | A | 11.71 | 0.024 | 1.37 |
| kv3 | B | 11.79 | 0.025 | 0.26 |
| kv4 | A | 11.78 | 0.026 | 1.37 |
| kv4 | B | 11.76 | 0.029 | 0.26 |

## Examples (lowest / highest score per arm and cell)

- kv2p A loss A|W233_2k_1_filtered: score 0.000 (FP 0.000), type wrong_rows, gen 1279/3072, first_margin 2.25, mean margin 11.41, mean ent 0.020; head: `'PPIN\tProperty Name\tParcel Number\tAppraisal Date\tChanged Date\tRendition Date\n17564\tADVANCE AUTO PARTS\t0808M-01-004.007\t3/22/2019\t5/22/2020\t3/23/2020\n22168\tADVANC'` tail: `'OORS INC\t0703D-01-007.001\t4/26/2019\t1/24/2020\t1/23/2020\n15727\tALLSTATE INSURANCE CO #70339\tL\t5/4/2020\t5/4/2020\t3/30/2020'`
- kv2p A win A|W276_2k_2: score 0.985 (FP 0.765), type missing_rows, gen 2123/3072, first_margin 0.38, mean margin 12.51, mean ent 0.010; head: `'000169-0000\tWOOD ROBERT J,WOOD PATIENCE A\t19909 MICHIGAN AVE, ODESSA\t7/17/2014\t$530,000\tNO\n000173-0000\tSMILEY A DOUGLAS,SMILEY MONICA R\t19645 MICHIGAN AVE, ODES'` tail: `'999\t$161,200\tYES\n000173-0524\tNEIDHARDT BRYAN A,NEIDHARDT MELISSA A\t19518 SHADY HAMMOCK LN, ODESSA\t2/20/2018\t$775,000\tYES'`
- kv2p B loss B|193: score 0.000 (FP 1.000), type capped, gen 9216/9216, first_margin 0.88, mean margin 11.99, mean ent 0.024; head: `'To solve the problem with numbers [30, 35, 12, 49] and target 30, we will follow the search procedure described.\n\n**Initial Number Set:** [30, 35, 12, 49], Targ'` tail: `'  - Try $30 - 12 = 18$.\n   - New set: [18, 35, 49].\n   - Try $49 - 35 = 14$.\n   - New set: [14, 18].\n   - Try $18 - 14 ='`
- kv2p B win B|28: score 1.000 (FP 1.000), type correct_no_trace, gen 1907/9216, first_margin 1.62, mean margin 7.85, mean ent 0.196; head: `'To solve the problem with numbers `[6, 34, 29, 34]` and target `36`, we will follow the search procedure described.\n\n**Initial Number Set:** `[6, 34, 29, 34]`, '` tail: `'t <= 2000: 1, 7, 36 are within limits.\n\nThe solution is valid.\n\n<Solution>\n34 / 34 = 1\n6 + 1 = 7\n29 + 7 = 36\n</Solution>'`
- kv3 A loss A|W233_2k_1_filtered: score 0.000 (FP 0.000), type wrong_rows, gen 1438/3072, first_margin 3.38, mean margin 12.51, mean ent 0.008; head: `'PPIN\tProperty Name\tParcel Number\tAppraisal Date\tChanged Date\tRendition Date\n17564\tADVANCE AUTO PARTS #101408\t0808M-01-004.007\t3/22/2019\t5/22/2020\t3/23/2020\n2216'` tail: `'020\n7336\tALLEN BEVERAGE\tL\t7/15/1995\t7/11/2019\t3/29/2019\n15727\tALLSTATE INSURANCE CO #70339\tL\t5/4/2020\t5/4/2020\t3/30/2020'`
- kv3 A win A|W80_2k_1: score 0.993 (FP 0.000), type missing_rows, gen 1796/3072, first_margin 3.0, mean margin 13.54, mean ent 0.001; head: `'ASUS Zenfone 8 128GB, Handy\t€ 599,00\nXiaomi Mi 10 128GB, Handy\t€ 479,00\nSamsung Galaxy S20 FE 128GB, Handy\t€ 486,90\nSamsung Galaxy S20 FE 128GB, Handy\t€ 486,90\n'` tail: `'axy A32 5G 128GB, Handy\t€ 306,00\nSamsung Galaxy S20 FE 5G 128GB, Handy\t€ 634,00\nSamsung Galaxy A51 128GB, Handy\t€ 343,00'`
- kv3 B loss B|193: score 0.000 (FP 1.000), type capped_loop, gen 9216/9216, first_margin 0.0, mean margin 11.47, mean ent 0.028; head: `'# Search Procedure\nInitial number set: [30, 35, 12, 49], target: 30. Options for choosing two numbers: [(30, 35), (30, 12), (30, 49), (35, 12), (35, 49), (12, 4'` tail: `' covered)\n  |- Pick two numbers (35, 49) ... (Already covered)\n  |- Pick two numbers (12, 49) ... (Already covered)\n  |-'`
- kv3 B win B|28: score 1.000 (FP 1.000), type correct_trace, gen 2414/9216, first_margin 0.38, mean margin 11.12, mean ent 0.017; head: `'# Search Procedure\nInitial number set: [6, 34, 29, 34], target: 36. Options for choosing two numbers: [(34, 6), (34, 29), (34, 34), (29, 6), (29, 34), (34, 34)]'` tail: `'tep: 29 + 6 = 35\n\nOutput the solution in the required format:\n<Solution>\n29 + 6 = 35\n34 / 34 = 1\n1 + 35 = 36\n</Solution>'`
- kv4 A loss A|W233_2k_1_filtered: score 0.000 (FP 0.000), type wrong_rows, gen 1438/3072, first_margin 3.38, mean margin 12.57, mean ent 0.007; head: `'PPIN\tProperty Name\tParcel Number\tAppraisal Date\tChanged Date\tRendition Date\n17564\tADVANCE AUTO PARTS #101408\t0808M-01-004.007\t3/22/2019\t5/22/2020\t3/23/2020\n2216'` tail: `'020\n7336\tALLEN BEVERAGE\tL\t7/15/1995\t7/11/2019\t3/29/2019\n15727\tALLSTATE INSURANCE CO #70339\tL\t5/4/2020\t5/4/2020\t3/30/2020'`
- kv4 A win A|W80_2k_1: score 0.993 (FP 0.000), type missing_rows, gen 1796/3072, first_margin 3.0, mean margin 13.55, mean ent 0.001; head: `'ASUS Zenfone 8 128GB, Handy\t€ 599,00\nXiaomi Mi 10 128GB, Handy\t€ 479,00\nSamsung Galaxy S20 FE 128GB, Handy\t€ 486,90\nSamsung Galaxy S20 FE 128GB, Handy\t€ 486,90\n'` tail: `'axy A32 5G 128GB, Handy\t€ 306,00\nSamsung Galaxy S20 FE 5G 128GB, Handy\t€ 634,00\nSamsung Galaxy A51 128GB, Handy\t€ 343,00'`
- kv4 B loss B|193: score 0.000 (FP 1.000), type capped, gen 9216/9216, first_margin 0.0, mean margin 12.19, mean ent 0.013; head: `'# Search Procedure\nInitial number set: [30, 35, 12, 49], target: 30. Options for choosing two numbers: [(30, 35), (30, 12), (30, 49), (35, 12), (35, 49), (12, 4'` tail: `'aluate 42 != 30, drop this branch.\n       |- Try 35 * 7 = 245. Evaluate 245 != 30, drop this branch.\n       |- Try 35 / '`
- kv4 B win B|28: score 1.000 (FP 1.000), type correct_trace, gen 2271/9216, first_margin 0.38, mean margin 11.06, mean ent 0.019; head: `'# Search Procedure\nInitial number set: [6, 34, 29, 34], target: 36. Options for choosing two numbers: [(34, 6), (34, 29), (34, 34), (29, 6), (29, 34), (34, 34)]'` tail: `'tep: 29 + 6 = 35\n\nOutput the solution in the required format:\n<Solution>\n29 + 6 = 35\n34 / 34 = 1\n1 + 35 = 36\n</Solution>'`
