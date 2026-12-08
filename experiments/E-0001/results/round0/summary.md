## Inventory (S0): per task, 16K pool

| task | pool clusters | exposed | eligible clusters | eligible rows/items | unresolved rows | extra |
|---|---|---|---|---|---|---|
| H:json_kv | 600 | 227 | 373 | 373 | 0 | not seen as in-prompt demo: 373 |
| H:kilt_nq | 993 | 201 | 792 | 4752 | 0 | not seen as in-prompt demo: 792 |
| H:kilt_triviaqa | 976 | 220 | 756 | 4536 | 0 | not seen as in-prompt demo: 756 |
| H:kilt_hotpotqa | 987 | 234 | 753 | 2259 | 0 | not seen as in-prompt demo: 753 |
| H:kilt_popqa | 147 | 144 | 3 | 18 | 0 | not seen as in-prompt demo: 0 |
| H:msmarco_rerank_psg | 41 | 41 | 0 | 0 | 0 | not seen as in-prompt demo: 0 |
| H:icl_trec_coarse | 500 | 500 | 0 | 0 | 0 | not seen as in-prompt demo: 0 |
| H:icl_trec_fine | 500 | 500 | 0 | 0 | 0 | not seen as in-prompt demo: 0 |
| H:icl_banking77 | 3076 | 701 | 2375 | 2377 | 0 | not seen as in-prompt demo: 2375 |
| H:icl_clinic150 | 3100 | 708 | 2392 | 2392 | 0 | not seen as in-prompt demo: 2392 |
| L:qasper | 206 (qasper+qasper_e, 424 items) | 206 | 0 | 0 | 0 | fit 16K untruncated: 0 |
| L:trec | 372 (trec+trec_e, 500 items) | 372 | 0 | 0 | 0 | fit 16K untruncated: 0 |
| L:triviaqa | 268 (triviaqa+triviaqa_e, 500 items) | 268 | 0 | 0 | 0 | fit 16K untruncated: 0 |
| L:samsum | 429 (samsum+samsum_e, 500 items) | 429 | 0 | 0 | 0 | fit 16K untruncated: 0 |
| L:qmsum | 35 (qmsum, 200 items) | 35 | 0 | 0 | 0 | fit 16K untruncated: 0 |
| L:multi_news | 484 (multi_news+multi_news_e, 494 items) | 484 | 0 | 0 | 0 | fit 16K untruncated: 0 |
| L:lcc | 789 (lcc+lcc_e, 800 items) | 789 | 0 | 0 | 0 | fit 16K untruncated: 0 |
| L:repobench-p | 789 (repobench-p+repobench-p_e, 800 items) | 789 | 0 | 0 | 0 | fit 16K untruncated: 0 |

TREC coarse/fine shared eligible clusters: 0. json_kv generator scripts found: [].
KA1: 20/20 seeded used items flagged; re-insert test {'helmet_kilt_nq': [792, 792], 'longbench_qasper': [0, 0]}; passed=True.
Light-vs-full HELMET selection replication at 16K: 30/33 identical.
HELMET output groups (model x length x task x row signature): {'hash-verified': 66, 'count-matched (hash not checkable at this length/model)': 49}
Other hash-bearing files: 2466; rows with hashes 748118, mapped 21435; LongBench unresolved: {}

HELMET rescoring of archived generations: 850 files, 850 exact on hash, score==metric, rescore and recorded mean.
Resolved settings (HELMET dir, task, (samples, rows)): m_helmet200_a100/icl_banking77/(200, 200): 8; m_helmet200_a100/icl_clinic150/(200, 200): 8; m_helmet200_a100/icl_trec_coarse/(200, 200): 8; m_helmet200_a100/icl_trec_fine/(200, 200): 8; m_helmet200_a100/json_kv/(200, 200): 8; m_helmet200_a100/kilt_hotpotqa/(200, 200): 8; m_helmet200_a100/kilt_nq/(200, 200): 8; m_helmet200_a100/kilt_popqa/(200, 200): 8; m_helmet200_a100/kilt_triviaqa/(200, 200): 8; m_helmet200_a100/msmarco_rerank_psg/(200, 200): 8; m_helmet50_a100/icl_banking77/(50, 0): 77; m_helmet50_a100/icl_clinic150/(50, 0): 77; m_helmet50_a100/icl_trec_coarse/(50, 0): 77; m_helmet50_a100/icl_trec_fine/(50, 0): 77; m_helmet50_a100/json_kv/(50, 0): 77; m_helmet50_a100/kilt_hotpotqa/(50, 50): 77; m_helmet50_a100/kilt_nq/(50, 50): 77; m_helmet50_a100/kilt_popqa/(50, 50): 77; m_helmet50_a100/kilt_triviaqa/(50, 50): 77; m_helmet50_a100/msmarco_rerank_psg/(100, 50): 77

## Outcome checks

Ordered outcome: **I**

- grid verdict outputs (HELMET-200 + LB16K) missing at 4.548
- grid verdict outputs (HELMET-200 + LB16K) missing at 4.750
- grid verdict outputs (HELMET-200 + LB16K) missing at 4.953
- grid verdict outputs (HELMET-200 + LB16K) missing at 5.155
- grid verdict outputs (HELMET-200 + LB16K) missing at 5.357
- grid verdict outputs (HELMET-200 + LB16K) missing at 5.559
- grid verdict outputs (HELMET-200 + LB16K) missing at 5.762
- grid verdict outputs (HELMET-200 + LB16K) missing at 5.964
- grid verdict outputs (HELMET-200 + LB16K) missing at 6.165
- grid verdict outputs (HELMET-200 + LB16K) missing at 6.368
- no complete variance-source arm vs both comparators on the verdict (HELMET-200 + LB16K at all 10 budgets)
- zero-eligible tasks: ['H:msmarco_rerank_psg', 'H:icl_trec_coarse', 'H:icl_trec_fine', 'L:qasper', 'L:trec', 'L:triviaqa', 'L:samsum', 'L:qmsum', 'L:multi_news', 'L:lcc', 'L:repobench-p']
- complete-source budgets on the verdict (HELMET-200+LB16K): {'s0le': {'knapsack': ['4.548', '5.155', '5.357', '5.762'], 'grid': []}, 'rjsd': {'knapsack': [], 'grid': []}, 'sgap': {'knapsack': ['5.357'], 'grid': []}, 'genome': {'knapsack': [], 'grid': []}, 'cpf': {'knapsack': [], 'grid': []}}

## Known-answer tests

- KA1 (inventory): passed=True
- KA2 recorded scores exact: passed=True failing=[]
- KA2 C-0001 reproduction: {'reproduced': {'4.548': [-1.31, -2.625, 0.036], '5.155': [0.867, 0.113, 1.597], '5.357': [-0.744, -1.401, -0.07], '5.762': [1.056, 0.382, 1.753]}, 'recorded': {'4.548': [-1.31, -2.62, 0.04], '5.155': [0.87, 0.11, 1.6], '5.357': [-0.74, -1.4, -0.07], '5.762': [1.06, 0.38, 1.75]}, 'passed': True}
- KA3 self-contrast: {'max_abs_est': 0.0, 'max_se': 0.0, 'passed': True}
- KA4 recentring (exploratory runs): all passed=True; sd ratio range 0.964-1.043
  failing cells: []
- KA5 planted vs MVN: max |dev| 0.0513 passed=False
  power ['0.000', '0.065', '0.630', '0.799', '0.874', '0.917', '0.924', '0.938', '0.941', '0.930', '0.943', '0.936', '0.930']
  MVN   ['0.000', '0.077', '0.612', '0.832', '0.918', '0.957', '0.970', '0.974', '0.974', '0.974', '0.974', '0.974', '0.974']
- KA6 seed agreement (exploratory): {'classes': {'1': 'C', '2': 'C', '3': 'C'}, 'passed': True}

## S1 replay audit

Valid audited pairs: 110; disqualified: 0

Per pair x budget, all tasks: discordant rows (X better / C better), gold-span lp available/missing

| pair | budget | HELMET set | discordant | X better | C better | gold-span avail / missing |
|---|---|---|---|---|---|---|
| s0le-knapsack | 4.548 | helmet200 | 1909 | 1111 | 798 | 306 / 1603 |
| s0le-knapsack | 4.750 | helmet50 | 1599 | 786 | 813 | 0 / 1599 |
| s0le-knapsack | 4.953 | helmet50 | 1506 | 701 | 805 | 0 / 1506 |
| s0le-knapsack | 5.155 | helmet200 | 1482 | 690 | 792 | 144 / 1338 |
| s0le-knapsack | 5.357 | helmet200 | 1312 | 689 | 623 | 81 / 1231 |
| s0le-knapsack | 5.559 | helmet50 | 1196 | 574 | 622 | 0 / 1196 |
| s0le-knapsack | 5.762 | helmet200 | 1221 | 537 | 684 | 83 / 1138 |
| s0le-knapsack | 5.964 | helmet50 | 1098 | 501 | 597 | 0 / 1098 |
| s0le-knapsack | 6.165 | helmet50 | 964 | 459 | 505 | 0 / 964 |
| s0le-knapsack | 6.368 | helmet50 | 679 | 357 | 322 | 0 / 679 |
| s0le-grid | 4.548 | helmet50 | 1670 | 1000 | 670 | 0 / 1670 |
| s0le-grid | 4.750 | helmet50 | 1581 | 733 | 848 | 0 / 1581 |
| s0le-grid | 4.953 | helmet50 | 1480 | 751 | 729 | 0 / 1480 |
| s0le-grid | 5.155 | helmet50 | 1326 | 710 | 616 | 0 / 1326 |
| s0le-grid | 5.357 | helmet50 | 1172 | 622 | 550 | 0 / 1172 |
| s0le-grid | 5.559 | helmet50 | 1184 | 566 | 618 | 0 / 1184 |
| s0le-grid | 5.762 | helmet50 | 1129 | 521 | 608 | 0 / 1129 |
| s0le-grid | 5.964 | helmet50 | 992 | 485 | 507 | 0 / 992 |
| s0le-grid | 6.165 | helmet50 | 697 | 359 | 338 | 0 / 697 |
| s0le-grid | 6.368 | helmet50 | 537 | 276 | 261 | 0 / 537 |
| rjsd-knapsack | 4.548 | helmet50 | 1687 | 954 | 733 | 0 / 1687 |
| rjsd-knapsack | 4.750 | helmet50 | 1623 | 848 | 775 | 0 / 1623 |
| rjsd-knapsack | 4.953 | helmet50 | 1482 | 711 | 771 | 0 / 1482 |
| rjsd-knapsack | 5.155 | helmet50 | 1314 | 600 | 714 | 0 / 1314 |
| rjsd-knapsack | 5.357 | helmet50 | 1196 | 639 | 557 | 0 / 1196 |
| rjsd-knapsack | 5.559 | helmet50 | 1128 | 556 | 572 | 0 / 1128 |
| rjsd-knapsack | 5.762 | helmet50 | 1114 | 497 | 617 | 0 / 1114 |
| rjsd-knapsack | 5.964 | helmet50 | 1086 | 516 | 570 | 0 / 1086 |
| rjsd-knapsack | 6.165 | helmet50 | 964 | 459 | 505 | 0 / 964 |
| rjsd-knapsack | 6.368 | helmet50 | 705 | 361 | 344 | 0 / 705 |
| rjsd-grid | 4.548 | helmet50 | 1640 | 927 | 713 | 0 / 1640 |
| rjsd-grid | 4.750 | helmet50 | 1539 | 761 | 778 | 0 / 1539 |
| rjsd-grid | 4.953 | helmet50 | 1378 | 694 | 684 | 0 / 1378 |
| rjsd-grid | 5.155 | helmet50 | 1396 | 749 | 647 | 0 / 1396 |
| rjsd-grid | 5.357 | helmet50 | 1130 | 582 | 548 | 0 / 1130 |
| rjsd-grid | 5.559 | helmet50 | 1162 | 578 | 584 | 0 / 1162 |
| rjsd-grid | 5.762 | helmet50 | 1064 | 515 | 549 | 0 / 1064 |
| rjsd-grid | 5.964 | helmet50 | 904 | 436 | 468 | 0 / 904 |
| rjsd-grid | 6.165 | helmet50 | 697 | 359 | 338 | 0 / 697 |
| rjsd-grid | 6.368 | helmet50 | 575 | 285 | 290 | 0 / 575 |
| sgap-knapsack | 4.548 | helmet50 | 1638 | 953 | 685 | 0 / 1638 |
| sgap-knapsack | 4.750 | helmet50 | 1590 | 795 | 795 | 0 / 1590 |
| sgap-knapsack | 4.953 | helmet50 | 1513 | 676 | 837 | 0 / 1513 |
| sgap-knapsack | 5.155 | helmet50 | 1336 | 594 | 742 | 0 / 1336 |
| sgap-knapsack | 5.357 | helmet200 | 1312 | 689 | 623 | 81 / 1231 |
| sgap-knapsack | 5.559 | helmet50 | 1138 | 560 | 578 | 0 / 1138 |
| sgap-knapsack | 5.762 | helmet50 | 1094 | 495 | 599 | 0 / 1094 |
| sgap-knapsack | 5.964 | helmet50 | 1132 | 503 | 629 | 0 / 1132 |
| sgap-knapsack | 6.165 | helmet50 | 931 | 417 | 514 | 0 / 931 |
| sgap-knapsack | 6.368 | helmet50 | 813 | 424 | 389 | 0 / 813 |
| sgap-grid | 4.548 | helmet50 | 1611 | 959 | 652 | 0 / 1611 |
| sgap-grid | 4.750 | helmet50 | 1627 | 820 | 807 | 0 / 1627 |
| sgap-grid | 4.953 | helmet50 | 1454 | 695 | 759 | 0 / 1454 |
| sgap-grid | 5.155 | helmet50 | 1422 | 721 | 701 | 0 / 1422 |
| sgap-grid | 5.357 | helmet50 | 1172 | 622 | 550 | 0 / 1172 |
| sgap-grid | 5.559 | helmet50 | 1206 | 575 | 631 | 0 / 1206 |
| sgap-grid | 5.762 | helmet50 | 1153 | 566 | 587 | 0 / 1153 |
| sgap-grid | 5.964 | helmet50 | 1055 | 504 | 551 | 0 / 1055 |
| sgap-grid | 6.165 | helmet50 | 783 | 384 | 399 | 0 / 783 |
| sgap-grid | 6.368 | helmet50 | 775 | 397 | 378 | 0 / 775 |
| genome-knapsack | 4.548 | helmet50 | 1684 | 898 | 786 | 0 / 1684 |
| genome-knapsack | 4.750 | helmet50 | 1543 | 776 | 767 | 0 / 1543 |
| genome-knapsack | 4.953 | helmet50 | 1486 | 700 | 786 | 0 / 1486 |
| genome-knapsack | 5.155 | helmet50 | 1342 | 617 | 725 | 0 / 1342 |
| genome-knapsack | 5.357 | helmet50 | 1266 | 601 | 665 | 0 / 1266 |
| genome-knapsack | 5.559 | helmet50 | 1151 | 555 | 596 | 0 / 1151 |
| genome-knapsack | 5.762 | helmet50 | 1185 | 502 | 683 | 0 / 1185 |
| genome-knapsack | 5.964 | helmet50 | 1115 | 523 | 592 | 0 / 1115 |
| genome-knapsack | 6.165 | helmet50 | 964 | 459 | 505 | 0 / 964 |
| genome-knapsack | 6.368 | helmet50 | 659 | 341 | 318 | 0 / 659 |
| genome-grid | 4.548 | helmet50 | 1625 | 891 | 734 | 0 / 1625 |
| genome-grid | 4.750 | helmet50 | 1677 | 830 | 847 | 0 / 1677 |
| genome-grid | 4.953 | helmet50 | 1511 | 742 | 769 | 0 / 1511 |
| genome-grid | 5.155 | helmet50 | 1453 | 742 | 711 | 0 / 1453 |
| genome-grid | 5.357 | helmet50 | 1114 | 513 | 601 | 0 / 1114 |
| genome-grid | 5.559 | helmet50 | 1245 | 593 | 652 | 0 / 1245 |
| genome-grid | 5.762 | helmet50 | 1149 | 529 | 620 | 0 / 1149 |
| genome-grid | 5.964 | helmet50 | 889 | 446 | 443 | 0 / 889 |
| genome-grid | 6.165 | helmet50 | 697 | 359 | 338 | 0 / 697 |
| genome-grid | 6.368 | helmet50 | 395 | 194 | 201 | 0 / 395 |
| cpf-knapsack | 4.548 | helmet50 | 1645 | 956 | 689 | 0 / 1645 |
| cpf-knapsack | 4.750 | helmet50 | 1596 | 827 | 769 | 0 / 1596 |
| cpf-knapsack | 4.953 | helmet50 | 1540 | 729 | 811 | 0 / 1540 |
| cpf-knapsack | 5.155 | helmet50 | 1347 | 593 | 754 | 0 / 1347 |
| cpf-knapsack | 5.357 | helmet50 | 1199 | 632 | 567 | 0 / 1199 |
| cpf-knapsack | 5.559 | helmet50 | 1135 | 572 | 563 | 0 / 1135 |
| cpf-knapsack | 5.762 | helmet50 | 1125 | 532 | 593 | 0 / 1125 |
| cpf-knapsack | 5.964 | helmet50 | 1083 | 519 | 564 | 0 / 1083 |
| cpf-knapsack | 6.165 | helmet50 | 992 | 485 | 507 | 0 / 992 |
| cpf-knapsack | 6.368 | helmet50 | 879 | 448 | 431 | 0 / 879 |
| cpf-grid | 4.548 | helmet50 | 1668 | 983 | 685 | 0 / 1668 |
| cpf-grid | 4.750 | helmet50 | 1590 | 820 | 770 | 0 / 1590 |
| cpf-grid | 4.953 | helmet50 | 1447 | 720 | 727 | 0 / 1447 |
| cpf-grid | 5.155 | helmet50 | 1407 | 725 | 682 | 0 / 1407 |
| cpf-grid | 5.357 | helmet50 | 1172 | 624 | 548 | 0 / 1172 |
| cpf-grid | 5.559 | helmet50 | 1099 | 554 | 545 | 0 / 1099 |
| cpf-grid | 5.762 | helmet50 | 1104 | 545 | 559 | 0 / 1104 |
| cpf-grid | 5.964 | helmet50 | 968 | 487 | 481 | 0 / 968 |
| cpf-grid | 6.165 | helmet50 | 902 | 477 | 425 | 0 / 902 |
| cpf-grid | 6.368 | helmet50 | 879 | 436 | 443 | 0 / 879 |
| knapsack-grid | 4.548 | helmet50 | 1683 | 854 | 829 | 0 / 1683 |
| knapsack-grid | 4.750 | helmet50 | 1671 | 830 | 841 | 0 / 1671 |
| knapsack-grid | 4.953 | helmet50 | 1525 | 828 | 697 | 0 / 1525 |
| knapsack-grid | 5.155 | helmet50 | 1418 | 793 | 625 | 0 / 1418 |
| knapsack-grid | 5.357 | helmet50 | 1245 | 600 | 645 | 0 / 1245 |
| knapsack-grid | 5.559 | helmet50 | 1207 | 614 | 593 | 0 / 1207 |
| knapsack-grid | 5.762 | helmet50 | 1154 | 597 | 557 | 0 / 1154 |
| knapsack-grid | 5.964 | helmet50 | 1081 | 572 | 509 | 0 / 1081 |
| knapsack-grid | 6.165 | helmet50 | 947 | 515 | 432 | 0 / 947 |
| knapsack-grid | 6.368 | helmet50 | 650 | 311 | 339 | 0 / 650 |

## EXPLORATORY operating characteristic (deviation; not part of the decision)

exploratory: HELMET-50 + LB16K residuals, HELMET-200 + LB16K verdict size; sources ['s0le', 'rjsd', 'sgap', 'genome', 'cpf']
knapsack - grid paired macro gap per budget [95% CI] (HELMET-50+LB16K): {'4.548': [5.883, 3.396, 8.196], '4.750': [3.256, 0.889, 5.748], '4.953': [1.551, 0.09, 3.044], '5.155': [2.681, 1.275, 4.039], '5.357': [-0.236, -1.407, 0.877], '5.559': [-0.381, -1.431, 0.658], '5.762': [0.837, -0.282, 1.913], '5.964': [0.995, -0.024, 2.091], '6.165': [0.23, -0.455, 0.912], '6.368': [-0.077, -0.628, 0.488]}

| scenario | source | seed | delta80 | P(>=1 sig. non-target loss) at delta=0 (Holm) | unadjusted | power at 3.0 |
|---|---|---|---|---|---|---|
| gap | s0le | 1 | 1.39 | 0.045 | 0.362 | 0.966 |
| gap | s0le | 2 | 1.40 | 0.038 | 0.378 | 0.971 |
| gap | s0le | 3 | 1.40 | 0.035 | 0.358 | 0.960 |
| gap | rjsd | 1 | 1.64 | 0.050 | 0.386 | 0.958 |
| gap | rjsd | 2 | 1.62 | 0.039 | 0.380 | 0.964 |
| gap | rjsd | 3 | 1.61 | 0.038 | 0.369 | 0.957 |
| gap | sgap | 1 | 1.44 | 0.044 | 0.397 | 0.952 |
| gap | sgap | 2 | 1.44 | 0.043 | 0.386 | 0.961 |
| gap | sgap | 3 | 1.45 | 0.043 | 0.399 | 0.961 |
| gap | genome | 1 | 1.55 | 0.044 | 0.379 | 0.962 |
| gap | genome | 2 | 1.55 | 0.038 | 0.386 | 0.967 |
| gap | genome | 3 | 1.57 | 0.040 | 0.372 | 0.960 |
| gap | cpf | 1 | 1.71 | 0.033 | 0.348 | 0.969 |
| gap | cpf | 2 | 1.71 | 0.028 | 0.349 | 0.973 |
| gap | cpf | 3 | 1.76 | 0.029 | 0.333 | 0.975 |
| gap_lo | s0le | 1 | 1.55 | 0.040 | 0.388 | 0.964 |
| gap_lo | s0le | 2 | 1.55 | 0.042 | 0.406 | 0.969 |
| gap_lo | s0le | 3 | 1.55 | 0.037 | 0.392 | 0.964 |
| gap_lo | rjsd | 1 | 1.59 | 0.041 | 0.389 | 0.959 |
| gap_lo | rjsd | 2 | 1.58 | 0.037 | 0.386 | 0.970 |
| gap_lo | rjsd | 3 | 1.57 | 0.033 | 0.386 | 0.961 |
| gap_lo | sgap | 1 | 1.52 | 0.043 | 0.418 | 0.958 |
| gap_lo | sgap | 2 | 1.51 | 0.040 | 0.414 | 0.962 |
| gap_lo | sgap | 3 | 1.54 | 0.042 | 0.415 | 0.960 |
| gap_lo | genome | 1 | 1.59 | 0.036 | 0.381 | 0.963 |
| gap_lo | genome | 2 | 1.59 | 0.036 | 0.390 | 0.973 |
| gap_lo | genome | 3 | 1.59 | 0.034 | 0.377 | 0.964 |
| gap_lo | cpf | 1 | 1.70 | 0.038 | 0.382 | 0.965 |
| gap_lo | cpf | 2 | 1.71 | 0.036 | 0.387 | 0.966 |
| gap_lo | cpf | 3 | 1.76 | 0.034 | 0.378 | 0.966 |
| gap_hi | s0le | 1 | 1.39 | 0.041 | 0.342 | 0.967 |
| gap_hi | s0le | 2 | 1.40 | 0.040 | 0.359 | 0.968 |
| gap_hi | s0le | 3 | 1.40 | 0.033 | 0.345 | 0.961 |
| gap_hi | rjsd | 1 | 1.63 | 0.045 | 0.365 | 0.954 |
| gap_hi | rjsd | 2 | 1.63 | 0.038 | 0.370 | 0.961 |
| gap_hi | rjsd | 3 | 1.61 | 0.043 | 0.365 | 0.956 |
| gap_hi | sgap | 1 | 1.43 | 0.039 | 0.362 | 0.958 |
| gap_hi | sgap | 2 | 1.43 | 0.043 | 0.358 | 0.962 |
| gap_hi | sgap | 3 | 1.45 | 0.042 | 0.373 | 0.969 |
| gap_hi | genome | 1 | 1.56 | 0.042 | 0.359 | 0.959 |
| gap_hi | genome | 2 | 1.55 | 0.041 | 0.373 | 0.961 |
| gap_hi | genome | 3 | 1.57 | 0.043 | 0.361 | 0.958 |
| gap_hi | cpf | 1 | 1.71 | 0.033 | 0.330 | 0.969 |
| gap_hi | cpf | 2 | 1.71 | 0.029 | 0.338 | 0.971 |
| gap_hi | cpf | 3 | 1.75 | 0.029 | 0.333 | 0.972 |

Exploratory classification by seed: {'1': ('C', 1.551, 0.044), '2': ('C', 1.55, 0.038), '3': ('C', 1.568, 0.038)}
Resample sizes (verdict-size units): {'H:json_kv': 200, 'H:kilt_nq': 200, 'H:kilt_triviaqa': 200, 'H:kilt_hotpotqa': 200, 'H:kilt_popqa': 134, 'H:msmarco_rerank_psg': 41, 'ICL:trec': 270, 'H:icl_banking77': 200, 'H:icl_clinic150': 200, 'L:qasper': 200, 'L:trec': 200, 'L:triviaqa': 199, 'L:samsum': 200, 'L:qmsum': 200, 'L:multi_news': 200, 'L:lcc': 500, 'L:repobench-p': 500}

Independence baseline (C-0001 SEs {'4.548': 0.6786, '5.155': 0.3801, '5.357': 0.3393, '5.762': 0.3495}, other 0.4369): delta80 1.3237079389137454, false-loss at 0 0.027

LongBench-E consumers: {'qasper': {'n_files': 1063, 'by_model_dirkind': {'Qwen2.5-7B-Instruct|m_rot_a100': 17, 'Qwen2.5-7B-Instruct|m_rot_a100_lbe': 24, 'Llama-3.1-8B-Instruct|m_rot_a100_lbe': 21, 'Llama-3.1-8B-Instruct|2605211313_Llama-3.1-8B-Instruct_awq_kivi_think_n50_s0_qs_metric_w01599_metric_kv01599_metric_kvdim01599_crk': 50, 'Llama-3.1-8B-Instruct|2605281322_Llama-3.1-8B-Instruct_awq_kivi_think_n100_s0_crk': 89, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8997314559.95_8997314560.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5910306815.95_5910306816.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6984048639.95_6984048640.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7420256255.95_7420256256.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_9433522175.95_9433522176.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5474099199.95_5474099200.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5977415679.95_5977415680.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6413623295.95_6413623296.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8547448832.00_9447180288.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8961846067.20_9905198284.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5200394240.00_5747804160.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5614791475.20_6205822156.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6092942131.20_6734304460.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5678544896.00_6276286464.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6634846208.00_7333251072.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7049243443.20_7791269068.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|260731_105959_bench_code_update': 98, 'Llama-3.1-8B-Instruct|260731_183337_longbench_code_update': 37, 'Llama-3.1-8B-Instruct|2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r': 200, 'Qwen2.5-7B-Instruct|260813_092919': 3, 'Qwen2.5-7B-Instruct|260813_092925': 1, 'Qwen2.5-7B-Instruct|260813_092926': 1, 'Qwen2.5-7B-Instruct|260813_093010': 1, 'Qwen2.5-7B-Instruct|260813_093027': 1, 'Qwen2.5-7B-Instruct|2608120441_Qwen2.5-7B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_eps0.05_qs_metric_w01599_metric_eff_kv01599_r': 200}}, 'trec': {'n_files': 1041, 'by_model_dirkind': {'Qwen2.5-7B-Instruct|m_rot_a100': 17, 'Qwen2.5-7B-Instruct|m_rot_a100_lbe': 24, 'Llama-3.1-8B-Instruct|m_rot_a100_lbe': 21, 'Llama-3.1-8B-Instruct|2605211313_Llama-3.1-8B-Instruct_awq_kivi_think_n50_s0_qs_metric_w01599_metric_kv01599_metric_kvdim01599_crk': 50, 'Llama-3.1-8B-Instruct|2605281322_Llama-3.1-8B-Instruct_awq_kivi_think_n100_s0_crk': 89, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8997314559.95_8997314560.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5910306815.95_5910306816.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6984048639.95_6984048640.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7420256255.95_7420256256.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_9433522175.95_9433522176.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5474099199.95_5474099200.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5977415679.95_5977415680.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6413623295.95_6413623296.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8547448832.00_9447180288.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8961846067.20_9905198284.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5200394240.00_5747804160.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5614791475.20_6205822156.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6092942131.20_6734304460.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5678544896.00_6276286464.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6634846208.00_7333251072.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7049243443.20_7791269068.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|260731_105959_bench_code_update': 95, 'Llama-3.1-8B-Instruct|260731_183337_longbench_code_update': 18, 'Llama-3.1-8B-Instruct|2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r': 200, 'Qwen2.5-7B-Instruct|260813_092919': 3, 'Qwen2.5-7B-Instruct|260813_092925': 1, 'Qwen2.5-7B-Instruct|260813_092926': 1, 'Qwen2.5-7B-Instruct|260813_093010': 1, 'Qwen2.5-7B-Instruct|260813_093027': 1, 'Qwen2.5-7B-Instruct|2608120441_Qwen2.5-7B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_eps0.05_qs_metric_w01599_metric_eff_kv01599_r': 200}}, 'triviaqa': {'n_files': 1041, 'by_model_dirkind': {'Qwen2.5-7B-Instruct|m_rot_a100': 17, 'Qwen2.5-7B-Instruct|m_rot_a100_lbe': 24, 'Llama-3.1-8B-Instruct|m_rot_a100_lbe': 21, 'Llama-3.1-8B-Instruct|2605211313_Llama-3.1-8B-Instruct_awq_kivi_think_n50_s0_qs_metric_w01599_metric_kv01599_metric_kvdim01599_crk': 50, 'Llama-3.1-8B-Instruct|2605281322_Llama-3.1-8B-Instruct_awq_kivi_think_n100_s0_crk': 89, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8997314559.95_8997314560.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5910306815.95_5910306816.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6984048639.95_6984048640.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7420256255.95_7420256256.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_9433522175.95_9433522176.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5474099199.95_5474099200.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5977415679.95_5977415680.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6413623295.95_6413623296.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8547448832.00_9447180288.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8961846067.20_9905198284.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5200394240.00_5747804160.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5614791475.20_6205822156.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6092942131.20_6734304460.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5678544896.00_6276286464.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6634846208.00_7333251072.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7049243443.20_7791269068.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|260731_105959_bench_code_update': 95, 'Llama-3.1-8B-Instruct|260731_183337_longbench_code_update': 18, 'Llama-3.1-8B-Instruct|2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r': 200, 'Qwen2.5-7B-Instruct|260813_092919': 3, 'Qwen2.5-7B-Instruct|260813_092925': 1, 'Qwen2.5-7B-Instruct|260813_092926': 1, 'Qwen2.5-7B-Instruct|260813_093010': 1, 'Qwen2.5-7B-Instruct|260813_093027': 1, 'Qwen2.5-7B-Instruct|2608120441_Qwen2.5-7B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_eps0.05_qs_metric_w01599_metric_eff_kv01599_r': 200}}, 'samsum': {'n_files': 1040, 'by_model_dirkind': {'Qwen2.5-7B-Instruct|m_rot_a100': 17, 'Qwen2.5-7B-Instruct|m_rot_a100_lbe': 24, 'Llama-3.1-8B-Instruct|m_rot_a100_lbe': 21, 'Llama-3.1-8B-Instruct|2605211313_Llama-3.1-8B-Instruct_awq_kivi_think_n50_s0_qs_metric_w01599_metric_kv01599_metric_kvdim01599_crk': 50, 'Llama-3.1-8B-Instruct|2605281322_Llama-3.1-8B-Instruct_awq_kivi_think_n100_s0_crk': 89, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8997314559.95_8997314560.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5910306815.95_5910306816.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6984048639.95_6984048640.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7420256255.95_7420256256.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_9433522175.95_9433522176.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5474099199.95_5474099200.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5977415679.95_5977415680.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6413623295.95_6413623296.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8547448832.00_9447180288.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8961846067.20_9905198284.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5200394240.00_5747804160.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5614791475.20_6205822156.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6092942131.20_6734304460.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5678544896.00_6276286464.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6634846208.00_7333251072.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7049243443.20_7791269068.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|260731_105959_bench_code_update': 95, 'Llama-3.1-8B-Instruct|260731_183337_longbench_code_update': 17, 'Llama-3.1-8B-Instruct|2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r': 200, 'Qwen2.5-7B-Instruct|260813_092919': 3, 'Qwen2.5-7B-Instruct|260813_092925': 1, 'Qwen2.5-7B-Instruct|260813_092926': 1, 'Qwen2.5-7B-Instruct|260813_093010': 1, 'Qwen2.5-7B-Instruct|260813_093027': 1, 'Qwen2.5-7B-Instruct|2608120441_Qwen2.5-7B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_eps0.05_qs_metric_w01599_metric_eff_kv01599_r': 200}}, 'qmsum': {'n_files': 0, 'by_model_dirkind': {}}, 'multi_news': {'n_files': 1044, 'by_model_dirkind': {'Qwen2.5-7B-Instruct|m_rot_a100': 17, 'Qwen2.5-7B-Instruct|m_rot_a100_lbe': 24, 'Llama-3.1-8B-Instruct|m_rot_a100_lbe': 21, 'Llama-3.1-8B-Instruct|2605211313_Llama-3.1-8B-Instruct_awq_kivi_think_n50_s0_qs_metric_w01599_metric_kv01599_metric_kvdim01599_crk': 50, 'Llama-3.1-8B-Instruct|2605281322_Llama-3.1-8B-Instruct_awq_kivi_think_n100_s0_crk': 89, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8997314559.95_8997314560.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5910306815.95_5910306816.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6984048639.95_6984048640.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7420256255.95_7420256256.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_9433522175.95_9433522176.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5474099199.95_5474099200.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5977415679.95_5977415680.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6413623295.95_6413623296.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8547448832.00_9447180288.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8961846067.20_9905198284.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5200394240.00_5747804160.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5614791475.20_6205822156.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6092942131.20_6734304460.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5678544896.00_6276286464.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6634846208.00_7333251072.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7049243443.20_7791269068.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|260731_105959_bench_code_update': 95, 'Llama-3.1-8B-Instruct|260731_183337_longbench_code_update': 21, 'Llama-3.1-8B-Instruct|2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r': 200, 'Qwen2.5-7B-Instruct|260813_092919': 3, 'Qwen2.5-7B-Instruct|260813_092925': 1, 'Qwen2.5-7B-Instruct|260813_092926': 1, 'Qwen2.5-7B-Instruct|260813_093010': 1, 'Qwen2.5-7B-Instruct|260813_093027': 1, 'Qwen2.5-7B-Instruct|2608120441_Qwen2.5-7B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_eps0.05_qs_metric_w01599_metric_eff_kv01599_r': 200}}, 'lcc': {'n_files': 1038, 'by_model_dirkind': {'Qwen2.5-7B-Instruct|m_rot_a100': 17, 'Qwen2.5-7B-Instruct|m_rot_a100_lbe': 24, 'Llama-3.1-8B-Instruct|m_rot_a100_lbe': 21, 'Llama-3.1-8B-Instruct|2605211313_Llama-3.1-8B-Instruct_awq_kivi_think_n50_s0_qs_metric_w01599_metric_kv01599_metric_kvdim01599_crk': 50, 'Llama-3.1-8B-Instruct|2605281322_Llama-3.1-8B-Instruct_awq_kivi_think_n100_s0_crk': 89, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8997314559.95_8997314560.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5910306815.95_5910306816.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6984048639.95_6984048640.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7420256255.95_7420256256.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_9433522175.95_9433522176.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5474099199.95_5474099200.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5977415679.95_5977415680.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6413623295.95_6413623296.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8547448832.00_9447180288.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8961846067.20_9905198284.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5200394240.00_5747804160.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5614791475.20_6205822156.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6092942131.20_6734304460.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5678544896.00_6276286464.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6634846208.00_7333251072.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7049243443.20_7791269068.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|260731_105959_bench_code_update': 95, 'Llama-3.1-8B-Instruct|260731_183337_longbench_code_update': 15, 'Llama-3.1-8B-Instruct|2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r': 200, 'Qwen2.5-7B-Instruct|260813_092919': 3, 'Qwen2.5-7B-Instruct|260813_092925': 1, 'Qwen2.5-7B-Instruct|260813_092926': 1, 'Qwen2.5-7B-Instruct|260813_093010': 1, 'Qwen2.5-7B-Instruct|260813_093027': 1, 'Qwen2.5-7B-Instruct|2608120441_Qwen2.5-7B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_eps0.05_qs_metric_w01599_metric_eff_kv01599_r': 200}}, 'repobench-p': {'n_files': 1035, 'by_model_dirkind': {'Qwen2.5-7B-Instruct|m_rot_a100': 17, 'Qwen2.5-7B-Instruct|m_rot_a100_lbe': 22, 'Llama-3.1-8B-Instruct|m_rot_a100_lbe': 21, 'Llama-3.1-8B-Instruct|2605211313_Llama-3.1-8B-Instruct_awq_kivi_think_n50_s0_qs_metric_w01599_metric_kv01599_metric_kvdim01599_crk': 50, 'Llama-3.1-8B-Instruct|2605281322_Llama-3.1-8B-Instruct_awq_kivi_think_n100_s0_crk': 89, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8997314559.95_8997314560.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5910306815.95_5910306816.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6984048639.95_6984048640.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010323_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7420256255.95_7420256256.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_9433522175.95_9433522176.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5474099199.95_5474099200.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5977415679.95_5977415680.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606010324_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6413623295.95_6413623296.05_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8547448832.00_9447180288.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t131072_n20_s0_memory_8961846067.20_9905198284.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5200394240.00_5747804160.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t16384_n20_s0_memory_5614791475.20_6205822156.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022140_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_6092942131.20_6734304460.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t32768_n20_s0_memory_5678544896.00_6276286464.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_6634846208.00_7333251072.00_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|2606022141_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_t65536_n20_s0_memory_7049243443.20_7791269068.80_qs_metric_w0199_metric_kv0199_metric_kvdim0199_crk': 20, 'Llama-3.1-8B-Instruct|260731_105959_bench_code_update': 95, 'Llama-3.1-8B-Instruct|260731_183337_longbench_code_update': 14, 'Llama-3.1-8B-Instruct|2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_metric_eff_kv01599_r': 200, 'Qwen2.5-7B-Instruct|260813_092919': 3, 'Qwen2.5-7B-Instruct|260813_092925': 1, 'Qwen2.5-7B-Instruct|260813_092926': 1, 'Qwen2.5-7B-Instruct|260813_093010': 1, 'Qwen2.5-7B-Instruct|260813_093027': 1, 'Qwen2.5-7B-Instruct|2608120441_Qwen2.5-7B-Instruct_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_n200_s0_eps0.05_qs_metric_w01599_metric_eff_kv01599_r': 200}}}
