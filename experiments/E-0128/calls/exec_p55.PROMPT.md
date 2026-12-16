# E-0128 p55 — JSD head DP with menu {2,3,4}
User (23:3x): "2 3 4 jsd head 해봐". Executor: sonnet. Budget <= 6 GPU-h. Write results/probes/p55.md (Korean, paired SE) + report.md p55 section; jobs lines (launch with eta, end_file).
GPUs: gs15 GPUs < 100 MiB (twice 40 s apart); p52 / p54 jobs hold most GPUs until ~01:00; never 3, 6. Executors cannot wait in the background: launch DETACHED waiter scripts in aqrl_main (as p52wait.sh / p51wall.sh did), jobs lines with end_file, then end the call; the PI relaunches you for the analysis.
Contrast: kind cost granularity x menu. Same as p51 (head-level w2-JSD cells on the p47 128-window sample, harness strided128_p44.py, stride 128, actquant wt2 protocol; NEVER stride 1; p51/costs_p51.npz has widths 2/4/6/8 per head) and p52/p54 (copied 3-bit pipeline p52acc.sh, K3 KV, seeds 6-9, 480-row jobs) except: menu C = {2,3,4}.
Already measured: p51 JSD head DP (menu 2-16) AH82s 61.3 vs JSD group AQ82s 78.1 (-16.9±2.4); head costs mostly < 2 SE. p52: JSD group menu {2,3,4,6,8} at 7 MB 34.4 (vs {2,4,6,8} 28.8).
Do:
1. Head-level JSD width-3 cells: 768 heads x width 3 (~1.6 GPU-h at 7.5 s/cell), sharded over the free GPUs (p51 shard/claim scripts as template). Report fraction < 2 SE and monotonicity cost(2) >= cost(3) >= cost(4) per head.
2. Plans menu C, state-only, K3 KV: JSD head DP and JSD group DP (group width-3 costs from p52/cells) at 7 MB and 9.09 MB (if 9.09 MB cannot be spent at max 4 bits, use the largest feasible bytes and say so; match p54's menu-C gradient plans' bytes).
3. Accuracy 4 jobs. Paired: JSD-head-C vs JSD-group-C (granularity), JSD-head-C vs p54 gradient-head-C (cost), JSD-head-C vs p51 AH82s / p52 JB7 where budgets match; each line "differs: ...; same: ...". Cap-hit, measured mean peak MB, width histograms.
