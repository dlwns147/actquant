# E-0128 p51 — Per-head w2-JSD state costs (768 heads) -> head-level JSD DP, vs group-level
GPUs: gs15 GPUs that free up from p50 (its workers hold 0,2,4,5 until ~20:30 KST; P50DG12s10 / P50G12s10 on 1, 7 until ~21:00); check < 100 MiB at each start; never 3, 6. Executor: sonnet. Budget <= 16 GPU-h. Write results/probes/p51.md (Korean, paired SE) + report.md p51 section; jobs lines (launch with eta, end "status":"done").
Contrast: kind cost granularity. Same as p47 (128-window WikiText-2 sample p47/, actquant wt2 protocol: prefill 1536, last 512, stride 128, JSD vs bf16 teacher, W16 student, same harness strided128_p44.py, same DP code) except: state unit = one head (768) instead of one group of 8 heads (96).
NEVER use or propose stride 1 (user G-44).
Already measured: group w2-JSD state DP AQ82s (K3) = DG82 gradient group DP (-0.6±1.3, 8 seeds). Gradient head DP D82 vs group DG82: -4.6±1.8 at 82 MB; at 15 MB state group DG15 < head D15 -3.5±2.1 (p50, one job). Group-level unit costs at widths >= 6 are at noise level (E-0136: 47-60 % negative raw values): per-head costs are ~8x smaller, so noise is the main risk.
Plan: pilot then full, one call.
Do:
1. Pilot (stop rule): one GDN layer x 8 heads x widths {2,4,6,8,16} = 40 cells + 2 repeats of 4 cells. Report per-cell paired SE over 128 windows, repeat agreement, fraction of costs with |cost| < 2 SE per width, and sum of the 8 head costs vs that group's p47 cost. If widths 2 and 4 are not resolved (most |cost| < 2 SE), stop and report.
2. Full: all 768 heads at the widths the pilot resolved (expect 2 and 4); widths not resolved = group cost / 8 (say so). Time per cell.
3. Plans: AH82s (head JSD state DP, K3 KV, DG82 bytes) and AHJ82s (one-score joint DP with p47 KV units, measured-peak budget of DG82); same budgets as AQ82s / AQJ82s.
4. Accuracy seeds 6-9, one job each: AH82s, AHJ82s. Paired vs P47AQ82s, P47AQJ82s, P39DG6, P46G82; cap-hit, measured mean peak MB. Each comparison line "differs: ...; same: ...".
