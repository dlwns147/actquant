# E-0144 p2 — score the stored K3-priced Eq. 8 on the 21 locked 7 MB plans (CPU only)
Basis: review process/derivations/ops1/review_1.md
Open items: ops1 review_1 open[0]: "one strided W4/K3 forward+backward capture with local codec calculation, scored on the 21-plan archive (Spearman against 0.638 / 0.91)" -> the capture exists (E-0144 p1 cost tables, BF16 weights); only the scoring is done here -> decides whether pricing at the K3 operating point changes the plan order of Eq. 8.
Already measured: experiments/E-0144/results/probes/p1.md (head x width costs, clean / K3 / PW-aware, two draws; recipes differ on 3-5 % of heads). Open fact: the Spearman of those costs on the 21 plans.
Advances: none — a published cost at another operating point, a baseline number for G-80
Contribution: existing — GGA Eq. 8
Grounding: experiments/E-0144/results/probes/p1.md
Analysis: per-head median cost ratios K3 / clean are 1.01-1.16, but band sums swing 0.65-2.64 on draw s0 because a few heads dominate; a plan score is such a sum, so its order could still move. Unknown: that order.
Derivation: ops1 A4
Contrast: Eq. 8 at K3 vs clean Eq. 8 of the same draw, on the 210 locked pairs
Reference: clean s0 must reproduce the frozen Eq. 8 2K plan scores of E-0153 / E-0154 (Spearman 0.638)
Prediction: K3-priced Eq. 8 Spearman 0.60-0.68 (judgment, from 3-4 % changed heads) vs clean Eq. 8 0.638 (measured); no resolved difference
Stop if: clean s0 does not reproduce 0.638 within 0.01 -> say why and stop.
Executor: sonnet.

Where: cost tables costs.npz (head x width) in /SSD/actquant_rloop/E-0144/ on gs15 (p1.md "Files"; access from this login node: `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 '...'`, container aqrl_main). Copy that one small file here if missing. Plans: experiments/E-0154/results/plans_resolved.json (the .pt plans are on gs15; run there on CPU if they are not here). Locked rule and pairs: experiments/E-0153/results/{p3_lock.json,p4_rule.json}; statistics: import or copy experiments/E-0154/code/score154.py (Spearman, plan x item bootstrap of the paired difference).
Rules: CPU only, at most 4 threads (set OMP_NUM_THREADS), no GPU, no job on the login node above 2 GB. Do not touch E-0155 files or processes (another executor is running there). Never pgrep / pkill / find on /; print no environment variables.
Work: (1) reference check; (2) freeze the plan scores (sum over heads of the cost at the plan's width) for clean, K3 and PW-aware, s0 and s1, with a sha256, before reading accuracy; (3) Spearman of each, paired difference K3 - clean per draw with interval, and the order of H7 / HG7 / HX1017 under each; (4) the same Spearman with the top 5 heads by cost share left out, to say how far a few heads carry it.
Results (fixed now): K3 - clean interval contains 0 on both draws -> operating point of KV does not repair Eq. 8, nothing follows. Above 0 on both -> Eq. 8 at K3 becomes the strongest baseline. Mixed -> unresolved, no variant.
Write results/probes/p2.md (English, answer first, about one page) and one line in report.md. Do not commit. Budget: no GPU, 30 min.
