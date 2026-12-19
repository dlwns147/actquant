# E-0167 p1 — does a first-power width price choose another 7 MB plan than Eq. 8?
Plan step: 1219-1539-G_80 S2
Open items: process/plans/1219-1539-G_80/plan.md S2: "solve exact per-head DP at 6,998,368 bytes for linear, quadratic and native prices ... identify actual donor exchanges" -> a distinct plan goes to the contest, an identical one ends the law as an allocator
Advances: G-80 state cost model — design
Grounding: process/derivations/wlw1/derivation.md step 8 (bytes per width 7,488 / 8,768 / 10,816 / 14,912 / 19,008 and the exchange rule)
Analysis: with one exponent for all heads the optimal width is log(sensitivity) over the exponent, so a smaller exponent spreads the widths more at the same bytes; how many heads change, and whether the menu ends (2 and 8 bits) absorb it, does not follow without the table.
Derivation: wlw1
Feeds: D1 state cost model — the candidate plan
Stop if: the DP with the native table does not reproduce P52DB7 exactly (768 of 768 heads, 6,998,368 B; experiments/E-0157/results/probes/p1.md says it does).
Executor: sonnet.

Where: local CPU (numpy; the login node: one process, under 2 GB, each script about a minute) or the gs15 container as in experiments/E-0166/calls/exec_p1.PROMPT.md (folder /SSD/actquant_rloop/E-0167, no GPU).
Rules: never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; print no environment variables; kill only exact PIDs you started. No benchmark item, accuracy or score enters anything. No head groups. Do not commit.

Inputs: experiments/E-0128/results/p52/calib152.npz (Eq. 8 cost, 768 heads x widths 2,3,4,6,8,16,32), the DP of experiments/E-0138/code/mkp138.py, C_w in experiments/E-0157/results/data/cw_head.npz, plans in experiments/E-0157/results.
Work:
 1. Reproduce P52DB7 with the native table.
 2. Prices on the same anchor C_h(4): first power C_h(4) 2^(4-b); squared C_h(4) 4^(4-b); the same two with the real step ratio of the codebooks (levels +-1 and +-3 in half steps at 2 bits, then 2^(b-1) - 1) in place of 2; widths 16 and 32 keep the native cost. Also C_w as it is.
 3. The exact DP for each at 6,998,368 B, and at 9,108,064 B for the record. For every pair of plans: heads changed, histogram of widths, bytes moved between layers, rank correlation; each plan's cost under every other price, and the price improvement of the new plan over P52DB7 under its own price.
 4. The largest actual donor exchanges between the first-power plan and P52DB7 (head, from, to, bytes, price change under each price), and where the five feedback heads (19/14, 19/15, 22/12, 22/16, 22/17) go.
 5. How stable the plan is: the same DP with the per-stream tables of experiments/E-0154/results/tables (4 streams) if they can be read (torch is on gs15): heads changed between streams against heads changed between prices.
 6. Write every plan (widths, bytes, sha256) to results/plans/, frozen before any scoring.
Write results/probes/p1.md (English, answer first) and a section in report.md.
