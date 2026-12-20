# E-0177 p1 — native published controls (GGA+PW 7 MB, STEP+PW 9.1 MB, PACE-4/8 10.9 MB) vs Eq. 8 DP at matched caps
Plan step: 1220-1342-G_80 S2
Method: unchanged — GGA+PW rule (2610.39931), STEPQuant+PW (2609.38169), PACE-4/8 with fp32 scales (2610.29545), each on its native path and byte cap as ledgered in experiments/E-0160/results/probes/p1.md; Eq. 8 DP plans at the same caps (E-0160 p1: 9,108,064 / 10,911,584 B); the numbers decide which superiority claims over published state models survive native controls, the bar the S1 cost must later clear at each cap
Contribution: existing — published state models run as published
Basis: plan process/plans/1220-1342-G_80/plan.md S2
Already measured: E-0156 (STEP+PW and PACE-4/8 7-20 points below the Eq. 8 DP, older items, transferred paths), E-0160 p1 (native ledgers and DP plans at common caps), E-0168 p4 (GGA+PW rule at 7 MB 25.4/29.1); open: native-path scores on fresh items, two seeds, current engine
Analysis: plan 1220-1342 S2: faithful matched published comparisons are missing; transferred ranking rules must be labelled separately from native paths.
Derivation: none — published methods run as published
Contrast: per cap, same items / seeds / engine / K3 g128 / 16,384 tokens: (7 MB) GGA+PW rule vs Eq. 8 DP (DB7) with nearest, and with quad; (9,108,064 B) STEP+PW native vs DP-9.1 nearest and quad; (10,911,744 B) PACE-4/8 native (fp32 scales, INT8 buffer) vs DP-10.9 nearest and quad
Prediction: Eq. 8 DP above each native published model by 7-20 MATH points at its cap (E-0156, E-0168) vs rival: native paths close the gap (E-0156 used transferred paths)
Stop if: a native ledger differs from E-0160 p1 by more than 1 KB, or a native path fails its reference parity (StateQuant / published code) on the preflight item
Preflight: first stage — one item per task per arm through to a scored row, with ledger printout
Resources: gpus gs15:1,2,3,4,5,6,7; writes 40 GB to /SSD/actquant_rloop/E-0177, free 336 GB (df -h /SSD on gs15); gpu_h 40 of 64

Work: reuse E-0156 / E-0160 / E-0168 / E-0173 code by copy (never edit their folders); E-0172's fresh manifests (441 MATH + 546 ZebraLogic, results/lock), seeds 172001/172002 (common across arms); lock arms, items, ledgers and the analysis (paired item-clustered, simultaneous 95%, caps, finished accuracy, length bins) before any verdict row; queue workers per GPU (pattern: E-0176 code/queue176.sh), chain that scores only after all lines end; results/probes/p1.md with `## Continue`; record runs in jobs.jsonl with gpu_ids and eta.

**Where.** gs15 aqrl_main GPUs 1-7 (E-0176 generation finished; GPU 0 = E-0175). Check nvidia-smi < 100 MiB before each launch.
**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; kill only exact PIDs you started. Never shorten a generation (16,384 tokens). No RULER (user G-99). Commit nothing.
