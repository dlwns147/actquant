# E-0128 p62 — Joint KV x state DP in one measured currency (cak1), at 72 / 82 / 93 MB
Derivation cak1 (valid; process/derivations/cak1/derivation_r1.md): the joint DP should minimise one loss C directly, no
fitted alpha. Facts now: A5 holds (p57: Eq. 8 ranks state groups like the Fisher cost, rho 0.99) and A3 holds within
128-token decode windows (p61: Eq. 8 / one-step reference ranks like the deployed per-token cost, rho 0.89-0.96 at 2-4
bit) but Eq. 8 ABSOLUTE sizes are off 10-25x, and the x272 alpha gap is unexplained. p61 measured the deployed state
cost directly in JSD units on the same windows. Executor: sonnet. Budget <= 12 GPU-h. Write results/probes/p62.md
(Korean, paired SE) + report.md p62 section; jobs lines. Executors cannot wait: build, launch detached waiters, end.
Score (one currency = window JSD per token, teacher = W4 student, actquant wt2 protocol, 128 contiguous WikiText windows):
- KV units (16 attention layers x K/V x {2,3,4}): the existing p47 unit JSD costs (KV is stored once: cadence-free).
- State groups (96 x {2,3,4,6,8}): the p61 deployed stride-1 window cost (a) at D=128 where measured (widths 2/3/4);
  widths 6/8 and unmeasured groups: Eq. 8 cost times the per-width scale fitted on the p61 groups (median (a)/Eq. 8 per
  width, report its spread). State a 1-line "differs/same" vs the p47 score: only the state unit costs and the menu change.
- Joint multiple-choice DP over measured packed bytes (the p47 / p52 byte model), menu state {2,3,4,6,8}, KV {2,3,4}.
Plans: C72, C82, C93 at the measured peaks of JG72, DG82 / AQJ82s, D93 (match measured peak within 1 %; report it).
Accuracy: p52 pipeline (code/p52acc.sh MODE M, static joint K/V per layer + state plan), W4, MATH p12 dev fresh120_p12,
cap 16,384, seeds 6-9 AND 10-13. Comparators already measured on seeds 6-9 in the same pipeline family: JG72, DG82 /
AQJ82s, D93 (rerun them on seeds 10-13 in the p52 pipeline if missing, so every contrast is a matched pair).
Report: paired C - comparator per budget (each line "differs: ...; same: ..."), cap-hit, measured peak MB, KV/state
byte split, width histograms; whether the one-currency split moves with the budget as cak1 step 9 allows.
Lanes: gs15 GPUs 1, 2, 5, 7 free now (< 100 MiB twice 40 s; never 3, 6) + Slurm pools; shard arms over all free lanes
(prompts/executor.md Throughput rule). Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN.
