# E-0128 p70 — One-currency joint KV x state plan from fp32 single-unit JSD costs (KV units measured like p69)
Rules: no stride 1 (G-51); JSD only (DEC-1217-d); never a 2-bit / quantized base (G-57): reference = unquantized model,
cell = ONLY one unit quantized, same path, fp32 compute (p69 harness code/strided128_p69f.py --pfx, A432 = W4 weights).
Executor: sonnet. Budget <= 8 GPU-h. Lanes: gs15 GPUs 5 and 7 now (0, 1, 2, 4 run p69 accuracy; take them as they free;
never 3, 6). Write results/probes/p70.md (Korean, paired SE) + report.md p70 section; jobs.jsonl with eta.
Why: p69 single-head state costs measured this way resolve (84-89 % > 2 SE, 97 % monotone, additive 1.00) and the
JSD-only head plan ties the gradient head plan at 9.09 MB (-0.8±1.6, +2.5±1.7). D1 is the JOINT KV + state plan; p62/p65
mixed currencies (KV unit JSD from a bf16 teacher on another path). Put KV in the same currency.
Setup checks in ONE smoke before any grid (process/memory.md 12-17 14:3x): (1) reference vs itself = 0; (2) a no-op KV
cell (cast only) ~ 0; (3) K and V of 3 layers at widths {4,3,2} monotone and > 2 SE; (4) s/cell profiled (prefix reuse
from the unit's layer) and the grid wall-clock stated.
Grid: every full-attention layer's K and V separately at widths {4, 3, 2} (KIVI-style, the deployed K3 codec settings,
group as deployed), 64 windows, stride 128. Additivity check: K3-all and the p62 plans' KV parts measured whole vs sum of
units. Then the joint DP (KV units + p69 state head costs, one currency, no alpha; menu state {2,3,4,6,8}) at measured
peaks 72 / 82 / 93 MB (same ledger as p62), plans P70J72/82/93; accuracy (p52acc.sh, seeds 6-9 and 10-13) vs p62's
C72/C82/C93 and the incumbents JG72 / DG82 / D93. Every comparison: "differs: ...; same: ...", budgets as measured peak.
Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN; kill exact PIDs; own new logs;
stage files only inside your scratchpad or stream them (tar | ssh | docker exec -i tar); delete own temp files.
Launch each step when the previous ends via a detached chain; end after launching the chain.

## User rule (12-17 18:3x, G-62): no head groups anywhere; state units are single heads (p69 costs), never groups.
