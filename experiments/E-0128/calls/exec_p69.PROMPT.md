# E-0128 p69 — Single-head state cost on W16 weights, bf16 vs fp32 compute (remove the bf16 rounding floor)
User (12-17 13:2x, G-58): "아 그냥 weight 도 16으로 해놓고 측정해보든가". Rules: no stride 1 (G-51); JSD only (G-52); never a
2-bit base (G-57): reference = unquantized model, cell = ONLY one head's state quantized.
Executor: sonnet. Budget <= 10 GPU-h. Lanes: gs15 GPUs 0, 1, 2, 4, 5, 7 (aqrl_main; never 3, 6). p68's grid runs on Slurm
RTXPro6000 - leave it. Write results/probes/p69.md (Korean, paired SE) + report.md p69 section; jobs.jsonl with eta.
Smoke first; launch detached; end; the PI relaunches you.
Why: p68 (W4, bf16 KV, fp32 state, same-path reference with JSD exactly 0) found that quantizing ONE head at any width -
even a plain fp16 cast (w16) - gives a per-layer floor (layer 0 ~2e-4, 12 ~1.07e-4, 23 ~3e-5), the same for 1 or 4 heads:
any bit-level change of a state goes through bf16 compute and re-rounds everything downstream. The width signal is a small
difference on top (layer-12 head: w2 +0.22±0.06e-5 over the w16 arm; layer 0 unresolved). Remove the floor at its source.
Arms (use the p68 harness copy code/strided128_p68.py / code52 with E125_SYNC=1; 128 WikiText-2 windows x 2048, stride 128,
reference dumped per arm on the same path; KV unquantized):
  A16  = W16 original weights (/SSD/huggingface/Qwen/Qwen3.5-4B), bf16 compute (the user's request);
  A32  = W16 weights with the whole model in fp32 compute (weights + activations fp32; state fp32);
  (A4-32 = the W4 model dequantized to fp32 compute, if cheap: deployment weights without the bf16 floor).
Smoke per arm, same heads as p68 (layer 0 heads 0/1, layer 12 head 5, layer 23 one head): JSD(reference, cell) at w16
(floor arm), w8, w4, w3, w2, paired SE; also the all-fp32 plan (must be 0). Answer first in one line: does fp32 compute
remove the floor, and are w2..w8 costs then above 2 SE?
If an arm removes the floor and most smoke cells are above 2 SE: run the grid for that arm (768 heads x {2,3,4,6,8},
claim-based workers over the 6 gs15 GPUs), then report resolution, monotonicity, additivity on 12 groups, Spearman vs Eq. 8
(diagnostic), p65 group costs, p51 head costs; build head-DP plans from these costs only (menu {2,3,4,6,8}) at 7 MB and
9.09 MB (bytes = P52DB7 / P52DB9p09) and run accuracy (p52acc.sh, K3, seeds 6-9 and 10-13) vs P52DB7 / P52DB9 (+ s10).
Each comparison: "differs: state cost source (...); same: head DP, menu, bytes, W4 + K3 deployment, codec, items, seeds".
Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN; kill exact PIDs; own new logs;
delete own temp files.

## Speed (PI, 12-17 14:0x; user: "왤케 느리지? 더 빨리 잴 수 없나?")
Before any grid: a cell quantizes ONE head of ONE layer, so every layer before it is identical to the reference. Cache
the reference hidden states / states at each layer input once per window batch and run each cell from that layer only
(prefix reuse); group cells of the same layer into one batched forward where shapes allow. Report s/cell before vs after.
If fp32 compute removes the floor, drop the w16 floor arm (1/6 of cells). Use every free gs15 GPU (0, 1, 2, 4, 5, 7) with
claim-based workers; target: the 768 x 5 grid in under 1 hour wall clock.

## Scope cut (PI, 12-17 14:1x; user: "bf16을 굳이 재야하나? 이미 성능이 잘 안나오는 걸 알지 않나")
Drop the A16 (bf16 compute) arm everywhere after the smoke: bf16 compute is known to give the floor (p68). Grid, plans and
accuracy use the fp32-compute arm only (A32, or A4-32 if it also removes the floor - prefer A4-32 as it is the deployed
weights).

## Continuation (PI, 12-17 14:2x): decision = A432 grid, made fast; p68 stopped
fp32 compute removed the floor (A432 = A32; monotone; layer 12 z 13-18). Decision (DEC-1217-e): run the A432 grid and STOP
p68 (its bf16 floor-difference costs are superseded): cancel your own p68 Slurm jobs (running 1820319-21 and pending
1820884-89; own ids only) and stop the p68 gs15 workers by exact PID (x68 workers on GPUs 2, 5, 7). Then:
  1. Speed first (user asked twice): prefix reuse - reference activations / states cached at each layer input once, each
     cell runs from its head's layer only; batch the heads of one layer that share widths where the kernel allows. Measure
     s/cell after; report the speedup. Target <= 15 s/cell.
  2. Windows: 64 (layer-12 z 13-18 at 128 -> ~9 at 64); keep 128 for layer 0-2 heads if their z falls below 2 at 64.
  3. Widths {2, 3, 4, 6, 8} (w6 now measured).
  4. Lanes: gs15 GPUs 0, 1, 2, 4, 5, 7 (claim-based workers) + Slurm RTXPro6000 if the fp32 path runs there bit-identically
     (check one cell); eta lines.
Then analysis (resolution, monotonicity, additivity on 12 groups, Spearman vs Eq. 8 / p65 groups / p51), plans P69H (costs
only) and P69HG (rescaled to p65 group costs, G-56) at 7 MB and 9.09 MB, accuracy (p52acc.sh, K3, seeds 6-9 and 10-13) vs
P52DB7 / P52DB9 (+ s10) - launch each step when the previous ends via a detached chain; end after launching the chain.

## Speed note (PI, 12-17 14:3x; user: "왜 fp32는 40초나 걸리는데? 최적화 안했지?")
Profile one cell first (where do the 43.7 s go: the p69_gdn32 recurrence, other layers, I/O?). The fp32 GDN path must be a
chunked kernel, not a per-token loop: use fla's chunk_gated_delta_rule in fp32 if it accepts fp32 (or a chunked torch
implementation: chunk 64, matmul form), checked against the float64 recurrence (<= 1e-6 rel). Combined with prefix reuse
and 64 windows, report s/cell and the grid wall-clock before launching it.
