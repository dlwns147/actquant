# E-0128 p68 — Single-head state cost measured DIRECTLY against the unquantized model (no JSD - JSD)
User (12-17 12:2x, G-55): "왜 jsd-jsd 를쓰는 거임 원본에서 head 만 낮춘걸 쓰는게 아니라?". Rules: G-51 no stride 1;
G-52 JSD only (gradient = diagnostic).
Executor: sonnet. Budget <= 14 GPU-h. Lanes: Slurm shared pools ONLY (RTXPro6000, A100-80GB/H200, H200-ZT; all idle;
p65 ran this harness on Slurm, reuse that path; model /SSD/huggingface/Qwen/Qwen3.5-4B, W4 model as in p65). gs15 is busy
with p67 - do not use it. Write results/probes/p68.md (Korean, paired SE) + report.md p68 section; jobs.jsonl lines with
eta. Smoke, launch detached jobs, end; the PI relaunches you.
Why: every head cost so far was a DIFFERENCE: p51 = JSD(cell, bf16 teacher) - JSD(base, teacher) with KV quantized in
both; p64/p66 = JSD(B2) - JSD(cell) with the other 767 heads at 2 bit and K3 KV. The base error (~1.5e-2) dwarfs one
head (~1e-5), and every other quantized unit re-rounds differently once one head changes, so the difference has random
sign (84-89 % under 2 SE). Remove both causes: reference = the W4 model with bf16 KV (no KV quant) and fp32 state (no
state quant) = the student's own unquantized-state output; cell = the same model with ONLY head h's state quantized
(GGA+PW codec fq125 with PW, widths {2,3,4,6,8}); cost = JSD(reference, cell) scored directly per window (>= 0), no
subtraction. Nothing else is quantized, so there is no rounding cascade from other units.
Setup: 128 WikiText-2 windows x 2048 (p47 protocol), stride 128 (and stride 32 for a 96-head sample if the budget allows),
reference logits dumped once (or on the fly). All 768 heads x 5 widths = 3840 cells; batch windows (Throughput rule).
Smoke: 3 heads x {2, 8}; report direct value / SE and s/cell before the full launch; if it does not fit, do widths
{2,3,4,8} first.
Report: fraction above 2 SE per width (target: most heads); monotone 2>=3>=4>=6>=8; per-head sum over 8 heads vs a group
measured the same way for 12 groups (additivity at the unquantized point); Spearman with Eq. 8 (diagnostic), p66
regression effects, p64 single-head gains, p65 group costs. Then head-DP state plans from these costs only (menu
{2,3,4,6,8}) at 7 MB and 9.09 MB, bytes = P52DB7 / P52DB9p09; accuracy (p52 pipeline, K3, seeds 6-9 and 10-13) vs
P52DB7 / P52DB9 (+ s10) - if p52acc.sh is gs15-only, write the plans and say so; the PI places the accuracy runs.
Every comparison line: "differs: state cost source (direct single-head JSD vs ...); same: head DP, menu, bytes, W4 + K3,
codec, items, seeds".
Rules: no filesystem-wide grep/find; never sacct, scontrol write batch_script, pkill -f, pgrep -f; never read HF_TOKEN;
kill exact PIDs; cancel only own jobs; own new logs; delete own temp files.

## Addition (PI, 12-17 12:3x; user G-56 "state 오차를 반영하는게 더 좋은 모델링 아닌가?")
The direct cost c_u is measured at the unquantized point; the deployed cost also has interaction with the other quantized
state (cak1: C = sum c_u + sum x_uv + rho; unit sums over-predicted whole JSD by 0.61-0.76 before). Build a SECOND plan arm
that keeps the per-head ranking from c_u inside each group but rescales each group's head costs per width so their sum
equals that group's p65 cost (stride-16 group JSD measured with the rest quantized = operating point). Plans P68H (c_u
only) and P68HG (c_u rescaled to group costs) at 7 MB and 9.09 MB; report how many heads change between them. Accuracy as
above for both arms.

## Note (PI, 12-17 12:4x): precedent p51
p51 already measured one head quantized with everything else original (W16 student, no KV quant), but against a bf16
teacher from a different forward path (full forward) while the student ran the stride-128 chunked cache path: the
unquantized student already sat at U_base 1.5e-4 from the teacher, head costs (width 4-8 median ~0.003e-4) were
JSD(cell) - U_base, and 68-87 % were unresolved, 41-65 % negative. p68's reference MUST be the same model, same chunked
path, same stride, unquantized state, so that JSD(reference, reference) is exactly 0 - verify that first in the smoke
(print it). Report p68 vs p51 head costs (Spearman, resolution) to show what the shared path changes.

## Continuation (PI, 12-17 13:0x): decision = diagnostic first, then the grid
Smoke found a width-independent floor (one head quantized: 2 bit 1.095e-4 vs 8 bit 1.073e-4; floor 3e-5..2e-4 by
layer/head) with the reference exactly 0. Find its cause before the grid. One diagnostic job (gs15 GPUs 0-2, 4, 5, 7 are
free; Slurm also fine), same head(s) (layer 12 head, layer 0 head 1, + 6 more heads of layer 12):
  (a) width 16 and width 32 / "identity" codec (codec path on, no rounding) - is the floor the PATH, not quantization?
  (b) PW off at widths 2 and 8 - is PW (its scale / write path) the width-independent term?
  (c) the head's state forced through the codec's dtype casts only (no quantization) if the codec has separable steps;
  (d) repeat of the same cell (determinism), and two heads of the same layer quantized together vs alone (per-layer
      constant or per-head?).
Report each as JSD(reference, cell) with SE and say in one line what the floor is. Then:
  - if the floor is a path / cast artifact that deployment also has, the per-head cost = JSD(cell at w) - JSD(cell at the
    floor arm) is a DIFFERENCE of two numbers measured on the same path with the same head; report its SE at widths 2-8
    on the 3 smoke heads before going on;
  - if the floor comes from something the deployed codec does not do, fix the harness so the floor arm gives 0, say so.
Then launch the grid (768 heads x {2,3,4,6,8}, stride 128) split over gs15 GPUs 0, 1, 2, 4, 5, 7 AND the Slurm pools
(claim-based workers; each job its own new log; eta lines), and end. The PI relaunches you for analysis, plans
(P68H, P68HG; see Addition G-56) and accuracy.

## Continuation 2 (PI, 12-17 14:0x): speed up the grid (user: "왤케 느리지? 더 빨리 잴 수 없나?")
Only 3-4 of the 16 Slurm grid jobs run at once (pool cap), ~45 min each -> ~3 h. gs15 is the SAME GPU type (RTX PRO 6000
Blackwell). Cancel the PENDING grid jobs (own job ids only; leave RUNNING ones), and run those shards on gs15 GPUs 2, 4, 5,
7 inside aqrl_main (0 and 1 stay for p69's smoke), with the same harness copy and E125_SYNC=1 (copy code/strided128_p68.py
and the fq125 copy into the container path you need; never edit files a running job uses). First check bit-identity: one
cell run on gs15 vs the same cell from a finished Slurm shard (or the smoke) must match exactly; if not, say so and use
gs15 only for whole shards with their own reference dumped on gs15. Each job its own log; eta lines. End after launching.

## Continuation 3 (PI, 12-17 14:0x)
The 13 cancelled shards (grid04-16) now run nowhere - restore them first. No staging folder outside your scratchpad:
stream files straight into the container, e.g. `tar -C <slurm assets dir> -cf - <files> | ssh -F
/login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec -i aqrl_main tar -xf - -C /SSD/actquant_rloop/E-0128/x68"`
then rename code52 -> code68 INSIDE the container (docker exec ... sed). If a command is denied, split it into single
steps and say which step was denied. GPU 1 and 4 on gs15 are p69's (ours), 3 and 6 are other users'. Run the bit-identity
check on GPU 2 (one cell vs grid01's same cell), then shards on gs15 GPUs 2, 5, 7 (claim-based, own logs) AND resubmit the
rest to Slurm RTXPro6000 (1 free slot now; more as grid01-03 end) so that every shard has a lane. eta lines. End.
