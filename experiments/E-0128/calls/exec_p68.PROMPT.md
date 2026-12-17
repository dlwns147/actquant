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
