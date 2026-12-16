# E-0128 p57 — Resolves: cak1 A5 (Eq. 8 vs Fisher pseudo-label cost) | constant: Eq. 8 -> nats normalisation (x272 gap)
Derivation process/derivations/cak1/derivation_r1.md (valid, review_2.md) steps 6, 8, 9; obligations block. Executor: sonnet.
Budget <= 4 GPU-h. Write results/probes/p57.md (Korean) + report.md p57 section; jobs lines (launch with eta, end_file).
User rule G-44: NO stride-1 measurement; only gradients, one-step codec statistics, stride >= 128.
GPUs: shared Slurm RTXPro6000 or A100/H200 pools (p51d route works; jobs aqrl_*; 4 CPUs/GPU; no --time) or a free gs15
GPU (< 100 MiB twice 40 s apart; never 3, 6). Executors cannot wait: launch detached, write jobs lines, end; the PI relaunches you.
Same model / weights / calibration traces / codec as the p52 gradient costs (code/mkp52.py, p52/calib152.npz producer):
W4, WikiText calibration, GGA+PW codec incl. 3-bit, 96 groups x 8 heads, widths {2,3,4,6,8}.
Do:
1. For each state group u and width b: (a) Eq. 8 cost as used now (existing calib152 values; recompute only if the
   producer is cheaper than loading); (b) Fisher cost with model-sampled pseudo-labels (derivation step 6/8): on the
   same traces and snapshots, sample y_t ~ q_t (the W4 model's own next-token distribution, >= 4 independent label
   draws), backprop the summed future NLL to the state writeback, form the directional product (g_i . e_i)^2 with the
   one-step codec residual e_i of width b (full vector, not the coordinate-wise sum), average over draws; also the
   coordinate-wise variant sum_k e_ik^2 g_ik^2 with the same pseudo-labels (isolates label effect from off-diagonal effect).
2. Report per width: Spearman (with bootstrap SE over traces) of the 96-group ranks between (a) Eq. 8, (b1) pseudo-label
   coordinate-wise, (b2) pseudo-label directional; ratio (b)/(a) per group (median, IQR) and whether it is common across
   groups and widths (A5 outcome: common ratio -> Eq. 8 usable for ranking; width/group dependent -> correct per width).
3. Normalisation constant: convert (b2) to nats per generated token with the derivation's count n_S / N and the
   gradient scaling h (sum vs mean, snapshot count) of the current Eq. 8 code; compare with the KV unit JSD scale used
   for J72 (alpha = 4.6e-4) and say how much of the x272 gap (ideal 1/8 vs 4.6e-4) the actual normalisation explains.
4. Same for the 16 KV units x {2,3,4} if the gradient code already exposes dL/dK, dL/dV (else skip and say so).
No accuracy jobs. Each comparison line "differs: ...; same: ...".

## Continuation (PI, 12-17 01:1x)
First pass: calls/exec_p57_try1.jsonl. Slurm job 1816087 (calib157.py) FAILED rc=1 in 4 s on n99; its log
(/data-store1/leesangjun/SSD/SJ/actquant_rloop/slurm_logs/aqrl_E0128_p57_1816087.out) shows only START/EXIT 1, so the
error output is not captured: fix the job so stderr reaches the log, smoke calib157.py on one trace first (D-113), find
the cause, relaunch (Slurm or a free gs15 GPU), write jobs lines, end. Rule: no filesystem-wide grep/find (never search
from /; search only the named code dirs).

## Continuation 2 (PI, 12-17 03:5x)
The calibration job (Slurm 1816271) ended rc 0 at 01:09: /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/p57/calib157.npz.
Run the analysis (code/ana_p57.py) and write results/probes/p57.md + report.md p57 section (steps 2-4 of the brief).
CPU only unless a step truly needs a GPU (gs15 GPU 5 is free).
