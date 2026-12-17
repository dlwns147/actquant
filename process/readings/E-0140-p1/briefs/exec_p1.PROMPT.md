# E-0140 p1 — First test (batch 261218-0011-req-Hmqn K1): can GDN state heads be priced for long reasoning without a long backward?
Basis: review scouts/261218-0011-req-Hmqn/gate_claude.md
Follows: both gates' K1 design lines (gate_claude.md arms 1-6 and reads; gate_codex.md: queue-retained replay, cheapest qualifying recipe, stop rules).
Analysis: user G-75: a 16K gradient is acceptable but not always available (new model / KV setting / codec / target length, or
deployment). PI K1: long price ~ s_l x R_h,w(T), R = forward-only read-projected error lifetime under exact codec replay (note
1218-gradfree), s_l a per-layer sensitivity. Gates: (i) in layers 10-17 the p73 gain came from K3 changing downstream sensitivity,
not lifetime (layer-12 heads short memory, p76), so R may do nothing there; (ii) rivals: arXiv:2609.30950 forward-only Gramian
weights (decay, erasure, query read; no calibration) and weight-only tau (E-0074: rho .95 with measured tau); (iii) global rho over
768 heads is near-guaranteed by the 40x layer spread -> use within-band rho and the decisive exchange instead.
Derivation: lht1 A2 + note 1218-gradfree (R drops downstream paths and cross-write terms; head-dependent scales can rerank; only a
common scale is ranking-safe).
Stop if: (1) no arm's 4.45-bit plan differs from both B and C at the layers 0-11 vs 10-17 margin -> no replay, write the finding;
(2) setup check fails (ref vs ref != 0, measured path != W4 AWQ + K3 + GGA+PW with PW queue retained, stride 16).
Already measured: E-0138 p1 (running) prices A (2K WikiText Eq. 8), B (A x c(tau,W)^2, 2612.12939), C (Eq. 8 on the 24 p76 16K
traces; run C_ce24 ended 00:30) and D; it decides whether C beats B in accuracy. E-0138 p2 (running) splits C into corpus vs horizon.
This probe leaves open whether a backward-free or short-backward price reproduces C's plan.
Added: none (arms as written before the 12-18 rule; no choice added at the restart)
Executor: sonnet. Budget <= 5 GPU-h, gs15 lanes not held by E-0138 / E-0139 runs (read their jobs.jsonl; never GPUs 3, 6).
Read-only use of E-0138's code and price matrices (copy to code/); never edit E-0138 files.
Arms (individual heads, menu {2,3,4,6,8}, 4.45 bits/value = 6,998,368 B, K3, the same DP as E-0138 mkp138.py):
 1. R (exact codec replay, PW on, one forward on the 24 p76 traces; accumulate the error outer product) x s_l from the 2K adjoint
    (E-0138 A's matrix, K3 on, per-layer mean).
 2. R x forward finite-difference s_l (unit read perturbation per layer, symmetric +-eta and eta/2 check; no backward at all).
 3. 2609.30950 Gramian weights (or weight-only tau if its Gramian cannot be reproduced; say which) x the same s_l (2K) -> isolates R.
 4. forward-only Gramian x forward s_l (fully backward-free rival).
 5. B and 6. C from E-0138 (reference arms). Also unscaled R (common scale) as the cheapest variant.
Read 1: within-band Spearman vs C (bands 0-5 / 6-11 / 12-17 / 18-23) at widths 2 and 3; plan head-difference vs B and C by band.
Read 2 (decisive): for every arm whose plan differs from B / C at that margin, paired whole-plan long-trace JSD replay on the 24
p76 traces with the PW queue retained (p76 harness; record the queue-reset scorer separately), trace-level paired interval;
~0.06 GPU-h per plan.
Results, decided now: GO = arm 2 or 4 (backward-free) has plan JSD within 2 SE of C and below B -> next probe: dev accuracy
(fresh120 x seeds 6-9) vs C and B, only after E-0138 p1's result (if C does not beat B there, B is the comparator). Retire
backward-free pricing for K3-on state = arms 2 and 4 both > 2 SE worse than B. Retire R specifically = arm 3 equal to arm 1 within
2 SE (then the published Gramian suffices). Otherwise IN BETWEEN: B (one 2K backward) stays the default; report which band carries
the gap. Write results/probes/p1.md (Korean) + report.md; answer first; differs/same per comparison. Commit.

## Site (12-18 restart)
The first run of this call died with the login node (Slurm down). The PI now runs on gs15 (this container): run everything here; GPUs 0, 2, 3, 4, 6, 7 are free now (GPUs 1 and 5 hold E-0138 p2 runs). Check `nvidia-smi --query-compute-apps` before use. Nothing from the first attempt was launched (E-0140 jobs.jsonl is empty).
