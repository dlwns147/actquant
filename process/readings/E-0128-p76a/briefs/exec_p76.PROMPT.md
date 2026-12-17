# E-0128 p76 — Price state heads on LONG reasoning traces (calibration prompts, not benchmark items), head DP, held-out accuracy
Why: p72 (results/probes/p72.md) - teacher-forced JSD on MATH reasoning generations orders plans as accuracy does
(H7 6.83 > DB7 5.49 > HG7 4.94 e-3; acc 37.9 / 46.7 / 53.5); H7 separates only after 2K tokens (8-16K +2.27e-3), is better in
0-512. Every WikiText variant (stride 16/128, PW on/off, K3 on/off; p71, p74) ranks DB7 worse than H7 = wrong. So head costs
must be measured on long reasoning traces. User asks how to solve the generation-length problem (G-67) and wants head-level
analysis (G-61); groups rejected (G-62); stride 1 rejected; state only (G-65).
Rules: D-126 "no bench data in calibration" -> calibration prompts must NOT come from MATH / ZebraLogic / any bench item
(pick a non-benchmark reasoning prompt set available offline on gs15, or fetch on gs15 inside aqrl_main to /SSD; say which
and why it is not bench data). Verdict items (MATH p12 dev / fresh120 / held-out) only judge. JSD only; never a quantized
base; bits/value in reports. Executor: sonnet. Budget <= 24 GPU-h.
Lanes: gs15 GPUs < 100 MiB twice 40 s apart (1 and 7 free now; p75 holds 0/2/4/5 for its 2-bit stage, ~1 h; never 3, 6).
Reuse: code/p72/strided128_p72.py (trace-fed harness with admission control, fq125 PW path, K3 fake-quant) and p74's replay
notes (PW replay is valid; deviations are 1-ulp chaos). Do not rebuild.
Setup checks in ONE smoke before any grid (process/memory.md): ref vs ref = 0; cast-only ~ 0; widths monotone > 2 SE on 4
heads (layers 0, 6, 12, 18); s/cell profiled and grid wall-clock stated; list each step of the deployed path (W4 AWQ, K3 KV,
GGA + PW state codec at decode cadence, dtype) vs the harness, naming each difference.
Steps:
 1. Traces: fp32-state, W4, K3 generations (vLLM, the accuracy harness code52/run131.py with --state fp32 / mode F-like, cap
    16,384) on N calibration prompts (choose N so that total scored tokens give 2-bit head costs > 2 SE; start ~32-64
    prompts, keep those that run >= 4K tokens). Save gen_ids.
 2. Single-head costs on those traces: teacher-forced, prompt in one chunk, generation in 16-token chunks, PW replay, K3 on,
    JSD vs the fp32-state reference, averaged over positions (also keep by-position bins 0-2K / 2-8K / 8-16K). Stage: width 2
    for all 768 heads; widths 3, 4, 6 only where the 2-bit cost > 2 SE. Use every free GPU, several processes per GPU if it
    helps (measure).
 3. Whole-plan check on the calibration traces: H7, DB7, HG7 must order as accuracy (H7 worst) before trusting step 2.
 4. Head DP (results/p69 mkp69dp.py, menu {2,3,4,6,8}) at 4.45 and 5.78 bits/value (6,998,368 / 9.09 MB). Report width changes
    vs H7 / HG7 / DB7 by layer, and Spearman with p69 (WikiText, KV off) and p75 (WikiText, K3) costs if available.
 5. Accuracy on items not used for any choice so far (a held-out MATH set; say which), K3, seeds 6-9 (+10-13 at 4.45):
    paired vs DB7 (gradient), H7, HG7; report the cap-hit rate per plan.
Write results/probes/p76.md (Korean) + report.md p76 section; answer first; differs/same per comparison. Commit.
