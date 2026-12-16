# E-0128 p61 — Resolves: cak1 A3 (one-step reference estimate vs deployed per-token re-rounding) at state 2-4 bit, short stride-1 windows
User (12-17 02:0x): "stride 1은 좀 아닌거 같은데 stride 1 할거면 decode token 수가 적어야 함" -> stride 1 only over a
FEW decode tokens after a prefill (never whole sequences). Executor: sonnet. Budget <= 6 GPU-h. Write
results/probes/p61.md (Korean) + report.md p61 section; jobs lines. Executors cannot wait: launch detached, end.
Derivation: process/derivations/cak1/derivation_r1.md (valid; review_2.md): steps 4 and 8; A3 says the lost-write
indicator I_s is set by the deployed (quantized) trajectory, not the reference trace, so state costs at 2-4 bit are
conditional. Test it where it is cheap: a short decode window.
Setup (same model W4, K3 KV, GGA+PW codec with PW-S8 and 3-bit fq125, 96 groups x 8 heads, the 128 contiguous WikiText-2
windows of the p47 protocol): for each window, teacher-forced prefill of the first 2048 - D tokens with the state
quantized as deployed at the prefill end, then D decode positions teacher-forced at stride 1 (state re-rounded EVERY
token, as in deployment), D in {32, 128}. Plans: one group u at width b in {2, 3, 4}, all other groups unquantized
(fp32), plus the all-unquantized base; reuse the p47 sample of groups if all 96 x 3 is over budget (say which).
Measure per (u, b, D):
  (a) stride-1 window JSD minus base (the deployed cost over the window), with paired SE over windows;
  (b) the cak1 step-8 prediction from the REFERENCE trace: one-step codec residual of width b at every decode step on
      the unquantized trajectory, propagated with the model-sampled-label gradient (or Eq. 8 if p57 is not done: say so);
  (c) the same one-step statistic on the DEPLOYED trajectory (residuals of the actually quantized state), and the
      lost-write fraction phi on both trajectories (|write| < Delta/2 coordinates, PW queue as deployed);
  (d) stride-D JSD (one re-rounding for the window) for the cadence contrast.
Report per width: Spearman over groups of (a) vs (b) and (a) vs (d) with bootstrap SE; ratio (a)/(b) median/IQR;
phi_deployed - phi_reference; growth of (a) from D=32 to 128. Outcome for A3: reference one-step estimate ranks groups
like the deployed cost (rho >= 0.8 with SE) -> state 2-4 bit costs usable inside D <= 128; else A3 violated in this scope.
Limit to state: decay windows 1/(1-gamma) longer than D are not covered; report the share of heads with 1/(1-gamma) > D.
GPUs: gs15 free GPUs (< 100 MiB twice 40 s apart; never 3, 6) or shared Slurm (model /SSD/huggingface/Qwen/Qwen3.5-4B).
Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN.

## Continuation (PI, 12-17 02:3x)
First pass: calls/exec_p61_try1.jsonl. Worker p61w1 (Slurm 1816507, n98) FAILED: its .out says "step smoke failed rc 1"
after ~3 min; p61hf (1816506) and p61w2 (1816508) state unknown to me. Read the job's own log, find and fix the cause,
make failures print the last 40 log lines into the .out, re-smoke, relaunch the workers (Slurm or free gs15 GPUs,
never 3, 6), jobs lines, end. If p57 (calib157, model-sampled-label gradients) is done, use it for (b).

## Continuation 2 (PI, 12-17 04:3x)
Workers ended rc 0: p61hf (1816506), p61w3 (1816615), p61w4 (1816616); p61/done holds 81 markers. Check the cell set is
complete (else relaunch the missing shards on gs15 GPUs 2, 5, 7, free now, never 3 / 6), then run ana_p61.py and write
results/probes/p61.md + the report.md p61 section with the A3 outcome. p57 is done (A5 holds for ranking: Eq. 8 vs
model-sampled-label Fisher Spearman 0.99): use its calib157.npz for (b) if your code supports it, else Eq. 8, say which.
