# E-0128 p59 — Reproduce the GGA+PW paper's accuracy (arXiv:2610.39931) and compare with its published numbers
User (12-17 01:5x): "GGA 정확도 원문 비교 해봐". Executor: sonnet. Budget <= 30 GPU-h. Write results/probes/p59.md
(Korean) + report.md p59 section; jobs lines (launch with eta, end_file). Executors cannot wait: launch detached, end;
the PI relaunches you.
Why: every "ours beats GGA+PW" result so far is against OUR reimplementation (Eq. 8 from StateQuant
methods_ext/gga.py, a third-party port by the PACE author; serving codec fq125 / engine98u ours). The paper's numbers
were never reproduced (E-0054 only matched trace NLL to our E-0049 port). Paper (Qwen3.5-4B): GGA@4 + PW-S8 at 5.784
bit/value: AIME 74.00 %, HMMT 57.58 %; STEP@4 + PW-S8 54.67 / 37.58; seven-task macro 69.83 %; 100K generation cap;
cap-hit (Table 8) GGA@4+PW-S8 4.61 %, FP32 4.54 %; calibration 32 x 2048 tokens.
Steps:
0. Protocol (CPU, no GPU): read the paper (https://arxiv.org/html/2610.39931v1; curl on the login node is fine; save the
   needed passages to knowledge/literature/2610.39931.md) and write the exact protocol table: tasks and item counts
   (which AIME years, HMMT set), samples per item, decoding (temperature, top-p, seed), chat template / thinking mode,
   max tokens (100K), weights precision (BF16 or quantized), KV precision, the state bit plan (GGA@4 target, PW-S8 queue,
   pivot rule), calibration set, metric (pass@1 mean over samples?). Mark every item the paper does not state.
   Compare it line by line with our setup (W4 AWQ weights, K3 KV, MATH p12, cap 16,384): "differs / same".
1. Cost estimate from the paper's mean output length (29.07K for GGA@4+PW-S8) x items x samples, at our measured
   engine throughput; pick the cheapest arm set that tests reproduction: FP32-state control + GGA@4+PW-S8 (paper bit
   plan via our Eq. 8 / StateQuant port) on AIME and HMMT, paper weights/KV precision, paper decoding, 100K cap if the
   engine supports it (else the longest supported and say so). If the full sample count does not fit 30 GPU-h, use
   fewer samples per item and state the resulting CI.
2. Smoke one item per arm (D-113), then run: shared Slurm pools (RTXPro6000, A100/H200; jobs aqrl_*; 4 CPUs/GPU; no
   --time; the model path inside Slurm containers is /SSD/huggingface/Qwen/Qwen3.5-4B, p57 found the other path
   missing) and any gs15 GPU free twice 40 s apart (never 3, 6).
3. Report: our accuracy vs the paper's per task with binomial / bootstrap CI over items x samples, the FP32 control vs
   the paper's FP32, cap-hit vs Table 8, measured state bit/value vs 5.784. Verdict per task: reproduced (paper value
   inside our CI), not reproduced (outside), or not comparable (protocol difference named).
Rules: no filesystem-wide grep/find; never sacct, pkill -f, pgrep -f; never read HF_TOKEN; no HF downloads on the
login node (a missing dataset: fetch on gs15 inside aqrl_main or a CPU Slurm job).

## Continuation (PI, 12-17 02:3x)
First pass: calls/exec_p59_try1.jsonl. Both smoke jobs FAILED rc=1 after 4-9 min (Slurm 1816503 arm G on n98, 1816504
arm FP on n99); the Slurm .out has only START/EXIT, so read the job's own log (as p57 found: the Python error sits in the
run log, not the .out). Find the cause (vLLM 100K max-model-length memory? --kv NONE + fq125 path? Triton compile?
paths inside the container?), fix, make the job print the last 40 log lines into the .out, re-smoke, then launch the
full runs if the smoke passes (measure tok/s; choose samples per item to fit the 30 GPU-h budget). End after launching.

## Continuation 2 (PI, 12-17 02:5x)
Rescore job p59rs (Slurm 1816601) ended rc 0: read p59/acc/pu_SMF.jsonl / pu_SMG.jsonl. Then measure throughput at
MAXSEQS=64, choose samples per item for 30 GPU-h, launch the full FP and G runs. Lanes: gs15 GPUs 2, 4, 7 (and 0) are
free now (check < 100 MiB twice 40 s apart; never 3, 6; ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15,
work inside docker aqrl_main as root) plus Slurm RTXPro6000 / A100 / H200. Shard items over every free lane
(prompts/executor.md Throughput rule). End after launching.

## Continuation 3 (PI, 12-17 03:0x)
All full-run shards failed within 10-16 s (Slurm 1816742-1816746): the .out shows run131.py
AutoTokenizer.from_pretrained(a.model) -> "Couldn't instantiate the backend tokenizer" = the model path given to the
shards does not hold the BF16 model inside the Slurm container (same failure as p57; the smoke used a path that worked:
use that one, check it exists in the container before launching, /SSD/huggingface/Qwen/Qwen3.5-4B is mounted read-only).
Fix, smoke one shard for 2 min, then relaunch all shards over gs15 free GPUs + Slurm. End after launching.

## Continuation 4 (PI, 12-17 06:0x)
All 8 shards are done: gs15 /SSD/actquant_rloop/E-0128/p59/acc pu_{G1,G2,G3,FP2,FP3} and Slurm assets
.../E-0128/p59/acc pu_{G0,FP0,FP1}. Merge, score and write the comparison with the paper (step 3): per task (AIME 2026,
HMMT Feb 2026) accuracy of FP32 state and GGA@4+PW-S8 with CIs over items x samples vs the paper's values, cap-hit vs
Table 8, mean output length vs the paper's, measured state bit/value; verdict per task (reproduced / not / not
comparable, naming the protocol difference). Write p59.md + report.md section. No new GPU work.
