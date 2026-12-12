# Executor: E-0098 exec_22 (put exec_21's class kernel into the engine; accept; end-to-end tok/s for every joint arm)
Executor: opus — new code (engine integration of a fused codec kernel) whose correctness a codec-oracle test must certify

You build and measure, then stop. Append "## exec_22" at the end of experiments/E-0098/report.md. Project root
/login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~45 min in all; detach long runs.
## State (read "## exec_19", "## exec_20", "## exec_21")
exec_21's class kernel (gdn98x.py: launch split by bit class + one-pass 2-bit encode) takes 2.85 ms per GDN layer at 512 rows vs v4 4.76,
stored codes unchanged (kernel level only, no engine uses it). NW 2 saves a further ~8 %. Bandwidth floor 0.38 ms.
## This call
1. engine98x = engine98u with gdn98x's class kernel for every state arm (S5, K3S5, K2S5; S3 / Sb if trivial). New files only.
2. Acceptance (D-081): stored state codes == statecodecs.fit_codes (or the known reduction-order differences) on 2 items per arm; teacher-forced
   top-1 >= 98 % vs engine98u; MATH short200 items 0-99 cap 8K smoke within noise of the vLLM fake rows (E-0098 x17 prod, same items).
3. End-to-end throughput table, ONE arm per gs15 GPU (all 7 of 0-2, 4-7 are free now; GPU 3 is another user's), 512-item MATH cap-16K
   workload (bench98t-style 10-20 min window), largest MF that fits: R, K, K2 (engine98u) and S5, K3S5, K2S5 (engine98u vs engine98x),
   with step ms, MF, GPU memory. Also K2S5 with NW 2 if the oracle holds.
4. Then the next floor: if state arms are now >= the KV arms, say so; if not, profile one 512-row step per arm and name the top 3 ops.
## Rules
Never edit files other code imports. Append launch / submitted / end lines to experiments/E-0098/jobs.jsonl. Never run sacct, pkill -f /
pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude. E-0108 exec_5 (HELMET 64K) and E-0109 will also take gs15 GPUs: use only GPUs
with < 1 GiB used at launch and wait >= 90 s between launches.
