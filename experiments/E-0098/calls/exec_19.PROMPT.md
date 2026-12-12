# Executor: E-0098 exec_19 (packed engine: merge engine98t throughput + engine98k fused state codec; all joint arms at full speed)
Executor: opus — new code (merged scheduler / fused codec / memory layout) whose correctness a codec-oracle test must certify

You build and measure, then stop. The PI reads only "## exec_19" (append one section at the end of experiments/E-0098/report.md).
Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~45 min in all; detach
longer runs and hand over.

## State of play (read "## exec_15", "## exec_16" in experiments/E-0098/report.md first)
- engine98t (exec_16): continuous batching, one slice up to MF 512, fast packed g128 attention (VEC unpack + tf32, 8-11x), K2 sustained
  ~5.5-6.3K tok/s at 512 rows on RTX PRO 6000; state arms still on the old FastStore path (680 tok/s), S5 OOM at MF 512 (fp32 decode scratch).
- engine98k (exec_15): state codec fused into the GDN step (kernel v4 + 6-bit byte-straddle fix); S5 step 64.4 ms vs R 45.7 at 128 rows
  (1.41x) on RTX; acceptance passed for S5 / K2S5 / Sb (S failed top-1 97.6 %).
- Reference: stock vLLM 0.35 bf16 on 512 MATH items cap 16K: 3,429 tok/s on one RTX PRO 6000; vLLM fake-quant runner 2.5-3.7K tok/s per arm.
## Goal (D-089 / D-090)
engine98u = engine98t's scheduler + attention + engine98k's fused state codec, so every joint-grid arm (R, K, K2 with fp32 state; S5, K3S5,
K2S5 with GGA+PW) runs at MF 512 (or the largest that fits) with no fp32 decode scratch per row: target >= 6,000 tok/s sustained per RTX PRO
6000 on the 512-item MATH cap-16K workload for EVERY arm (state arms should be faster than fp32-state arms: they read 9 MB instead of 50 MB).
Then the remaining floors: chunked / batched prefill (prefill is one item at a time, HF reference chunk-GDN; port or write a chunked GDN
prefill kernel), paged KV if rows are memory-capped.
## Rules
- New files only (engine98u.py, run98u.py, bench98u.py ...); import engine98t / engine98k; never edit files other code imports.
- Acceptance (D-081): stored KV / state == codec oracle on 2 items per arm type; teacher-forced top-1 vs engine98j / engine98k >= 98 %; MATH
  100-item cap-8K smoke within noise of the vLLM fake-quant rows (gs15 /SSD/actquant_rloop/E-0098/x17/prod, same items).
- gs15 GPUs 1, 2, 4-7 are yours (GPU 0 is reserved for joint measurements, GPU 3 is another user's); only GPUs with < 1 GiB used at launch.
  Append launch / submitted / end lines to experiments/E-0098/jobs.jsonl. Never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN,
  ~/.ssh, ~/.claude.
## Report "## exec_19": per-arm tok/s table (engine98j / engine98t / engine98u / vLLM fake / vLLM bf16), MF reached, memory, acceptance,
profile of one 512-row step per arm type, what still separates it from 10K tok/s, how to run.
