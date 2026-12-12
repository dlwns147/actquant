# Executor: E-0098 exec_16 (throughput engine: vLLM-class tok/s for Qwen3.5-4B W4 + packed KIVI g128 + state codecs)
Executor: opus — new code (scheduler / memory layout / CUDA-graph decode) whose correctness a token-identity or codec-oracle test must certify

You build and measure one engine, then stop. The PI reads only "## exec_16" in experiments/E-0098/report.md. Project root
/login2-data/leesangjun/SJ/actquant/rloop (run commands from there). One non-interactive turn: no background waits; each foreground wait
<= 10 min; ~40 min in all; detach longer runs and hand over.

## Context (user directive D-087: "vllm 급 처리량 나오게 gs15 다써서 빨리 해결하라고")
All benchmarks are stopped; this is the only priority. Measured (exec_13 / engine98i, RTX PRO 6000, 4B W4 w4c): 128-row step 49.7 ms
(2,559 tok/s), 8-row step 22.2 ms (360 tok/s); production long-output runs average only 250-600 tok/s per GPU because slices empty
(fixed MF x Tmax arenas, batch capped at 128, long tails) and state arms are 5x slower per step. A stock serving engine reaches
~10,000+ tok/s per GPU on a 4B model. TARGET: >= 10,000 generated tok/s per GPU sustained over a long-output workload (MATH items,
cap 16,384, sampling as E-0100) for the KV-only arms (K4/K3/K2 g128), and >= 5,000 for the state arms (S5 = GGA+PW, K2S5).
exec_15 is concurrently fusing the state codec into the GDN step (engine98k.py, gdn98k.py, state98k.py): do NOT edit its files; import
them when they help (E98K_* switches) and say which version you used.

## Rules
- Build engine98t in NEW files (engine98t.py, sched98t.py, run98t.py, bench98t.py) under experiments/E-0098/code; never edit files that
  other code imports. Packed KV only (no fake quant, D-055). Numerics may differ slightly from engine98j (D-081): accept by (a) stored
  KV / state == codec oracle on 2 items, (b) teacher-forced top-1 vs engine98j >= 98 %, (c) 100-item cap-8K MATH smoke accuracy within
  noise of engine98j rows (/SSD/actquant_rloop/E-0100/raw98j on gs15: R / K / K2 short200 are complete).
- gs15: ssh -F ~/.ssh/origin.conf gs02-gs15, docker exec aqrl_main, env experiments/E-0098/code/env_x14.sh pattern, push code with an
  x14.sh-style rsync to /SSD/actquant_rloop/work/e98t_code/code. GPUs 0-2 and 4-7 are free for you and exec_15 (use a GPU only if it has
  < 1 GiB used; GPU 3 belongs to another user). Never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.

## This call
1. Profile one decode step at 128 and 512 live rows (graph on): where the ms go (W4 GEMM, attention, GDN, sampler, host). Write the table.
2. Scheduler: continuous batching with immediate refill from a large item pool (all items of a run in one process), paged / growing KV and
   state storage so the live batch can reach 256-512+ rows within memory (packed KV g128 is ~4.5-8.5 KB/token, state 50 MB fp32 or 9 MB S5),
   chunked prefill of joining items interleaved with decode, whole-step CUDA graphs per batch bucket, no host syncs in the step.
3. bench98t.py: tok/s over a fixed MATH workload (512 items, cap 16,384, or a 20-minute window) for K4, K2, S5, K2S5 on one GPU each, in
   parallel on gs15; compare with engine98j on the same workload; also the batch size reached and GPU memory.
4. If a stock vLLM can be installed in a separate venv on gs15 (/SSD/actquant_rloop/venvs/vllm; pip; no system changes) and supports
   Qwen3.5-4B, measure its bf16 tok/s on the same workload as the reference ceiling; if not installable in ~10 min, say why and skip.
5. Write "## exec_16": profile table, design, acceptance results, tok/s table vs target, how to run (run98t.py), what remains.
