# Executor: E-0098 exec_21 (state codec kernel: from 4.8 ms to near the 0.25 ms bandwidth floor per GDN layer at 512 rows)
Executor: opus — new code (fused GDN + GGA+PW codec kernel) whose correctness a codec-oracle test must certify

You build and measure, then stop. Append "## exec_21" at the end of experiments/E-0098/report.md (exec_20 also appends: one append at the
end). Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~45 min in all.

## Why (exec_19 §3-4; user 12-13 04:3x: "그게 큰 병목이면 넣어")
At 512 rows the state arms' fused codec (gdn98k v4, _p1 + _p2) takes 4.81 ms per GDN layer = ~115 ms of a ~135 ms step (K2S5 3.8K tok/s vs
K2 6.3K). The bandwidth floor of the 9 MB-per-row state is ~0.25 ms per layer. This is THE bottleneck of every joint (KV + state) arm.
## This call
1. Decompose the 4.8 ms (micro-benchmark test19-style on the exec_15 dump tiled to 512 rows, RTX PRO 6000): time each part — code unpack
   incl. 6-bit byte-straddle and fp16 pivot heads, dual-axis scale fit (absmax + weighted LS refit) on every token's re-round, PW queue
   (FP8 p, v; propagation by A_t; merge), GDN update, re-pack. Also per-head bit mix vs a uniform-4-bit plan at the same layout, to price the
   mixed precision itself. Table first: this answers whether per-head mixed precision or the per-token re-round is the cost.
2. Fix the largest parts, cheapest first, each as a switchable variant (env), all keeping the codec's stored values (oracle) unless stated:
   num_warps 2 (exec_19: 4.38 ms), fewer passes / no fp32 O' round trip, better tiling / vectorized unpack, byte-aligned layout for the 6-bit
   heads. Then, as SEPARATE flagged variants that change numerics (D-081 acceptance needed, report but do not switch the default):
   (a) re-round only when the PW window flushes (every 8 tokens) instead of every token, (b) reuse scales between re-rounds, (c) bit menu
   {2, 4, 8} re-planned with GGA's DP at the same budget.
3. For each variant: ms per layer at 128 / 512 rows, projected step and tok/s for S5 / K3S5 / K2S5, and the codec oracle (stored codes ==
   statecodecs.fit_codes on 2 items; reduction-order differences reported as heads / max code step). For numerics-changing variants also the
   teacher-forced top-1 vs engine98k (>= 98 %).
## Rules
New files only (gdn98x.py, state98x.py, bench21.py ...); never edit files other code imports (exec_20 is building engine98w now). gs15 GPUs
with < 1 GiB used (GPU 3 is another user's). Append launch / submitted / end lines to experiments/E-0098/jobs.jsonl. Never run sacct,
pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
