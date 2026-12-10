# E-0091 — at long input (>= 16K), does the quantization damage grow with output length? (measurement, user-requested)
kind: measurement (no win / kill predictions). User 2026-12-10: "LongProc 처럼 출력 조금 늘렸을 떄랑 RULER babilong 처럼
출력이 짧을 떄의 영향을 조금 분석해봐" (long context = >= 16K input). Where: co-located on GPUs 0, 3, 7 (E-0090's
hybrid jobs use ~15 GB each) with a per-process memory cap, then freed lanes; <= 24 GPU-h.

## Why
Long-generation results so far have short input (MATH, GSM8K: hybrid KV2 -32.5 at 32K output; dense W4+KV2 = fp16).
Long-input results have short output (E-0068 retrieval 98-100% in every arm; E-0085 RULER vt at 32K with ~1K output:
fp16 99.6, W4+KV2 97.6, knapsack 94.4, grid 85.2). Whether the damage of a given W / KV config depends on how much it
must generate over a long input is unmeasured; it decides whether a long-input allocation can be judged on
short-output tasks.

## Design
Models: dense Qwen3-8B, hybrid Qwen3.5-4B; non-thinking (so output length is set by the task, not by reasoning),
greedy. Input lengths 16K and 32K tokens.
Output tiers at the same input length:
- short (<= 64 tokens): RULER variable tracking and multi-key NIAH (E-0083 / E-0085 generators), BABILong qa1-qa3.
- medium (~0.5K) and long (~2K): LongProc tasks with those output tiers that reach the input length (html_to_tsv,
  path_traversal, and a third if available at 16K / 32K; the executor lists which exist; none is synthesized here).
Items: 40 per task x length (new seeds 91091; not E-0083 / E-0085 items).
Arms: FP reference (dense BF16 + KV16; hybrid BF16 + KV16 + FP32 state); W4 + KV4; W4 + KV2 (dense: project AWQ table,
KIVI as E-0085; hybrid: W4 AWQ-only, PACE48, KIVI as E-0084). Dense also E-0085's knapsack and grid picks (5.155 GiB).
Scoring: each task's official metric (exact match / F1 / row-level F1 for LongProc), capped runs score 0.

## Report
Per model x task x length x arm: score, output tokens mean / median, cap rate, failure types, 2 examples per arm with
the largest loss. Main read: gap(arm) = FP - arm per output tier, paired 95% bootstrap interval, and the change of the
gap from short to medium to long tier (difference of gaps with interval; same model and input length). For LongProc,
score by output position (first / second half of the required rows) to see whether errors accumulate along the output.

## Use
Descriptive (the user's analysis). If the gap grows with output tier for an arm (difference of gaps with interval
excluding 0), long-input allocations must be judged with long-output tasks; if flat, short-output tasks suffice at long
input. It sizes the long-context stage after Q-019 stage 2. Development items only.
