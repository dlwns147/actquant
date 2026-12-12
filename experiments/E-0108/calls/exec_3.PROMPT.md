# Executor: E-0108 exec_3 (ZebraLogic on the vLLM fake-quant runner, 7 arms, one GPU; joint analysis)

You extend and run one preregistered measurement (experiments/E-0108/prereg.md), then stop. Append "## exec_3" to experiments/E-0108/report.md
(exec_2 may append too: write your section in one append at the end). Project root /login2-data/leesangjun/SJ/actquant/rloop. One
non-interactive turn: foreground waits <= 10 min each, ~35 min in all; detach the production chain and hand over its run id and expected end.

## Why (user 12-13 03:0x: "zebralogic 부터 해봐")
MATH's single-sample right / wrong scores are too noisy at <= 8K (KV3 0.96 > KV4 0.89 at 4-8K is noise). ZebraLogic grid puzzles give a
partial-credit score (cell accuracy) and their size (4x4 .. 6x6) sets the reasoning length. Long-output bench = ZebraLogic, cap 16,384.
## Inputs
- Items: experiments/E-0106/results/raw/items/zebra.json (100 puzzles, sizes 4x4 .. 6x6, messages + gold; copy to gs15 if missing).
- Prompt rendering = the item's messages with the chat template and thinking on (as E-0106 run106 / E-0099 tasks99 for 'zebra'); sampler =
  the MATH sampler of exec_17 (temperature 1, top-p 0.95, top-k 20, seed per item idx); cap 16,384.
- Scorer: experiments/E-0099/code/tasks99.py zebra_score on the text after </think>: report BOTH value (whole puzzle right) and cell_acc
  (primary), plus parsed, hit_cap, generated length.
- Runner: E-0098 run98v.py (vLLM 0.35 fake quant, TRITON_ATTN) or E-0108's run108.py; add an items-file option in a new file or argument,
  never changing the existing arms' behaviour.
## GPU
ONE gs15 GPU for this run. GPU 0 is running E-0108's HELMET chain (exec_2): do not touch it. Take the first of GPUs 1, 2, 4, 5, 6, 7 that
has < 1 GiB used (E-0098 exec_19's benches end soon); run the 7 arms (A0 R K K2 S5 K3S5 K2S5) sequentially in one detached chain on it.
Smoke first: 2 puzzles x A0 and K2S5, scorer gold / empty check. Never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh,
~/.claude. Append launch / submitted / end lines to experiments/E-0108/jobs.jsonl.
## Analysis
joint108.py: add ZebraLogic with bins by the reference length (A0's generated length AND puzzle size), cell_acc per arm and bin, bytes,
Pareto front, best cell per budget, paired bootstrap for front neighbours; run it on what has finished; give per-arm wall and expected end.
