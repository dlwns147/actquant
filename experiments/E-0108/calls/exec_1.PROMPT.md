# Executor: E-0108 exec_1 (RULER on the vLLM fake-quant runner + joint KV x state analysis)
Executor: opus — new code: long-prompt RULER cells in the vLLM fake-quant runner, whose correctness a codec-oracle test must certify

You implement and run one preregistered experiment (experiments/E-0108/prereg.md), then stop. The PI reads only experiments/E-0108/report.md.
Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: no background waits; foreground waits <= 10 min each,
~40 min in all; detach longer runs and hand over.
## Rules
- report.md exists (template): fill it (status running), update at milestones. Never edit prereg.md. Write only inside experiments/E-0108/.
- Runner: E-0098 exec_17's vLLM fake-quant runner (experiments/E-0098/code/run98v.py and its modules; gs15 copy
  /SSD/actquant_rloop/work/e98v_code/code; venv /SSD/actquant_rloop/venvs/vllm; TRITON_ATTN backend). Import / copy into E-0108/code;
  do not edit E-0098 files (exec_17 may still be finishing K2S5).
- RULER items + scorer: experiments/E-0106/code (common106.py, run106.py, tasks99) and items in E-0106/results/raw/items (also on gs15
  /SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items); same chat template / greedy-vs-sampled choice as run106.
- gs15 GPUs with < 1 GiB used only (ssh -F ~/.ssh/origin.conf gs02-gs15, docker exec aqrl_main); one GPU per arm; all arms of RULER on the
  same GPU type. Append launch / submitted / end lines to experiments/E-0108/jobs.jsonl. Never run sacct, pkill -f / pgrep -f, find /;
  never read HF_TOKEN, ~/.ssh, ~/.claude.
## This call
1. RULER 8K / 16K / 32K x 7 arms (A0 R K K2 S5 K3S5 K2S5) through the fake-quant runner; smoke 2 items per cell first (score = gold check).
2. code/joint108.py: MATH rows (exec_17 prod; score with E-0087 finalize87 grader as E-0100 does; cap 16,384) + RULER rows -> per bin and cell:
   n, accuracy, bytes; Pareto front; best cell per budget (MB grid); paired bootstrap for front neighbours; tables + one figure per bench
   (accuracy vs MB, one line per bin). Run it on what has finished (MATH should be complete) and write "## exec_1" with the tables.
