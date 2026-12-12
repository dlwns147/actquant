# Executor: E-0108 exec_5 (HELMET at 64K input (128K deferred by the user) on the vLLM fake-quant runner, 7 arms)

You extend and run one preregistered measurement (experiments/E-0108/prereg.md), then stop. Append "## exec_5" at the end of
experiments/E-0108/report.md. Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min
each, ~40 min in all; detach the production runs and hand over run ids and expected ends.
## Why (user 12-13 04:4x: "긴입력은 더 늘려야 겠는데? 64K 128K 해봐", then "64K 까지만 해봐 일단")
HELMET 16K / 32K (exec_2) shows <= 1.6 points between all 7 cells; only KV2 cells move at 32K. Long input needs longer contexts.
## Steps
1. Items: build HELMET judge-free items at 64K for the same 11 tasks (RAG NQ / TriviaQA / HotpotQA / PopQA, re-rank MS MARCO, ICL
   TREC coarse / fine, Banking77, Clinic150, LongQA InfBench QA / MC) with E-0106's builder (experiments/E-0106/code/items106.py helmet
   <lengths>; data under /SSD/actquant_rloop/E-0099/data/helmet_data; only he_nq@64k exists so far). Same n per task as 32K (100; MS MARCO 39,
   InfBench MC 76). Cluster CPU job (code/sjob.sh-style cpu pool) or gs15 CPU; copy items to gs15 E-0108/items_extra if run108 reads there.
2. run108 --bench helmet --lens 64k: max_model_len must cover the longest prompt + cap (Qwen3.5-4B supports 256K); whole-prompt
   prefill as at 32K (enable_chunked_prefill False) if memory allows, else document the change. Smoke: 2 items per cell x A0 / K2S5, scorer
   gold / empty check.
3. Production: 7 arms (A0 R K K2 S5 K3S5 K2S5) x {64K}, ONE arm-length per GPU, on free gs15 GPUs (< 1 GiB used; GPU 3 is another
   user's; E-0098 engine jobs hold some GPUs: never stop them). Launch with a driver that waits for a free GPU and
   sleeps >= 90 s after each launch (exec_2's driver raced two arms onto one GPU and OOMed).
4. Cost: measure wall per arm at 64K from the first finished arm and give the projected GPU-h and wall for 64K in the report.
5. When rows exist: score108.py + joint108.py --helmet (bins 16K / 32K / 64K), pooled and per task.
## Rules
Append launch / submitted / end lines to experiments/E-0108/jobs.jsonl. Never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN,
~/.ssh, ~/.claude.
## State at hand-over (PI, 12-13 04:5x)
exec_4 was stopped by the PI after the user narrowed the run to 64K. Its item-build job E-0108-he64k128k-items2 (Slurm 1765813, CPU) is
running and builds 64K and 128K items: let it finish, use only the 64K items (the 128K files may stay, unused). Continue from step 2. Read
experiments/E-0108/calls/exec_4.jsonl's last messages only if you need its file paths.
