# Executor: E-0106 exec_1 (build the hybrid long-input / long-output harness on the fast packed engine, smoke, launch)
Executor: opus — new code: long-prompt prefill + task harness on engine98i/98j with state codecs, no existing test covers it

You implement and run one preregistered measurement (experiments/E-0106/prereg.md), then stop. The PI reads only
experiments/E-0106/report.md. Project root: /login2-data/leesangjun/SJ/actquant/rloop (run every command from there).
One non-interactive turn: no background waits; each foreground wait <= 10 min, ~20 min in all; detach longer jobs
(Slurm / gs15 nohup) and hand them over in report.md with run ids.

## Rules
- report.md exists (template): fill it, status running, update at each milestone. Never edit prereg.md.
- Write only inside experiments/E-0106/. Reuse E-0099 code (tasks99.py, lcb99.py, helmet99.py, manifests in
  experiments/E-0099/results/probes/, sjob.sh / slurm99.sbatch) and E-0098 engine code (engine98i.py, packed98i.py,
  run100i.py, state98f.py) by import / copy into E-0106/code; never edit E-0098 / E-0099 files. E-0098 exec_14 is
  building engine98j (KV g128, env E98_KVG) right now in E-0098/code: do not touch it; read experiments/E-0098/report.md
  "## exec_14" for its status. Production runs only on engine98j with g128 once exec_14's acceptance passed; until then
  smoke on engine98i (g32) is fine.
- Packed engine only (no fake-quant generation, D-055); fastest path (D-077): packed + kernels + max batch, small
  numerical differences acceptable (D-081).
- Before each job append its launch line to experiments/E-0106/jobs.jsonl (format as experiments/E-0100/jobs.jsonl), then
  a submitted line with job_id / pid / host. Every job writes START / EXIT stamps.
- Never run sacct, scontrol write batch_script, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
  Kill only PIDs you started; cancel only your job ids.

## GPUs
Slurm RTXPro6000 (sjob rtx) up to 8 jobs; gs15 GPUs with < 1 GiB used at launch (ssh -F ~/.ssh/origin.conf gs02-gs15,
docker exec aqrl_main, env experiments/E-0098/code/env_x13.sh, code copy /SSD/actquant_rloop/work/e98i_code/code).
E-0100 / E-0105 / E-0098 jobs are not yours.

## This call
1. Harness: code/run106.py (task cell x arm, one job per (cell, arm) or all arms of a cell in one job on one GPU type),
   arms A0 K4 K3 K2 S5 K2S5 of the prereg, long prompts (RULER / HELMET / LongBench v2 up to 64K: chunked prefill into the
   packed KV + state stores, then batched decode), official scorers, per-item rows with input length, generated length,
   cap / loop flags, margins, measured bytes per sequence.
2. RULER-hard generation at 8K / 16K / 32K / 64K and HELMET at 16K / 32K / 64K (the E-0099 helmet99.py builders; data
   offline per experiments/E-0099/results/probes/DATA_POINTER.md).
3. Smoke: 2 items per cell x all arms at reduced caps; scorer gold / empty tests; record results/smoke/smoke.md.
4. Cost projection per cell from the smoke tok/s; write it in report.md. Then launch, if engine98j is accepted:
   long-output cells (LCB, ZebraLogic, countdown, travel) and RULER first, then HELMET and LongBench v2. If engine98j
   is not accepted yet, write the exact launch commands in report.md and end.
5. code/analyze106.py: per task x bin x arm score, step differences and per-MB costs with bootstrap over source documents;
   run it on whatever has finished; write "## exec_1".
