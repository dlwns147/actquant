# E-0098 report — exec_1 (A0 anchor, arm w4fp)
status: running

## exec_1
- Arm w4fp: W4 awqclipstd packed (W4Swap) + bf16 KV (no quantization, no rotation) + fp32 state, via hyb93b.Engine(kvb=None) in a copy of E-0097 run97m.py (code/run97m.py: arm choice `w4fp`, `kvfp` flag; layout counts w4_packed). Same items, sampler, per-item seeds, cap 32,768, row format as E-0097.
- Smoke (results/smoke/smoke.md, code hash 778f835d1e59e3f2): 2 items cap 256 rc 0; W4Swap check 0 linears / 0 values differ (equals the kv4 / kv2 runs). Bitwise KV-cache compare and B1 vs B16 not run.
- Full run: run id E-0098-A0-w4fp (pid 760575, GPU 6, detached, resume-safe): E-0090's 200 items, then new200. Rows -> /SSD/actquant_rloop/E-0098/raw/A0_w4fp_{e90,new200}.jsonl; timing_*.jsonl alongside; log results/logs/E-0098-A0-w4fp.log. Not finished; no accuracy yet. To resume after a stop: `bash code/job.sh E-0098-A0-w4fp 6 'bash $E98/code/arm_chain.sh full'` (from experiments/E-0098, after `source code/env.sh`).
- No scoring, breakdown or outputs.jsonl yet (run unfinished).

## Calls
- 2026-12-11 exec_1: copied E-0097 code to E-0098/code, edited run97m.py (w4fp), wrote arm_chain.sh, smoke, launched full run. Files: experiments/E-0098/{code/*, results/smoke/*, results/logs/*, jobs.jsonl, report.md}. Outside: /SSD/actquant_rloop/E-0098/ (rows).

## Cleanup
Nothing deleted. Left: /SSD/actquant_rloop/E-0098/smoke (2 smoke rows, cited), raw/ (running job).
